"""The SparseCore kernels: probe, insert, lookup and update a hash table of embeddings in HBM.

Slot i holds one id: keys (int32 hi + lo), seen (step it was last used, -1 = empty) and vecs row i.
An id has two buckets of 16 slots, both in the slice of one tile. Any tile reads anywhere; only the
owner writes, so inserts need no atomics. A new id takes an empty slot, or evicts the slot of its
two buckets that was used longest ago, never one used this step. Arrays are flat: XLA re-lays out
narrow 2-D ones on every call. Ids: 0 <= id < 2^63; hi = -1 marks padding.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

L, WAYS, W, SCAN, TILES = 8, 16, 128, 1024, 32  # v6e lanes, slots per bucket, ids per block (insert: SCAN), tiles per chip
i32, f32 = jnp.int32, jnp.float32


def kernel(*scratch):
    return pl.kernel(out_type=(), scratch_types=[pltpu.VMEM(s, t) for s, t in scratch],
                     mesh=plsc.VectorSubcoreMesh(core_axis_name="c", subcore_axis_name="s", num_cores=2, num_subcores=16),
                     compiler_params=pltpu.CompilerParams(use_tc_tiling_on_sc=False, needs_layout_passes=False))


def blocks(n, fn, ins, outs):
    """Splits n blocks over the tiles; each (ref, rows, cols...) goes block by block through VMEM."""
    spec = lambda _, r, *c: pl.BlockSpec((r, *c), lambda i: (i, *[0] * len(c)))  # noqa: E731
    pltpu.emit_pipeline(fn, grid=(n,), in_specs=[spec(*x) for x in ins], out_specs=[spec(*x) for x in outs],
                        core_axis_name=("c", "s"), dimension_semantics=(pltpu.PARALLEL,))(*[x[0] for x in ins + outs])


def probe(keys, seen, hi, lo, b1, b2, now, refresh=True):
    """-> (seen with every hit set to now, slot of each id: -1 if absent). refresh=False only reads."""
    out, seen = jax.new_ref(jnp.zeros(len(hi), i32)), jax.new_ref(seen)

    @kernel(((W, 2 * WAYS), i32), ((W, 2 * WAYS), i32), *[((W,), i32)] * 3)
    def run(k_h, hi_h, lo_h, b1_h, b2_h, t_h, s_h, out_h, k1, k2, t, was, stale):
        pltpu.sync_copy(t_h, t)

        def body(hv, lv, bv1, bv2, ov):
            pltpu.sync_copy(k_h.at[plsc.Indices(bv1, ignored_value=-1)], k1)
            pltpu.sync_copy(k_h.at[plsc.Indices(bv2, ignored_value=-1)], k2)

            @pl.loop(0, W, step=L)
            def _(i):
                w, slot = pl.ds(i, L), jnp.full((L,), -1, i32)
                for j in range(L):
                    for k, b in ((k1, bv1), (k2, bv2)):
                        for s in range(0, WAYS, L):
                            at = plsc.all_reduce_ffs((k[i + j, pl.ds(s, L)] == hv[w][j]) & (k[i + j, pl.ds(WAYS + s, L)] == lv[w][j]))
                            slot = jnp.where((jnp.arange(L) == j) & (at < L) & (b[w] >= 0), b[w] * WAYS + s + at, slot)
                ov[w] = slot
            if not refresh:
                return
            # refresh last-seen only where it is old: a popular id is then written about once, not thousands of times
            pltpu.sync_copy(s_h.at[plsc.Indices(ov, ignored_value=-1)], was)
            for i in range(0, W, L):
                w = pl.ds(i, L)
                stale[w] = jnp.where(was[w] == t[w], -1, ov[w])
            pltpu.sync_copy(t, s_h.at[plsc.Indices(stale, ignored_value=-1)])
        blocks(len(hi) // W, body, [(x, W) for x in (hi_h, lo_h, b1_h, b2_h)], [(out_h, W)])
    run(keys.reshape(-1, 2 * WAYS), hi, lo, b1, b2, jnp.full(W, now, i32), seen, out)
    return seen[...], out[...]


def absent(slot, *cols):
    """Packs the entries whose slot is -1, in order: -> (how many, their index, their value in each of cols)."""
    N, gone = len(slot), (slot < 0).reshape(-1, W).sum(1, dtype=i32)
    first = jnp.broadcast_to((jnp.cumsum(gone) - gone)[:, None], (N // W, L)).astype(i32)
    cols = (jnp.arange(N, dtype=i32), *cols)
    outs = [jax.new_ref(jnp.full(N, -1, i32)) for _ in cols]

    @kernel(((W,), i32))
    def run(s_h, f_h, *refs):
        *hbm, to = refs

        def body(sv, fv, *vals):
            at = fv[0, pl.ds(0, L)]
            for i in range(0, W, L):
                gone = sv[pl.ds(i, L)] < 0
                to[pl.ds(i, L)] = jnp.where(gone, at + plsc.cumsum(gone.astype(i32)) - 1, -1)
                at = at + plsc.all_reduce_population_count(gone)
            for v, o in zip(vals, hbm[len(cols):]):
                pltpu.sync_copy(v, o.at[plsc.Indices(to, ignored_value=-1)])
        blocks(N // W, body, [(s_h, W), (f_h, 1, L), *[(c, W) for c in hbm[:len(cols)]]], [])
    run(slot, first, *cols, *outs)
    return gone.sum(), *[o[...] for o in outs]


def insert(keys, seen, vecs, slot, hi, lo, b1, b2, now, dim):
    """Gives each id without a slot one, with a zero vector. Each tile does the ids it owns, in order, L at a time."""
    n, *new = absent(slot, hi, lo, b1, b2)
    refs = [jax.new_ref(x) for x in (keys.reshape(-1, 2 * WAYS), seen.reshape(-1, WAYS), vecs.reshape(-1, dim), slot)]
    shift = (keys.size // (2 * WAYS) // TILES).bit_length() - 1
    conf = jnp.stack([jnp.full(L, now, i32), jnp.full(L, -(-n // SCAN), i32)])

    @kernel(*[((SCAN,), i32)] * 5, *[((SCAN + L,), i32)] * 5, ((2, L), i32), ((2 * L,), i32), ((L,), i32), ((L,), i32),
            ((2 * L, 2 * WAYS), i32), ((2 * L, WAYS), i32), ((L, dim), f32))
    def run(i_h, hi_h, lo_h, b1_h, b2_h, c_h, k_h, s_h, v_h, o_h, *vm):
        chunk, own, (conf, rows, got, fresh, kb, sb, zero) = vm[:5], vm[5:10], vm[10:]
        me, lane = jax.lax.axis_index("c") * 16 + jax.lax.axis_index("s"), jnp.arange(L)
        pltpu.sync_copy(c_h, conf)
        for r in range(L):
            for c in range(0, dim, L):
                zero[r, pl.ds(c, L)] = jnp.zeros((L,), f32)
        skip = lambda x: plsc.Indices(x, ignored_value=-1)  # noqa: E731

        def place(j, h, lw, p, q):
            t, half = conf[0, pl.ds(0, L)], (pl.ds(0, L), pl.ds(L, L))
            here = jnp.full((L,), -1, i32)                        # an earlier copy of this id in the batch
            for r, b in ((j, p), (L + j, q)):
                for s in (0, L):
                    f = plsc.all_reduce_ffs((kb[r, pl.ds(s, L)] == h) & (kb[r, pl.ds(WAYS + s, L)] == lw))
                    here = jnp.where(f < L, b * WAYS + s + f, here)
            age = [[sb[r, x] for x in half] for r in (j, L + j)]
            old = [jnp.min(jnp.minimum(*a)) for a in age]
            free = [sum(plsc.all_reduce_population_count(x < 0) for x in a)[0] for a in age]
            second = (old[1] < old[0]) | ((old[1] == old[0]) & (free[1] > free[0]))  # emptier, else older
            oldest, b = jnp.minimum(*old), jnp.where(second, q, p)
            f = [plsc.all_reduce_ffs(jnp.where(second, y, x) == oldest) for x, y in zip(*age)]
            way = jnp.where(f[0] < L, f[0], L + f[1])
            new = (here[0] < 0) & (oldest < t[0])
            slot = jnp.where(new, b * WAYS + way, here)
            got[...] = jnp.where(lane == j, slot, got[...])

            @pl.when(new)
            def _():
                fresh[...] = jnp.where(lane == j, slot, fresh[...])

                @pl.loop(0, 2 * L)
                def _(r):  # every local copy of that bucket
                    @pl.when(plsc.load_gather(rows, (jnp.full((L,), r, i32),))[0] == b)
                    def _():
                        for s in range(0, 2 * WAYS, L):
                            x = pl.ds(s, L)
                            kb[r, x] = jnp.where(lane + s == way, h, jnp.where(lane + s == WAYS + way, lw, kb[r, x]))
                        for s in range(0, WAYS, L):
                            sb[r, pl.ds(s, L)] = jnp.where(lane + s == way, t, sb[r, pl.ds(s, L)])

        @pl.loop(0, conf[1, pl.ds(0, L)][0])
        def _(c):
            for src, dst in zip((i_h, hi_h, lo_h, b1_h, b2_h), chunk):
                pltpu.sync_copy(src.at[pl.ds(c * SCAN, SCAN)], dst)

            def pick(i, n):  # this tile's ids, packed
                w = pl.ds(i * L, L)
                mine = (chunk[3][w] >> shift == me) & (chunk[3][w] >= 0)
                for src, dst in zip(chunk, own):
                    plsc.store_compressed(dst.at[pl.ds(n, L)], src[w], mask=mine)
                return n + plsc.all_reduce_population_count(mine)[0]
            n = jax.lax.fori_loop(0, SCAN // L, pick, jnp.int32(0))
            for x in own:
                x[pl.ds(n, L)] = jnp.full((L,), -1, i32)

            @pl.loop(0, (n + L - 1) // L)
            def _(g):
                ids, hv, lv, p, q = (x[pl.ds(g * L, L)] for x in own)
                rows[pl.ds(0, L)], rows[pl.ds(L, L)] = p, q
                got[...], fresh[...] = jnp.full((L,), -1, i32), jnp.full((L,), -1, i32)
                pltpu.sync_copy(k_h.at[skip(rows)], kb)
                pltpu.sync_copy(s_h.at[skip(rows)], sb)
                for j in range(L):
                    pl.when(ids[j] >= 0)(functools.partial(place, j, hv[j], lv[j], p[j], q[j]))
                pltpu.sync_copy(sb, s_h.at[skip(rows)])
                pltpu.sync_copy(kb, k_h.at[skip(rows)])
                pltpu.sync_copy(zero, v_h.at[skip(fresh)])
                pltpu.sync_copy(got, o_h.at[plsc.Indices(own[0].at[pl.ds(g * L, L)], ignored_value=-1)])
                pltpu.sync_copy(kb.at[pl.ds(0, 1)], k_h.at[pl.ds(p[0], 1)])  # a plain copy waits for the scatters above
    run(*new, conf, *refs)
    return [r[...].reshape(-1) for r in refs]


def lookup(vecs, slot, dim):
    """slot [bags, K] -> sum of each bag's vectors [bags, dim]; absent ids (-1) count as zero."""
    R, K = slot.shape
    out = jax.new_ref(jnp.zeros((R, dim), f32))

    @kernel(((W, dim), f32))
    def run(v_h, i_h, o_h, buf):
        def body(iv, ov):
            for c in range(0, dim, L):
                @pl.loop(0, W)
                def _(i):
                    buf[i, pl.ds(c, L)] = jnp.zeros((L,), f32)
            pltpu.sync_copy(v_h.at[plsc.Indices(iv, ignored_value=-1)], buf)

            @pl.loop(0, W // K)
            def _(r):
                for c in range(0, dim, L):
                    ov[r, pl.ds(c, L)] = sum(buf[r * K + k, pl.ds(c, L)] for k in range(K))
        blocks(R * K // W, body, [(i_h, W)], [(o_h, W // K, dim)])
    run(vecs.reshape(-1, dim), slot.reshape(-1), out)
    return out[...]


def add(vecs, slot, bag, step, dim):
    """vecs[slot[i]] += step[bag[i]] for every i, equal slots side by side (slot -1: skip).

    Each block sums its own runs. A run that began in an earlier block goes to `rest` instead, one
    row per block, added by the next round: so a hot id is shared out, and each row has one writer."""
    N, i = len(slot), jnp.arange(len(slot), dtype=i32)
    start = jnp.concatenate([jnp.ones(1, bool), slot[1:] != slot[:-1]])
    into = jax.lax.cummax(jnp.where(start | (i % W == 0), i, 0)) % W  # where in its block an entry's run is summed
    ref, rest = jax.new_ref(vecs.reshape(-1, dim)), jax.new_ref(jnp.zeros((N // W, dim), f32))

    @kernel(((W, dim), f32), ((W, dim), f32))
    def run(row_h, into_h, bag_h, step_h, v_h, rest_h, g, buf):
        def body(row, to, bg, out):
            for c in range(0, dim, L):
                buf[0, pl.ds(c, L)] = jnp.zeros((L,), f32)
            pltpu.sync_copy(v_h.at[plsc.Indices(row, ignored_value=-1)], buf)
            pltpu.sync_copy(step_h.at[plsc.Indices(bg)], g)

            @pl.loop(0, W)
            def _(i):
                r = plsc.load_gather(to, (jnp.full((L,), i, i32),))[0]
                for c in range(0, dim, L):
                    buf[r, pl.ds(c, L)] += g[i, pl.ds(c, L)]
            pltpu.sync_copy(buf, v_h.at[plsc.Indices(row, ignored_value=-1)])
            for c in range(0, dim, L):
                out[0, pl.ds(c, L)] = buf[0, pl.ds(c, L)]
        blocks(N // W, body, [(row_h, W), (into_h, W), (bag_h, W)], [(rest_h, 1, dim)])
    run(jnp.where(start, slot, -1), into, bag, step, ref, rest)
    vecs = ref[...].reshape(-1)
    if N == W:
        return vecs
    pad = -(N // W) % W
    left = jnp.pad(jnp.where(start[::W], -1, slot[::W]), (0, pad), constant_values=-1)
    return add(vecs, left, jnp.arange(len(left), dtype=i32) % (N // W), rest[...], dim)


def buckets(hi, lo, n):
    """Two buckets out of n, both in one tile's slice."""
    def mix(seed):
        x = lo.astype(jnp.uint32) ^ seed
        for y in (hi.astype(jnp.uint32), 0):
            x = (x ^ (x >> 16)) * jnp.uint32(0x85EBCA6B)
            x = (x ^ (x >> 13)) * jnp.uint32(0xC2B2AE35)
            x = (x ^ (x >> 16)) + y
        return x
    a, b, per_tile = mix(jnp.uint32(0x9E3779B9)), mix(jnp.uint32(0x7F4A7C15)), n // TILES
    tile = (a >> 27) * per_tile
    return [jnp.where(hi < 0, -1, (tile + (x & (per_tile - 1))).astype(i32)) for x in (a, b)]


def find(keys, seen, vecs, hi, lo, now, dim):
    """-> (keys, seen, vecs, slot of each id). New ids get a slot; -1: padding, or both buckets are in use this step."""
    b1, b2 = buckets(hi, lo, seen.size // WAYS)
    seen, slot = probe(keys, seen, hi, lo, b1, b2, now)  # refreshes the hits first, so ids in use stay
    return jax.lax.cond(((slot < 0) & (hi >= 0)).any(), lambda a: insert(*a, hi, lo, b1, b2, now, dim), list, [keys, seen, vecs, slot])


def peek(keys, seen, hi, lo):
    """-> slot of each id, -1 if absent. Changes nothing."""
    return probe(keys, seen, hi, lo, *buckets(hi, lo, seen.size // WAYS), 0, refresh=False)[1]


def update(vecs, slot, bag, step, dim):
    """vecs[slot[i]] += step[bag[i]] for every i, in any order."""
    return add(vecs, *jax.lax.sort((slot, bag), num_keys=1), step, dim)
