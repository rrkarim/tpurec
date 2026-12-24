"""The SparseCore kernels: probe, insert, lookup and update a hash table of embeddings in HBM.

Slot i holds one id: keys (int32 hi + lo), seen (step it was last used, -1 = empty) and vecs row i. A row is
`width` numbers: the vector (dim), and with Adam its two averages m and v (width = 3 * dim).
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

L, WAYS, W, TILES = 8, 16, 128, 32  # v6e lanes, slots per bucket, ids per block, tiles per chip
AT = 26  # insert sorts tile << AT | place in the batch, so a batch holds at most 2^26 ids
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


def insert(keys, seen, vecs, slot, hi, lo, b1, b2, now, width):
    """Gives each id without a slot one, with a row of zeros. Each tile does the ids it owns, in order, L at a time."""
    N, last = len(slot), jnp.iinfo(i32).max
    shift = (keys.size // (2 * WAYS) // TILES).bit_length() - 1
    todo = jnp.sort(jnp.where((slot < 0) & (hi >= 0), (b1 >> shift) << AT | jnp.arange(N, dtype=i32), last))  # by tile, then place
    start = jnp.searchsorted(todo, jnp.arange(TILES, dtype=i32) << AT, method="compare_all").astype(i32)
    end = jnp.append(start[1:], (todo < last).sum(dtype=i32))
    conf = jnp.stack([start, end, jnp.full(TILES, now, i32)] + [start] * (L - 3), 1)
    refs = [jax.new_ref(x) for x in (keys.reshape(-1, 2 * WAYS), seen.reshape(-1, WAYS), vecs.reshape(-1, width), slot)]

    @kernel(*[((W,), i32)] * 6, ((1, L), i32), ((2 * L,), i32), ((L,), i32), ((L,), i32),
            ((2 * L, 2 * WAYS), i32), ((2 * L, WAYS), i32), ((L, width), f32))
    def run(todo_h, hi_h, lo_h, b1_h, b2_h, c_h, k_h, s_h, v_h, o_h, *vm):
        own, at, (conf, rows, got, fresh, kb, sb, zero) = vm[:5], vm[5], vm[6:]
        me, lane = jax.lax.axis_index("c") * 16 + jax.lax.axis_index("s"), jnp.arange(L)
        pltpu.sync_copy(c_h.at[pl.ds(me, 1)], conf)
        start, end, now = [conf[0, pl.ds(0, L)][x] for x in range(3)]
        for r in range(L):
            for c in range(0, width, L):
                zero[r, pl.ds(c, L)] = jnp.zeros((L,), f32)
        skip = lambda x: plsc.Indices(x, ignored_value=-1)  # noqa: E731

        def place(j, h, lw, p, q):
            half = pl.ds(0, L), pl.ds(L, L)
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
            new = (here[0] < 0) & (oldest < now)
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
                            sb[r, pl.ds(s, L)] = jnp.where(lane + s == way, now, sb[r, pl.ds(s, L)])

        @pl.loop(0, (end - start + W - 1) // W)
        def _(c):
            for i in range(0, W, L):
                x = start + c * W + i + lane
                at[pl.ds(i, L)] = jnp.where(x < end, x, -1)
            pltpu.sync_copy(todo_h.at[skip(at)], own[0])
            for i in range(0, W, L):
                w = pl.ds(i, L)
                own[0][w] = jnp.where(at[w] < 0, -1, own[0][w] & ((1 << AT) - 1))
            for src, dst in zip((hi_h, lo_h, b1_h, b2_h), own[1:]):
                pltpu.sync_copy(src.at[skip(own[0])], dst)

            @pl.loop(0, (jnp.minimum(end - start - c * W, W) + L - 1) // L)
            def _(g):
                ids, hv, lv, p, q = (x[pl.ds(g * L, L)] for x in own)
                rows[pl.ds(0, L)], rows[pl.ds(L, L)] = jnp.where(ids < 0, -1, p), jnp.where(ids < 0, -1, q)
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
    run(todo, hi, lo, b1, b2, conf, *refs)
    return [r[...].reshape(-1) for r in refs]


def lookup(vecs, slot, dim, width):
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
    run(vecs.reshape(-1, dim), jnp.where(slot < 0, -1, slot * (width // dim)).reshape(-1), out)  # only the vectors, not m and v
    return out[...]


def starts(x):
    """Where a run of equal values starts."""
    return jnp.concatenate([jnp.ones(1, bool), x[1:] != x[:-1]])


def add(vecs, slot, bag, step, dim):
    """vecs[slot[i]] += step[bag[i]] for every i, equal slots side by side (slot -1: skip).

    Each block sums its own runs. A run that began in an earlier block goes to `rest` instead, one
    row per block, added by the next round: so a hot id is shared out, and each row has one writer."""
    N, i = len(slot), jnp.arange(len(slot), dtype=i32)
    start = starts(slot)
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


def adam(rows, slot, grad, rule, dim):
    """One Adam step for row slot[i] with gradient grad[i]. Each slot comes once; the -1s (skip) come last."""
    ref = jax.new_ref(rows.reshape(-1, 3 * dim))

    @kernel(((L,), f32), ((W, 3 * dim), f32))
    def run(slot_h, grad_h, rule_h, row_h, rule, buf):
        pltpu.sync_copy(rule_h, rule)

        def body(at, g):
            @pl.when(at[pl.ds(0, L)][0] >= 0)
            def _():
                pltpu.sync_copy(row_h.at[plsc.Indices(at, ignored_value=-1)], buf)

                @pl.loop(0, W)
                def _(i):
                    rate, b1, b2, eps = [rule[pl.ds(0, L)][x] for x in range(4)]
                    for c in range(0, dim, L):
                        x, m, v = [pl.ds(c + part * dim, L) for part in range(3)]
                        y = g[i, x]
                        buf[i, m] += (1 - b1) * (y - buf[i, m])
                        buf[i, v] += (1 - b2) * (y * y - buf[i, v])
                        buf[i, x] -= rate * buf[i, m] / (jnp.sqrt(buf[i, v]) + eps)
                pltpu.sync_copy(buf, row_h.at[plsc.Indices(at, ignored_value=-1)])
        blocks(len(slot) // W, body, [(slot_h, W), (grad_h, W, dim)], [])
    run(slot, grad, rule, ref)
    return ref[...].reshape(-1)


def scatter(out, at, x):
    """out[at[i]] = x[i] for every i, in any order (at -1: skip)."""
    ref = jax.new_ref(out)

    @kernel()
    def run(at_h, x_h, out_h):
        blocks(len(at) // W, lambda a, v: pltpu.sync_copy(v, out_h.at[plsc.Indices(a, ignored_value=-1)]), [(at_h, W), (x_h, W)], [])
    run(at, x, ref)
    return ref[...]


def mix(hi, lo, seed):
    """A 32-bit hash of each id."""
    x = lo.astype(jnp.uint32) ^ jnp.uint32(seed)
    for y in (hi.astype(jnp.uint32), 0):
        x = (x ^ (x >> 16)) * jnp.uint32(0x85EBCA6B)
        x = (x ^ (x >> 13)) * jnp.uint32(0xC2B2AE35)
        x = (x ^ (x >> 16)) + y
    return x


def buckets(hi, lo, n):
    """Two buckets out of n, both in one tile's slice."""
    a, b, per_tile = mix(hi, lo, 0x9E3779B9), mix(hi, lo, 0x7F4A7C15), n // TILES
    tile = (a >> 27) * per_tile
    return [jnp.where(hi < 0, -1, (tile + (x & (per_tile - 1))).astype(i32)) for x in (a, b)]


def find(keys, seen, vecs, hi, lo, now, width):
    """-> (keys, seen, vecs, slot of each id). New ids get a slot; -1: padding, or both buckets are in use this step."""
    b1, b2 = buckets(hi, lo, seen.size // WAYS)
    seen, slot = probe(keys, seen, hi, lo, b1, b2, now)  # refreshes the hits first, so ids in use stay
    return insert(keys, seen, vecs, slot, hi, lo, b1, b2, now, width)


def peek(keys, seen, hi, lo):
    """-> slot of each id, -1 if absent. Changes nothing."""
    return probe(keys, seen, hi, lo, *buckets(hi, lo, seen.size // WAYS), 0, refresh=False)[1]


def update(vecs, slot, bag, grad, rule, dim, width):
    """One step for every row in slot; its gradient is the sum of its grad[bag[i]]. rule: learning rate, and for Adam b1, b2, eps."""
    slot, bag = jax.lax.sort((slot, bag), num_keys=1)
    if width == dim:  # SGD
        return add(vecs, slot, bag, -rule[0] * grad, dim)
    new = starts(slot) & (slot >= 0)  # Adam isn't linear: sum each row's gradient first
    at = jnp.where(slot >= 0, jnp.cumsum(new, dtype=i32) - 1, -1)
    total = add(jnp.zeros(len(slot) * dim), at, bag, grad, dim).reshape(-1, dim)
    return adam(vecs, scatter(jnp.full(len(slot), -1, i32), jnp.where(new, at, -1), slot), total, rule, dim)
