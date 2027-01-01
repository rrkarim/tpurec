"""SparseCore kernels for a hash table of embeddings that lives in HBM.

The table is three flat arrays. Slot s holds one id:

    keys       the whole id, as two int32 halves
    last_used  the step the id was last used, -1 for an empty slot
    rows       `width` floats: the vector (`dim` numbers), and with Adam also its two averages (width = 3 * dim)

Every id has two buckets of 16 slots where it may be. Both lie in the part of the table that one tile owns. Any tile
may read anywhere, but only the owner writes keys, so inserts need no atomics.

Conventions: an id is 0 <= id < 2^63, given as `hi` and `lo`; hi = -1 is padding. A slot, bucket or row number of -1
means "none", and gathers and scatters skip it. Arrays are flat because XLA copies narrow 2-D arrays into another
layout on every call. Inside a kernel, names ending in _hbm are whole arrays; the others are in the tile's own memory.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

LANES = 8       # numbers a tile works on at once
TILES = 32      # tiles of a v6e chip: 2 SparseCores with 16 each
BUCKET = 16     # slots per bucket
BLOCK = 128     # entries a tile loads at once; batches are padded to a multiple of it
PLACE_BITS = 26  # bits for an id's place in the batch, so a batch holds at most 2^26 ids

i32, f32 = jnp.int32, jnp.float32


# ---------------------------------------------------------------- helpers

def sparsecore_kernel(*buffers):
    """Decorator: runs a function on all 32 tiles. Each (shape, dtype) is a buffer in the tile's own memory."""
    return pl.kernel(
        out_type=(),
        scratch_types=[pltpu.VMEM(shape, dtype) for shape, dtype in buffers],
        mesh=plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="tile", num_cores=2, num_subcores=16),
        compiler_params=pltpu.CompilerParams(use_tc_tiling_on_sc=False, needs_layout_passes=False),
    )


def for_each_block(count, body, inputs, outputs):
    """Shares `count` blocks among the tiles and runs body(*input blocks, *output blocks) for each.

    inputs and outputs: (array, entries per block, other dimensions...)."""
    def spec(_, entries, *rest):
        return pl.BlockSpec((entries, *rest), lambda block: (block, *[0] * len(rest)))

    pltpu.emit_pipeline(
        body,
        grid=(count,),
        in_specs=[spec(*x) for x in inputs],
        out_specs=[spec(*x) for x in outputs],
        core_axis_name=("core", "tile"),
        dimension_semantics=(pltpu.PARALLEL,),
    )(*[x[0] for x in inputs + outputs])


def lanes(start):
    """The LANES numbers from `start` on."""
    return pl.ds(start, LANES)


def at(numbers):
    """Index for a gather or scatter: these rows of an array, skipping -1."""
    return plsc.Indices(numbers, ignored_value=-1)


def run_starts(x):
    """True where a run of equal values starts."""
    return jnp.concatenate([jnp.ones(1, bool), x[1:] != x[:-1]])


# ---------------------------------------------------------------- hashing

def hash32(hi, lo, seed):
    """A 32-bit hash of each id."""
    x = lo.astype(jnp.uint32) ^ jnp.uint32(seed)
    for more in (hi.astype(jnp.uint32), 0):
        x = (x ^ (x >> 16)) * jnp.uint32(0x85EBCA6B)
        x = (x ^ (x >> 13)) * jnp.uint32(0xC2B2AE35)
        x = (x ^ (x >> 16)) + more
    return x


def two_buckets(hi, lo, buckets):
    """The two buckets of each id, out of `buckets`. The top 5 bits of the first hash pick the tile that owns both."""
    hash_a, hash_b, per_tile = hash32(hi, lo, 0x9E3779B9), hash32(hi, lo, 0x7F4A7C15), buckets // TILES
    first = (hash_a >> 27) * per_tile
    return [jnp.where(hi < 0, -1, (first + (h & (per_tile - 1))).astype(i32)) for h in (hash_a, hash_b)]


# ---------------------------------------------------------------- finding ids

def find(keys, last_used, rows, hi, lo, step, width):
    """-> keys, last_used, rows, and the slot of each id. New ids get a slot.

    Slot -1: padding, or both buckets are full of ids used in this very step."""
    bucket_a, bucket_b = two_buckets(hi, lo, last_used.size // BUCKET)
    last_used, slot = probe(keys, last_used, hi, lo, bucket_a, bucket_b, step)  # marks the ids it finds, so insert keeps them
    return insert(keys, last_used, rows, slot, hi, lo, bucket_a, bucket_b, step, width)


def peek(keys, last_used, hi, lo):
    """-> the slot of each id, -1 if absent. Changes nothing."""
    return probe(keys, last_used, hi, lo, *two_buckets(hi, lo, last_used.size // BUCKET), 0, mark=False)[1]


def probe(keys, last_used, hi, lo, bucket_a, bucket_b, step, mark=True):
    """-> last_used, with `step` for every id found if `mark`; and the slot of each id, -1 if absent."""
    count, steps = len(hi) // BLOCK, jnp.full(BLOCK, step, i32)
    slot, last_used = jax.new_ref(jnp.zeros(len(hi), i32)), jax.new_ref(last_used)

    @sparsecore_kernel(((BLOCK, 2 * BUCKET), i32), ((BLOCK, 2 * BUCKET), i32), *[((BLOCK,), i32)] * 3)
    def run(keys_hbm, hi_hbm, lo_hbm, bucket_a_hbm, bucket_b_hbm, steps_hbm, last_used_hbm, slot_hbm,
            keys_a, keys_b, now, before, outdated):
        pltpu.sync_copy(steps_hbm, now)

        def body(hi, lo, bucket_a, bucket_b, slot):
            pltpu.sync_copy(keys_hbm.at[at(bucket_a)], keys_a)
            pltpu.sync_copy(keys_hbm.at[at(bucket_b)], keys_b)

            @pl.loop(0, BLOCK, step=LANES)
            def _(i):
                ids, found = lanes(i), jnp.full((LANES,), -1, i32)
                for lane in range(LANES):  # one id per lane
                    for stored, bucket in ((keys_a, bucket_a), (keys_b, bucket_b)):
                        for s in range(0, BUCKET, LANES):  # compares LANES slots at once
                            first = plsc.all_reduce_ffs((stored[i + lane, lanes(s)] == hi[ids][lane])
                                                        & (stored[i + lane, lanes(BUCKET + s)] == lo[ids][lane]))
                            hit = (jnp.arange(LANES) == lane) & (first < LANES) & (bucket[ids] >= 0)
                            found = jnp.where(hit, bucket[ids] * BUCKET + s + first, found)
                slot[ids] = found

            if mark:  # only where the step is old: a popular id is then written about once, not thousands of times
                pltpu.sync_copy(last_used_hbm.at[at(slot)], before)
                for i in range(0, BLOCK, LANES):
                    ids = lanes(i)
                    outdated[ids] = jnp.where(before[ids] == now[ids], -1, slot[ids])
                pltpu.sync_copy(now, last_used_hbm.at[at(outdated)])

        for_each_block(count, body, [(x, BLOCK) for x in (hi_hbm, lo_hbm, bucket_a_hbm, bucket_b_hbm)], [(slot_hbm, BLOCK)])

    run(keys.reshape(-1, 2 * BUCKET), hi, lo, bucket_a, bucket_b, steps, last_used, slot)
    return last_used[...], slot[...]


def insert(keys, last_used, rows, slot, hi, lo, bucket_a, bucket_b, step, width):
    """Gives each id that has no slot one, with a row of zeros. -> keys, last_used, rows, slot

    Takes an empty slot of the emptier bucket, or else the slot used longest ago, never one used in this step.
    Each tile handles the ids whose buckets it owns, in batch order, LANES at a time."""
    nothing = jnp.iinfo(i32).max
    tile_of = bucket_a >> ((keys.size // (2 * BUCKET) // TILES).bit_length() - 1)
    place = jnp.arange(len(slot), dtype=i32)
    todo = jnp.sort(jnp.where((slot < 0) & (hi >= 0), tile_of << PLACE_BITS | place, nothing))  # by tile, then by place
    start = jnp.searchsorted(todo, jnp.arange(TILES, dtype=i32) << PLACE_BITS, method="compare_all").astype(i32)
    end = jnp.append(start[1:], (todo < nothing).sum(dtype=i32))
    jobs = jnp.stack([start, end, jnp.full(TILES, step, i32)] + [start] * (LANES - 3), 1)  # one row per tile, LANES wide
    table = [jax.new_ref(x) for x in (keys.reshape(-1, 2 * BUCKET), last_used.reshape(-1, BUCKET), rows.reshape(-1, width), slot)]

    @sparsecore_kernel(
        *[((BLOCK,), i32)] * 6, ((1, LANES), i32), ((2 * LANES,), i32), ((LANES,), i32), ((LANES,), i32),
        ((2 * LANES, 2 * BUCKET), i32), ((2 * LANES, BUCKET), i32), ((LANES, width), f32))
    def run(todo_hbm, hi_hbm, lo_hbm, bucket_a_hbm, bucket_b_hbm, jobs_hbm, keys_hbm, last_used_hbm, rows_hbm, slot_hbm,
            places, hi, lo, bucket_a, bucket_b, todo_at, job, near, got, fresh, near_keys, near_used, zeros):
        # near: the buckets of the LANES ids at hand, all first buckets and then all second ones.
        # near_keys and near_used are copies of those buckets. One bucket can be there more than once.
        tile, lane = jax.lax.axis_index("core") * 16 + jax.lax.axis_index("tile"), jnp.arange(LANES)
        pltpu.sync_copy(jobs_hbm.at[pl.ds(tile, 1)], job)
        start, end, now = [job[0, lanes(0)][x] for x in range(3)]
        for r in range(LANES):
            for c in range(0, width, LANES):
                zeros[r, lanes(c)] = jnp.zeros((LANES,), f32)

        def place_id(j, hi, lo, a, b):
            """Finds a slot for id j of the LANES at hand, whose buckets are a and b."""
            copies = (j, a), (LANES + j, b)
            halves = lanes(0), lanes(LANES)

            known = jnp.full((LANES,), -1, i32)  # its slot, if the same id came earlier in the batch
            for r, bucket in copies:
                for s in (0, LANES):
                    first = plsc.all_reduce_ffs((near_keys[r, lanes(s)] == hi) & (near_keys[r, lanes(BUCKET + s)] == lo))
                    known = jnp.where(first < LANES, bucket * BUCKET + s + first, known)

            used = [[near_used[r, half] for half in halves] for r, _ in copies]
            oldest = [jnp.min(jnp.minimum(*x)) for x in used]
            empty = [sum(plsc.all_reduce_population_count(half < 0) for half in x)[0] for x in used]
            take_b = (oldest[1] < oldest[0]) | ((oldest[1] == oldest[0]) & (empty[1] > empty[0]))
            age, bucket = jnp.minimum(*oldest), jnp.where(take_b, b, a)
            first = [plsc.all_reduce_ffs(jnp.where(take_b, y, x) == age) for x, y in zip(*used)]
            way = jnp.where(first[0] < LANES, first[0], LANES + first[1])  # which of the bucket's slots

            is_new = (known[0] < 0) & (age < now)
            slot = jnp.where(is_new, bucket * BUCKET + way, known)
            got[...] = jnp.where(lane == j, slot, got[...])

            @pl.when(is_new)
            def _():
                fresh[...] = jnp.where(lane == j, slot, fresh[...])

                @pl.loop(0, 2 * LANES)
                def _(r):  # writes the id into every copy of that bucket, so the next ids see it
                    @pl.when(plsc.load_gather(near, (jnp.full((LANES,), r, i32),))[0] == bucket)
                    def _():
                        for s in range(0, 2 * BUCKET, LANES):
                            old = near_keys[r, lanes(s)]
                            near_keys[r, lanes(s)] = jnp.where(lane + s == way, hi, jnp.where(lane + s == BUCKET + way, lo, old))
                        for s in range(0, BUCKET, LANES):
                            near_used[r, lanes(s)] = jnp.where(lane + s == way, now, near_used[r, lanes(s)])

        @pl.loop(0, (end - start + BLOCK - 1) // BLOCK)
        def _(block):
            for i in range(0, BLOCK, LANES):
                x = start + block * BLOCK + i + lane
                todo_at[lanes(i)] = jnp.where(x < end, x, -1)
            pltpu.sync_copy(todo_hbm.at[at(todo_at)], places)
            for i in range(0, BLOCK, LANES):  # takes the tile out, keeps the place in the batch
                places[lanes(i)] = jnp.where(todo_at[lanes(i)] < 0, -1, places[lanes(i)] & ((1 << PLACE_BITS) - 1))
            for source, copy in ((hi_hbm, hi), (lo_hbm, lo), (bucket_a_hbm, bucket_a), (bucket_b_hbm, bucket_b)):
                pltpu.sync_copy(source.at[at(places)], copy)

            @pl.loop(0, (jnp.minimum(end - start - block * BLOCK, BLOCK) + LANES - 1) // LANES)
            def _(group):
                ids = lanes(group * LANES)
                place, h, w, a, b = (x[ids] for x in (places, hi, lo, bucket_a, bucket_b))
                near[lanes(0)], near[lanes(LANES)] = jnp.where(place < 0, -1, a), jnp.where(place < 0, -1, b)
                got[...], fresh[...] = jnp.full((LANES,), -1, i32), jnp.full((LANES,), -1, i32)
                pltpu.sync_copy(keys_hbm.at[at(near)], near_keys)
                pltpu.sync_copy(last_used_hbm.at[at(near)], near_used)
                for j in range(LANES):
                    pl.when(place[j] >= 0)(functools.partial(place_id, j, h[j], w[j], a[j], b[j]))
                pltpu.sync_copy(near_used, last_used_hbm.at[at(near)])
                pltpu.sync_copy(near_keys, keys_hbm.at[at(near)])
                pltpu.sync_copy(zeros, rows_hbm.at[at(fresh)])
                pltpu.sync_copy(got, slot_hbm.at[at(places.at[ids])])
                # the next group may read these buckets: a plain copy waits until the scatters above have landed
                pltpu.sync_copy(near_keys.at[pl.ds(0, 1)], keys_hbm.at[pl.ds(a[0], 1)])

    run(todo, hi, lo, bucket_a, bucket_b, jobs, *table)
    return [x[...].reshape(-1) for x in table]


# ---------------------------------------------------------------- reading and training vectors

def lookup(rows, slot, dim, width):
    """slot [bags, ids per bag] -> the sum of each bag's vectors [bags, dim]. Slot -1 counts as zero."""
    bags, ids_per_bag = slot.shape
    vector_at = jnp.where(slot < 0, -1, slot * (width // dim)).reshape(-1)  # in rows of `dim`: skips Adam's averages
    out = jax.new_ref(jnp.zeros((bags, dim), f32))

    @sparsecore_kernel(((BLOCK, dim), f32))
    def run(vectors_hbm, vector_at_hbm, out_hbm, vectors):
        def body(vector_at, out):
            for c in range(0, dim, LANES):
                @pl.loop(0, BLOCK)
                def _(i):
                    vectors[i, lanes(c)] = jnp.zeros((LANES,), f32)
            pltpu.sync_copy(vectors_hbm.at[at(vector_at)], vectors)

            @pl.loop(0, BLOCK // ids_per_bag)
            def _(bag):
                for c in range(0, dim, LANES):
                    out[bag, lanes(c)] = sum(vectors[bag * ids_per_bag + k, lanes(c)] for k in range(ids_per_bag))

        for_each_block(bags * ids_per_bag // BLOCK, body, [(vector_at_hbm, BLOCK)], [(out_hbm, BLOCK // ids_per_bag, dim)])

    run(rows.reshape(-1, dim), vector_at, out)
    return out[...]


def update(rows, slot, bag, grad, params, dim, width):
    """One optimizer step. Entry i adds grad[bag[i]] to the gradient of row slot[i].

    params: LANES floats, the learning rate and for Adam also beta1, beta2 and eps. width tells SGD from Adam."""
    slot, bag = jax.lax.sort((slot, bag), num_keys=1)
    if width == dim:
        return add(rows, slot, bag, -params[0] * grad, dim)

    # Adam is not linear in the gradient, so sum it up first: one entry per different slot, the rest of the list stays -1
    is_first = run_starts(slot) & (slot >= 0)
    entry = jnp.where(slot >= 0, jnp.cumsum(is_first, dtype=i32) - 1, -1)
    total = add(jnp.zeros(len(slot) * dim), entry, bag, grad, dim).reshape(-1, dim)
    slots = scatter(jnp.full(len(slot), -1, i32), jnp.where(is_first, entry, -1), slot)
    return adam(rows, slots, total, params, dim)


def add(rows, slot, bag, step, dim):
    """rows[slot[i]] += step[bag[i]] for every i. Equal slots must be side by side.

    Each block of entries sums its own runs of equal slots. If a run began in an earlier block, its sum goes to `rest`
    instead, one row per block, and the next round adds those. So every row has one writer at a time, and the work for
    a popular id is shared by many tiles."""
    count, i = len(slot) // BLOCK, jnp.arange(len(slot), dtype=i32)
    is_first = run_starts(slot)
    sum_at = jax.lax.cummax(jnp.where(is_first | (i % BLOCK == 0), i, 0)) % BLOCK  # where in its block an entry is summed
    table, rest = jax.new_ref(rows.reshape(-1, dim)), jax.new_ref(jnp.zeros((count, dim), f32))

    @sparsecore_kernel(((BLOCK, dim), f32), ((BLOCK, dim), f32))
    def run(slot_hbm, sum_at_hbm, bag_hbm, step_hbm, table_hbm, rest_hbm, steps, sums):
        def body(slot, sum_at, bag, rest):
            for c in range(0, dim, LANES):
                sums[0, lanes(c)] = jnp.zeros((LANES,), f32)  # entry 0 starts from zero if its run began earlier
            pltpu.sync_copy(table_hbm.at[at(slot)], sums)
            pltpu.sync_copy(step_hbm.at[plsc.Indices(bag)], steps)

            @pl.loop(0, BLOCK)
            def _(i):
                to = plsc.load_gather(sum_at, (jnp.full((LANES,), i, i32),))[0]
                for c in range(0, dim, LANES):
                    sums[to, lanes(c)] += steps[i, lanes(c)]
            pltpu.sync_copy(sums, table_hbm.at[at(slot)])
            for c in range(0, dim, LANES):
                rest[0, lanes(c)] = sums[0, lanes(c)]

        for_each_block(count, body, [(x, BLOCK) for x in (slot_hbm, sum_at_hbm, bag_hbm)], [(rest_hbm, 1, dim)])

    run(jnp.where(is_first, slot, -1), sum_at, bag, step, table, rest)
    rows = table[...].reshape(-1)
    if count == 1:
        return rows
    rest_slot = jnp.where(is_first[::BLOCK], -1, slot[::BLOCK])
    rest_slot = jnp.pad(rest_slot, (0, -count % BLOCK), constant_values=-1)
    return add(rows, rest_slot, jnp.arange(len(rest_slot), dtype=i32) % count, rest[...], dim)


def adam(rows, slot, grad, params, dim):
    """One Adam step for each row slot[i], with gradient grad[i]. No slot comes twice, and the -1s come last."""
    table = jax.new_ref(rows.reshape(-1, 3 * dim))

    @sparsecore_kernel(((LANES,), f32), ((BLOCK, 3 * dim), f32))
    def run(slot_hbm, grad_hbm, params_hbm, table_hbm, params, row):
        pltpu.sync_copy(params_hbm, params)

        def body(slot, grad):
            @pl.when(slot[lanes(0)][0] >= 0)  # nothing to do in a block of only -1
            def _():
                pltpu.sync_copy(table_hbm.at[at(slot)], row)

                @pl.loop(0, BLOCK)
                def _(i):
                    lr, beta1, beta2, eps = [params[lanes(0)][x] for x in range(4)]
                    for c in range(0, dim, LANES):
                        vector, mean, square = lanes(c), lanes(dim + c), lanes(2 * dim + c)
                        g = grad[i, vector]
                        row[i, mean] += (1 - beta1) * (g - row[i, mean])
                        row[i, square] += (1 - beta2) * (g * g - row[i, square])
                        row[i, vector] -= lr * row[i, mean] / (jnp.sqrt(row[i, square]) + eps)
                pltpu.sync_copy(row, table_hbm.at[at(slot)])

        for_each_block(len(slot) // BLOCK, body, [(slot_hbm, BLOCK), (grad_hbm, BLOCK, dim)], [])

    run(slot, grad, params, table)
    return table[...].reshape(-1)


def scatter(out, place, x):
    """out[place[i]] = x[i] for every i."""
    result = jax.new_ref(out)

    @sparsecore_kernel()
    def run(place_hbm, x_hbm, out_hbm):
        for_each_block(len(place) // BLOCK, lambda place, x: pltpu.sync_copy(x, out_hbm.at[at(place)]),
                       [(place_hbm, BLOCK), (x_hbm, BLOCK)], [])

    run(place, x, result)
    return result[...]
