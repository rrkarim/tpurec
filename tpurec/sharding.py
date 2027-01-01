"""A table spread over many chips. Each chip owns the ids whose hash starts with its number.

    fetch   ids -> drop repeats -> send each to its owner -> find slots, read vectors -> send the vectors back
    push    gradients -> sum them per id -> send each to its owner -> update the rows

fetch, peek and push run on all chips at once, each on its own part of the arrays; "chip" is the axis between them.
"""
import functools
import inspect
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
from torch_tpu._internal import pallas

from . import kernels
from .kernels import BLOCK, i32


def capacity(ids, chips):
    """How many of a batch's ids fit in the message to one chip.

    TPU programs need fixed sizes. A hash spreads different ids evenly, so an equal share plus 6 standard deviations is
    plenty. An id that still doesn't fit counts as absent for this step."""
    share = ids / chips
    return -int(-(share + 6 * share ** 0.5) // BLOCK) * BLOCK


def exchange(x):
    """x [chips * capacity]: part i goes to chip i, and part i of the result came from chip i."""
    return jax.lax.all_to_all(x, "chip", 0, 0, tiled=True)


class Route(NamedTuple):
    """Where the ids of a batch go. A place is a position in the messages to all chips, [chips * capacity]."""
    hi: Array           # the messages: each different id once
    lo: Array
    place: Array        # of each id in the batch, -1 if none
    sorted_place: Array  # the same, sorted, and the bag that belongs to each
    sorted_bag: Array


def plan_route(ids, bag, chips):
    hi, lo = ids[1::2], ids[::2]
    size, chip_bits, count = capacity(len(hi), chips), chips.bit_length() - 1, jnp.arange(len(hi), dtype=i32)

    hashed = jnp.where(hi < 0, jnp.uint32(0xFFFFFFFF), kernels.hash32(hi, lo, 0x3C6EF372))  # padding goes last
    hashed, hi, lo, bag, origin = jax.lax.sort((hashed, hi, lo, bag, count), num_keys=1)    # by owner, equal ids together
    is_first = (hi >= 0) & ((hi != jnp.roll(hi, 1)) | (lo != jnp.roll(lo, 1)) | (jnp.arange(len(hi)) == 0))

    different = jnp.concatenate([jnp.zeros(1, i32), jnp.cumsum(is_first, dtype=i32)])  # ids so far, without repeats
    owner = (hashed >> (32 - chip_bits)).astype(i32)
    owner_start = jnp.searchsorted(hashed, jnp.arange(chips, dtype=jnp.uint32) << (32 - chip_bits), method="compare_all")
    nth = different[1:] - 1 - different[owner_start][owner]  # its number in the message to its owner
    place = jnp.where((hi >= 0) & (nth < size), owner * size + nth, -1)

    send_hi, send_lo = [kernels.scatter(jnp.full(chips * size, -1, i32), jnp.where(is_first, place, -1), x) for x in (hi, lo)]
    return Route(send_hi, send_lo, kernels.scatter(jnp.full(len(hi), -1, i32), origin, place), place, bag)


def fetch(keys: Array, last_used: Array, rows: Array, ids: Array, bag: Array, step: Array, dim: int, width: int) -> tuple[Array, ...]:
    """-> keys, last_used, rows; the batch's vectors, and which of them each id has; slot, sorted_place, sorted_bag for push."""
    route = plan_route(ids, bag, jax.lax.axis_size("chip"))
    keys, last_used, rows, slot = kernels.find(keys, last_used, rows, exchange(route.hi), exchange(route.lo), step[0], width)
    vectors = exchange(kernels.lookup(rows, slot[:, None], dim, width).reshape(-1))
    return keys, last_used, rows, vectors, route.place, slot, route.sorted_place, route.sorted_bag


def peek(keys: Array, last_used: Array, rows: Array, ids: Array, bag: Array, dim: int, width: int) -> tuple[Array, ...]:
    """-> the batch's vectors, and which of them each id has. Changes nothing."""
    route = plan_route(ids, bag, jax.lax.axis_size("chip"))
    slot = kernels.peek(keys, last_used, exchange(route.hi), exchange(route.lo))
    return exchange(kernels.lookup(rows, slot[:, None], dim, width).reshape(-1)), route.place


def push(rows: Array, slot: Array, sorted_place: Array, sorted_bag: Array, grad: Array, params: Array, dim: int, width: int) -> Array:
    """kernels.update for the ids of all chips. slot, sorted_place and sorted_bag come from fetch."""
    sums = exchange(kernels.add(jnp.zeros(len(slot) * dim), sorted_place, sorted_bag, grad, dim))
    return kernels.update(rows, slot, jnp.arange(len(slot), dtype=i32), sums.reshape(-1, dim), params, dim, width)


def on_every_chip(mesh, fn):
    """Turns fn(one chip's arrays..., dim, width) into a function of the arrays of all chips."""
    chip = jax.sharding.PartitionSpec("chip")

    @functools.wraps(fn)
    def run(*args):
        *arrays, dim, width = args
        return jax.shard_map(functools.partial(fn, dim=dim, width=width), mesh=mesh, in_specs=chip, out_specs=chip,
                             check_vma=False)(*arrays)
    return run


class Ops(NamedTuple):
    fetch: object
    peek: object
    push: object


@functools.cache
def ops():
    """fetch, peek and push as PyTorch ops. Call it after torch.distributed.init_process_group."""
    mesh, chip = pallas.get_pallas_mesh("chip"), jax.sharding.PartitionSpec("chip")

    def op(fn, donate=()):
        return pallas.jax_op(f"tpurec::sharded_{fn.__name__}", on_every_chip(mesh, fn), mesh=mesh, donate_argnums=donate,
                             input_partition_specs=[chip] * len(inspect.signature(fn).parameters), output_partition_specs=chip)
    return Ops(op(fetch, donate=(0, 1, 2)), op(peek), op(push, donate=(0,)))
