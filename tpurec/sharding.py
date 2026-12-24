"""A table spread over many chips: each chip owns the ids whose hash starts with its number.

fetch: ids -> drop repeats -> [all-to-all] -> the owner finds their slots and reads the vectors -> [all-to-all] -> rows
push:  gradients -> summed per row -> [all-to-all] -> the owner updates its table
Every function here runs on all chips at once, on each chip's own part ("chip" is the axis between them).
"""
import functools
import inspect

import jax
import jax.numpy as jnp
from jax import Array
from torch_tpu._internal import pallas

from . import kernels
from .kernels import W, i32


def room(n, chips):
    """How many of a batch's n ids fit in the message to one chip. A hash spreads different ids evenly: 6 sigma is plenty."""
    return -int(-(n / chips + 6 * (n / chips) ** 0.5) // W) * W


def swap(x):
    """x [chips * room]: part i goes to chip i, and part i of the result came from chip i. Flat: XLA re-lays out narrow arrays."""
    return jax.lax.all_to_all(x, "chip", 0, 0, tiled=True)


def route(ids, bag, chips):
    """-> (hi, lo: what to send, each id once; row: where in the message each id is; at, by: row and bag, sorted by row)."""
    hi, lo, last = ids[1::2], ids[::2], jnp.uint32(0xFFFFFFFF)
    N, C, bits = len(hi), room(len(hi), chips), chips.bit_length() - 1
    order = jnp.where(hi < 0, last, kernels.mix(hi, lo, 0x3C6EF372))
    order, hi, lo, by, place = jax.lax.sort((order, hi, lo, bag, jnp.arange(N, dtype=i32)), num_keys=1)
    new = (hi >= 0) & ((hi != jnp.roll(hi, 1)) | (lo != jnp.roll(lo, 1)) | (jnp.arange(N) == 0))
    count = jnp.concatenate([jnp.zeros(1, i32), jnp.cumsum(new, dtype=i32)])
    owner = (order >> (32 - bits)).astype(i32)
    start = count[jnp.searchsorted(order, jnp.arange(chips, dtype=jnp.uint32) << (32 - bits), method="compare_all")]
    nth = count[1:] - 1 - start[owner]
    at = jnp.where((hi >= 0) & (nth < C), owner * C + nth, -1)
    send = [kernels.scatter(jnp.full(chips * C, -1, i32), jnp.where(new, at, -1), x) for x in (hi, lo)]
    return *send, kernels.scatter(jnp.full(N, -1, i32), place, at), at, by


def fetch(keys: Array, seen: Array, vecs: Array, ids: Array, bag: Array, now: Array, dim: int, width: int) -> tuple[Array, ...]:
    """-> keys, seen, vecs; rows, row: the batch's vectors and which one each id has; slot, at, by: for push."""
    hi, lo, row, at, by = route(ids, bag, jax.lax.axis_size("chip"))
    keys, seen, vecs, slot = kernels.find(keys, seen, vecs, swap(hi), swap(lo), now[0], width)
    return keys, seen, vecs, swap(kernels.lookup(vecs, slot[:, None], dim, width).reshape(-1)), row, slot, at, by


def peek(keys: Array, seen: Array, vecs: Array, ids: Array, bag: Array, dim: int, width: int) -> tuple[Array, ...]:
    """-> rows, row. Changes nothing."""
    hi, lo, row, *_ = route(ids, bag, jax.lax.axis_size("chip"))
    slot = kernels.peek(keys, seen, swap(hi), swap(lo))
    return swap(kernels.lookup(vecs, slot[:, None], dim, width).reshape(-1)), row


def push(vecs: Array, slot: Array, at: Array, by: Array, grad: Array, rule: Array, dim: int, width: int) -> Array:
    """kernels.update for the ids of all chips."""
    rows = swap(kernels.add(jnp.zeros(len(slot) * dim), at, by, grad, dim))
    return kernels.update(vecs, slot, jnp.arange(len(slot), dtype=i32), rows.reshape(-1, dim), rule, dim, width)


def over(mesh, fn):
    """fn, run on every chip's part of the arrays."""
    @functools.wraps(fn)
    def run(*args):
        P, (*parts, dim, width) = jax.sharding.PartitionSpec("chip"), args
        return jax.shard_map(functools.partial(fn, dim=dim, width=width), mesh=mesh, in_specs=P, out_specs=P, check_vma=False)(*parts)
    return run


@functools.cache
def ops():
    """fetch, peek and push as PyTorch ops. Call it after torch.distributed.init_process_group."""
    mesh, P = pallas.get_pallas_mesh("chip"), jax.sharding.PartitionSpec("chip")
    return [pallas.jax_op(f"tpurec::sharded_{fn.__name__}", over(mesh, fn), mesh=mesh, donate_argnums=donate,
                          input_partition_specs=[P] * len(inspect.signature(fn).parameters), output_partition_specs=P)
            for fn, donate in ((fetch, (0, 1, 2)), (peek, ()), (push, (0,)))]
