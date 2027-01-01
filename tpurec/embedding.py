"""HashEmbeddingBag: like torch.nn.EmbeddingBag, for ids of any size, without collisions, on TPU SparseCores."""
import functools
from itertools import groupby
from typing import NamedTuple

import torch
import torch.distributed as dist
from jax import Array
from torch import nn
from torch_tpu._internal import pallas

from . import kernels, sharding

ID_BITS = 56  # the bits above hold the number of the id's feature; the top bit stays 0
MAX_FEATURES = 1 << (63 - ID_BITS)


# ---------------------------------------------------------------- the kernels as PyTorch ops
# ids: the low and high half of each int64, one after the other

def _find(keys: Array, last_used: Array, rows: Array, ids: Array, step: Array, width: int) -> tuple[Array, Array, Array, Array]:
    return tuple(kernels.find(keys, last_used, rows, ids[1::2], ids[::2], step, width))


def _peek(keys: Array, last_used: Array, ids: Array) -> Array:
    return kernels.peek(keys, last_used, ids[1::2], ids[::2])


def _lookup(rows: Array, slot: Array, dim: int, width: int) -> Array:
    return kernels.lookup(rows, slot, dim, width)


def _update(rows: Array, slot: Array, bag: Array, grad: Array, params: Array, dim: int, width: int) -> Array:
    return kernels.update(rows, slot, bag, grad, params, dim, width)


# Donated tensors are updated in place on the chip. Afterwards they are gone: use only the returned ones.
find = pallas.jax_op("tpurec::find", _find, donate_argnums=(0, 1, 2))
peek = pallas.jax_op("tpurec::peek", _peek)
lookup = pallas.jax_op("tpurec::lookup", _lookup)
update = pallas.jax_op("tpurec::update", _update, donate_argnums=(0,))


# ---------------------------------------------------------------- the module

def chip_count():
    """How many chips train together: one process each, after torch.distributed.init_process_group."""
    return dist.get_world_size() if dist.is_initialized() else 1


class Packed(NamedTuple):
    """A batch of ids, ready to copy to the TPU."""
    ids: torch.Tensor
    shapes: list                  # of each feature, after padding
    batch: int                    # samples, before padding
    lengths: torch.Tensor | None  # ids per bag, to divide by; None if there is nothing to divide


class HashEmbeddingBag(nn.Module):
    """One embedding table for all features.

    Call it with a list of int64 tensors on the host, one per feature, each [batch, ids per sample]. An id is
    0 <= id < 2^56, or -1 for padding. The result is [features, batch, dim]: the mean or sum of each sample's vectors.

    In training, new ids get a row as they come. When both buckets of an id are full, the least recently used id there
    is dropped. The table updates itself during backward(), so don't pass it to an optimizer. Adam works like
    torch.optim.SparseAdam, which changes only the ids of the batch, and needs three times the memory for its rows.

    In eval mode nothing changes, and unknown ids read as zero.

    With torch.distributed, the slots are spread over all chips and every chip can use every id. Each chip passes its own
    part of the batch, and all must pass the same shapes. The gradients of all chips add up.

    slots: rows in the table, on all chips together; a power of two
    dim:   numbers per vector; a multiple of 8
    """

    def __init__(self, slots: int, dim: int, lr: float, device="tpu", mode="mean", optimizer="sgd", betas=(0.9, 0.999), eps=1e-8):
        super().__init__()
        self.chips = chip_count()
        for name, number in (("slots", slots), ("the number of chips", self.chips)):
            if number & (number - 1):
                raise ValueError(f"{name} must be a power of two, not {number}")
        if slots < 1024 * self.chips:
            raise ValueError("slots must be at least 1024 per chip")
        if dim % kernels.LANES:
            raise ValueError(f"dim must be a multiple of {kernels.LANES}, not {dim}")
        if mode not in ("mean", "sum"):
            raise ValueError("mode must be mean or sum")
        if optimizer not in ("sgd", "adam"):
            raise ValueError("optimizer must be sgd or adam")

        self.dim, self.mode = dim, mode
        self.lr, self.optimizer, self.betas, self.eps = lr, optimizer, betas, eps
        self.width = 3 * dim if optimizer == "adam" else dim  # Adam keeps its two averages beside each vector
        self.step = 0

        slots //= self.chips
        empty = functools.partial(torch.full, fill_value=-1, dtype=torch.int32, device=device)
        self.register_buffer("keys", empty((2 * slots,)), persistent=False)  # saved by tpurec.save, not by state_dict
        self.register_buffer("last_used", empty((slots,)), persistent=False)
        self.register_buffer("rows", torch.zeros(slots * self.width, device=device), persistent=False)

    def pack(self, features: list[torch.Tensor]) -> Packed:
        """The host's share of forward. Loader threads can do it ahead of time, because it doesn't touch the TPU."""
        if len(features) > MAX_FEATURES:
            raise ValueError(f"a table takes at most {MAX_FEATURES} features, not {len(features)}")
        padded = [_pad(ids) for ids in features]
        ids = torch.cat([x.flatten() for x in padded])
        ids = torch.where(ids < 0, -1, ids | _feature_bits(tuple(x.numel() for x in padded)))
        lengths = None
        if self.mode == "mean" and any(x.shape[1] > 1 for x in padded):
            lengths = torch.cat([(x >= 0).sum(1) for x in padded]).clamp(min=1)[:, None].float()
        return Packed(self._encode(ids), [x.shape for x in padded], len(features[0]), lengths)

    def forward(self, features: list[torch.Tensor] | Packed) -> torch.Tensor:
        batch = features if isinstance(features, Packed) else self.pack(features)
        ids = _to_device(batch.ids, self.keys.device)
        groups = tuple((sum(bags for bags, _ in group), k) for k, group in groupby(batch.shapes, lambda shape: shape[1]))
        bag = _bag_of_each_id(groups, ids.device)

        if self.chips == 1:
            slot = self._find(ids)
            rows, width, route = self.rows, self.width, None  # after _find, which replaces self.rows
        else:
            rows, slot, *route = self._fetch(ids, bag)  # rows: only the vectors of this batch
            width = self.dim

        slots = slot.split([bags * k for bags, k in groups])
        sums = torch.cat([lookup(rows, s.reshape(bags, k), self.dim, width) for s, (bags, k) in zip(slots, groups)])
        if self.training and torch.is_grad_enabled():
            sums = sums.detach().requires_grad_()
            sums.register_hook(lambda grad: self._update(slot, bag, grad, route))
        out = sums if batch.lengths is None else sums / _to_device(batch.lengths, sums.device)
        return out.view(len(batch.shapes), -1, self.dim)[:, :batch.batch]

    def _encode(self, ids):
        """What the TPU gets for these ids: the two halves of each."""
        return ids.view(torch.int32)

    def _find(self, ids):
        """One chip: the slot of each id. In training, new ids get one."""
        if not self.training:
            return peek(self.keys, self.last_used, ids)
        self.keys, self.last_used, self.rows, slot = find(self.keys, self.last_used, self.rows, ids, self._next_step(), self.width)
        return slot

    def _fetch(self, ids, bag):
        """Many chips: the vectors of this batch, which of them each id has, and in training what push needs."""
        ops, table, sizes = sharding.ops(), (self.keys, self.last_used, self.rows), (self.dim, self.width)
        if not self.training:
            return ops.peek(*table, ids, bag, *sizes)
        self.keys, self.last_used, self.rows, *out = ops.fetch(*table, ids, bag, self._next_step()[None], *sizes)
        return out

    def _next_step(self):
        self.step += 1
        return _to_device(torch.tensor(self.step, dtype=torch.int32), self.keys.device)

    @torch.no_grad()
    def _update(self, slot, bag, grad, route):
        """Trains the rows of this batch. Called by backward()."""
        params = (self.lr,)
        if self.optimizer == "adam":
            beta1, beta2 = self.betas
            lr = self.lr * (1 - beta2 ** self.step) ** 0.5 / (1 - beta1 ** self.step)  # corrects for averages that start at zero
            params = lr, beta1, beta2, self.eps
        params = _on_device(params, grad.device)
        if route is None:
            self.rows = update(self.rows, slot, bag, grad, params, self.dim, self.width)
        else:
            self.rows = sharding.ops().push(self.rows, *route, grad, params, self.dim, self.width)


# ---------------------------------------------------------------- helpers

def _to_device(x, device):
    """Copies without waiting. A plain copy would wait for everything queued on the TPU, not just for itself."""
    return x.to(device, non_blocking=True)


@functools.lru_cache(8)
def _on_device(numbers, device):
    """A few numbers as a tensor of LANES floats."""
    return _to_device(torch.tensor(numbers + (0.0,) * (kernels.LANES - len(numbers)), dtype=torch.float32), device)


@functools.lru_cache(8)
def _bag_of_each_id(groups, device):
    """groups: (bags, ids per bag) for each run of features with equally many ids."""
    bags = torch.arange(sum(bags for bags, _ in groups), dtype=torch.int32)
    return bags.repeat_interleave(torch.cat([torch.full((bags,), k) for bags, k in groups])).to(device)


@functools.lru_cache(8)
def _feature_bits(sizes):
    """The number of its feature for each id, in the top bits. sizes: ids per feature."""
    return (torch.arange(len(sizes)) << ID_BITS).repeat_interleave(torch.tensor(sizes))


def _pad(ids):
    """Pads with -1 to a multiple of BLOCK samples and to a power of two of ids per sample, as the kernels need."""
    samples, k = ids.shape
    return nn.functional.pad(ids, (0, (1 << (k - 1).bit_length()) - k, 0, -samples % kernels.BLOCK), value=-1)
