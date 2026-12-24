"""HashEmbeddingBag: torch.nn.EmbeddingBag for ids of any size, without collisions, on TPU SparseCores."""
import functools
from itertools import groupby
from typing import NamedTuple

import torch
import torch.distributed as dist
from jax import Array
from torch import nn
from torch_tpu._internal import pallas

from . import kernels, sharding


def _find(keys: Array, seen: Array, vecs: Array, ids: Array, now: Array, width: int) -> tuple[Array, Array, Array, Array]:
    return tuple(kernels.find(keys, seen, vecs, ids[1::2], ids[::2], now, width))  # ids: the low and high halves of each int64


def _peek(keys: Array, seen: Array, ids: Array) -> Array:
    return kernels.peek(keys, seen, ids[1::2], ids[::2])


def _lookup(vecs: Array, slot: Array, dim: int, width: int) -> Array:
    return kernels.lookup(vecs, slot, dim, width)


def _update(vecs: Array, slot: Array, bag: Array, grad: Array, rule: Array, dim: int, width: int) -> Array:
    return kernels.update(vecs, slot, bag, grad, rule, dim, width)


# donated tensors are updated in place on the chip: use only the returned ones afterwards
find = pallas.jax_op("tpurec::find", _find, donate_argnums=(0, 1, 2))
peek = pallas.jax_op("tpurec::peek", _peek)
lookup = pallas.jax_op("tpurec::lookup", _lookup)
update = pallas.jax_op("tpurec::update", _update, donate_argnums=(0,))


def chips():
    """How many chips train together: one process each, after torch.distributed.init_process_group."""
    return dist.get_world_size() if dist.is_initialized() else 1


class Packed(NamedTuple):
    """A batch of ids, ready to copy to the TPU."""
    ids: torch.Tensor
    shapes: list
    batch: int
    count: torch.Tensor | None


class HashEmbeddingBag(nn.Module):
    """One table for all features. forward: a list of id tensors [batch, ids per sample] -> [features, batch, dim].

    ids: int64 on the host, 0 <= id < 2^56, -1 for padding. New ids are added as they come; when their two
    buckets are full, the least recently used id is dropped. The table trains itself during backward(), with SGD or Adam.
    Adam works like torch.optim.SparseAdam: only the ids of the batch change. It takes three times the memory.
    In eval mode nothing changes, and unknown ids read as zero. Save and load it with tpurec.save and tpurec.load.

    With torch.distributed the slots are spread over all chips, and every chip can use every id. Each chip passes its
    own part of the batch, always the same shapes on all of them; the gradients of all chips add up.
    """

    def __init__(self, slots: int, dim: int, lr: float, device="tpu", mode="mean", optimizer="sgd", betas=(0.9, 0.999), eps=1e-8):
        super().__init__()
        self.dim, self.lr, self.mode, self.step, self.chips = dim, lr, mode, 0, chips()
        if optimizer not in ("sgd", "adam"):
            raise ValueError("optimizer: sgd or adam")
        self.adam, self.width = (*betas, eps) if optimizer == "adam" else None, dim * (3 if optimizer == "adam" else 1)
        if slots & (slots - 1) or self.chips & (self.chips - 1) or dim % 8 or mode not in ("mean", "sum"):
            raise ValueError("slots and chips: powers of two; dim: a multiple of 8; mode: mean or sum")
        if (slots := slots // self.chips) < 1024:
            raise ValueError("slots: at least 1024 per chip")
        self.register_buffer("keys", torch.full((2 * slots,), -1, dtype=torch.int32, device=device), persistent=False)
        self.register_buffer("seen", torch.full((slots,), -1, dtype=torch.int32, device=device), persistent=False)
        self.register_buffer("vecs", torch.zeros(slots * self.width, device=device), persistent=False)

    def pack(self, features: list[torch.Tensor]) -> Packed:
        """The host's share of forward. Loader threads can do it ahead of time: it doesn't touch the TPU."""
        padded = [_pad(x) for x in features]
        flat = torch.cat([x.flatten() for x in padded])
        ids = self.encode(torch.where(flat < 0, -1, flat | _tags(tuple(x.numel() for x in padded))))
        count = None
        if self.mode == "mean" and any(x.shape[1] > 1 for x in padded):
            count = torch.cat([(x >= 0).sum(1) for x in padded]).clamp(min=1)[:, None].float()
        return Packed(ids, [x.shape for x in padded], len(features[0]), count)

    def forward(self, features: list[torch.Tensor] | Packed) -> torch.Tensor:
        ids, shapes, batch, count = features if isinstance(features, Packed) else self.pack(features)
        # non_blocking: a plain copy waits for everything queued on the TPU, not just for itself
        ids = ids.to(self.keys.device, non_blocking=True)
        runs = tuple((sum(n for n, _ in g), k) for k, g in groupby(shapes, lambda x: x[1]))  # one lookup per run of equal k
        bag, width, back = _bags(runs, ids.device), self.width, None
        if self.chips == 1:
            slot, vecs = self.slots(ids), self.vecs  # in this order: find donates the old vecs
        else:
            (vecs, slot, *back), width = self.fetch(ids, bag), self.dim  # vecs: only the batch's vectors
        parts = slot.split([n * k for n, k in runs])
        sums = torch.cat([lookup(vecs, s.reshape(n, k), self.dim, width) for s, (n, k) in zip(parts, runs)])
        if self.training and torch.is_grad_enabled():
            sums = sums.detach().requires_grad_()
            sums.register_hook(lambda grad: self._train(slot, bag, grad, back))
        out = sums if count is None else sums / count.to(sums.device, non_blocking=True)
        return out.view(len(shapes), -1, self.dim)[:, :batch]

    def encode(self, ids):
        """What the TPU gets for these tagged ids: the two halves of each."""
        return ids.view(torch.int32)

    def slots(self, ids):
        """The slot of each id; in training, new ids get one."""
        if not self.training:
            return peek(self.keys, self.seen, ids)
        self.keys, self.seen, self.vecs, slot = find(self.keys, self.seen, self.vecs, ids, self._now(), self.width)
        return slot

    def fetch(self, ids, bag):
        """The batch's vectors, from all chips; which one each id has; and what push needs."""
        fetch, peek, _ = sharding.ops()
        if not self.training:
            return peek(self.keys, self.seen, self.vecs, ids, bag, self.dim, self.width)
        self.keys, self.seen, self.vecs, *out = fetch(self.keys, self.seen, self.vecs, ids, bag, self._now()[None], self.dim, self.width)
        return out

    def _now(self):
        self.step += 1
        return torch.tensor(self.step, dtype=torch.int32).to(self.keys.device, non_blocking=True)

    @torch.no_grad()
    def _train(self, slot, bag, grad, back):
        rule = (self.lr,)
        if self.adam:
            b1, b2, eps = self.adam
            rule = self.lr * (1 - b2 ** self.step) ** 0.5 / (1 - b1 ** self.step), b1, b2, eps
        step, at = (update, (slot, bag)) if back is None else (sharding.ops()[2], back)
        self.vecs = step(self.vecs, *at, grad, _rule(rule, grad.device), self.dim, self.width)


@functools.lru_cache(8)
def _bags(runs, device):
    """The bag each id belongs to."""
    rows = torch.arange(sum(n for n, _ in runs), dtype=torch.int32)
    return rows.repeat_interleave(torch.cat([torch.full((n,), k) for n, k in runs])).to(device)


@functools.lru_cache(8)
def _rule(values, device):
    """The optimizer's numbers, on the TPU."""
    return torch.tensor(values + (0.0,) * (kernels.L - len(values)), dtype=torch.float32).to(device, non_blocking=True)


@functools.lru_cache(8)
def _tags(sizes):
    """The feature each id belongs to, in its top byte."""
    return (torch.arange(len(sizes)) << 56).repeat_interleave(torch.tensor(sizes))


def _pad(ids):
    """Pads to a multiple of 128 rows and a power of two of ids per row."""
    rows, k = ids.shape
    return nn.functional.pad(ids, (0, (1 << (k - 1).bit_length()) - k, 0, -rows % kernels.W), value=-1)
