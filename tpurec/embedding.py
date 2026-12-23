"""HashEmbeddingBag: torch.nn.EmbeddingBag for ids of any size, without collisions, on TPU SparseCores."""
import functools
from itertools import groupby

import torch
from jax import Array
from torch import nn
from torch_tpu._internal import pallas

from . import kernels


def _find(keys: Array, seen: Array, vecs: Array, ids: Array, now: Array, dim: int) -> tuple[Array, Array, Array, Array]:
    return tuple(kernels.find(keys, seen, vecs, ids[1::2], ids[::2], now, dim))  # ids: the low and high halves of each int64


def _peek(keys: Array, seen: Array, ids: Array) -> Array:
    return kernels.peek(keys, seen, ids[1::2], ids[::2])


def _lookup(vecs: Array, slot: Array, dim: int) -> Array:
    return kernels.lookup(vecs, slot, dim)


def _update(vecs: Array, slot: Array, bag: Array, step: Array, dim: int) -> Array:
    return kernels.update(vecs, slot, bag, step, dim)


# donated tensors are updated in place on the chip: use only the returned ones afterwards
find = pallas.jax_op("tpurec::find", _find, donate_argnums=(0, 1, 2))
peek = pallas.jax_op("tpurec::peek", _peek)
lookup = pallas.jax_op("tpurec::lookup", _lookup)
update = pallas.jax_op("tpurec::update", _update, donate_argnums=(0,))


class HashEmbeddingBag(nn.Module):
    """One table for all features. forward: a list of id tensors [batch, ids per sample] -> a list of [batch, dim].

    ids: int64 on the host, 0 <= id < 2^56, -1 for padding. New ids are added as they come; when their two
    buckets are full, the least recently used id is dropped. The table trains itself with SGD during backward().
    In eval mode nothing changes, and unknown ids read as zero. Save and load it with tpurec.save and tpurec.load.
    """

    def __init__(self, slots: int, dim: int, lr: float, device="tpu", mode="mean"):
        super().__init__()
        if slots & (slots - 1) or slots < 1024 or dim % 8 or mode not in ("mean", "sum"):
            raise ValueError("slots: a power of two, at least 1024; dim: a multiple of 8; mode: mean or sum")
        self.dim, self.lr, self.mode, self.step = dim, lr, mode, 0
        self.register_buffer("keys", torch.full((2 * slots,), -1, dtype=torch.int32, device=device), persistent=False)
        self.register_buffer("seen", torch.full((slots,), -1, dtype=torch.int32, device=device), persistent=False)
        self.register_buffer("vecs", torch.zeros(slots * dim, device=device), persistent=False)

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        padded = [_pad(x) for x in features]
        flat = torch.cat([x.flatten() for x in padded])
        slot = self.slots(torch.where(flat < 0, -1, flat | _tags(tuple(x.numel() for x in padded))))

        shapes = [(sum(len(x) for x in g), k) for k, g in groupby(padded, lambda x: x.shape[1])]  # one lookup per run of equal k
        parts = slot.split([n * k for n, k in shapes])
        sums = torch.cat([lookup(self.vecs, s.reshape(n, k), self.dim) for s, (n, k) in zip(parts, shapes)])
        if self.training and torch.is_grad_enabled():
            sums = sums.detach().requires_grad_()
            sums.register_hook(lambda grad: self._train(slot, tuple(shapes), grad))
        if self.mode == "mean" and any(k > 1 for _, k in shapes):
            count = torch.cat([(x >= 0).sum(1) for x in padded]).clamp(min=1)
            sums = sums / count[:, None].float().to(sums.device, non_blocking=True)
        return [s[:len(x)] for s, x in zip(sums.split([len(x) for x in padded]), features)]

    def slots(self, ids):
        """The slot of each tagged id; in training, new ids get one."""
        # non_blocking: a plain copy waits for everything queued on the TPU, not just for itself
        ids = ids.view(torch.int32).to(self.keys.device, non_blocking=True)
        if not self.training:
            return peek(self.keys, self.seen, ids)
        self.step += 1
        now = torch.tensor(self.step, dtype=torch.int32).to(self.keys.device, non_blocking=True)
        self.keys, self.seen, self.vecs, slot = find(self.keys, self.seen, self.vecs, ids, now, self.dim)
        return slot

    @torch.no_grad()
    def _train(self, slot, shapes, grad):
        self.vecs = update(self.vecs, slot, _bags(shapes, grad.device), -self.lr * grad, self.dim)


@functools.lru_cache(8)
def _bags(shapes, device):
    """The bag each id belongs to."""
    rows = torch.arange(sum(n for n, _ in shapes), dtype=torch.int32)
    return rows.repeat_interleave(torch.cat([torch.full((n,), k) for n, k in shapes])).to(device)


@functools.lru_cache(8)
def _tags(sizes):
    """The feature each id belongs to, in its top byte."""
    return (torch.arange(len(sizes)) << 56).repeat_interleave(torch.tensor(sizes))


def _pad(ids):
    """Pads to a multiple of 128 rows and a power of two of ids per row."""
    rows, k = ids.shape
    return nn.functional.pad(ids, (0, (1 << (k - 1).bit_length()) - k, 0, -rows % kernels.W), value=-1)
