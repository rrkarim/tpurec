"""HashEmbeddingBag: torch.nn.EmbeddingBag for ids of any size, without collisions, on TPU SparseCores."""
import torch
from jax import Array
from torch import nn
from torch_tpu._internal import pallas

from . import kernels


def _find(keys: Array, seen: Array, vecs: Array, hi: Array, lo: Array, now: Array, dim: int) -> tuple[Array, Array, Array, Array]:
    return tuple(kernels.find(keys, seen, vecs, hi, lo, now, dim))


def _peek(keys: Array, seen: Array, hi: Array, lo: Array) -> Array:
    return kernels.peek(keys, seen, hi, lo)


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
        padded = [_pad(x, f) for f, x in enumerate(features)]
        flat = torch.cat([x.flatten() for x in padded])
        flat = nn.functional.pad(flat, (0, -len(flat) % kernels.SCAN), value=-1)
        slot = self.slots(flat)

        parts = slot.split([x.numel() for x in padded] + [len(flat) - sum(x.numel() for x in padded)])
        sums = torch.cat([lookup(self.vecs, s.view(x.shape).contiguous(), self.dim) for s, x in zip(parts, padded)])
        if self.training and torch.is_grad_enabled():
            sums = sums.detach().requires_grad_()
            sums.register_hook(lambda grad: self._train(slot, padded, grad))
        out = [s[:len(x)] for s, x in zip(sums.split([len(x) for x in padded]), features)]
        if self.mode == "mean":
            out = [s / (x >= 0).sum(1, keepdim=True).clamp(min=1).to(s.device) for s, x in zip(out, features)]
        return out

    def slots(self, ids):
        """The slot of each tagged id; in training, new ids get one."""
        lo, hi = (x.contiguous().to(self.keys.device) for x in ids.view(torch.int32).view(-1, 2).unbind(1))  # halves of the int64
        if not self.training:
            return peek(self.keys, self.seen, hi, lo)
        self.step += 1
        now = torch.tensor(self.step, dtype=torch.int32).to(self.keys.device)
        self.keys, self.seen, self.vecs, slot = find(self.keys, self.seen, self.vecs, hi, lo, now, self.dim)
        return slot

    @torch.no_grad()
    def _train(self, slot, padded, grad):
        rows = sum(len(x) for x in padded)
        bag = torch.arange(rows, dtype=torch.int32).repeat_interleave(torch.cat([torch.full((len(x),), x.shape[1]) for x in padded]))
        bag = nn.functional.pad(bag, (0, len(slot) - len(bag))).to(grad.device)
        self.vecs = update(self.vecs, slot, bag, -self.lr * grad, self.dim)


def _pad(ids, feature):
    """Tags ids with their feature; pads to a multiple of 128 rows and a power of two of ids per row."""
    rows, k = ids.shape
    ids = torch.where(ids < 0, -1, ids | feature << 56)
    return nn.functional.pad(ids, (0, (1 << (k - 1).bit_length()) - k, 0, -rows % kernels.W), value=-1)
