"""Checks the table on a TPU against simple references. Skipped without one. On 4 chips: torchrun --nproc_per_node=4 -m pytest"""
import os

import numpy as np
import pytest
import torch
import torch.distributed as dist
from jax import Array

torch_tpu = pytest.importorskip("torch_tpu")
if not torch.accelerator.is_available():
    pytest.skip("needs a TPU", allow_module_level=True)

from torch_tpu._internal import pallas  # noqa: E402

from tpurec import HashEmbeddingBag, kernels  # noqa: E402

DIM, LR = 16, 0.5
if "RANK" in os.environ:
    dist.init_process_group(backend="tpu_dist")
CHIP, CHIPS = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def _buckets(hi: Array, lo: Array, n: int) -> tuple[Array, Array]:
    return tuple(kernels.two_buckets(hi, lo, n))


find_buckets = pallas.jax_op("tpurec_tests::buckets", _buckets)


@pytest.mark.parametrize("optimizer", ["sgd", "adam"])
def test_trains_like_pytorch(optimizer):
    """Against nn.Embedding with a row for every (feature, id), trained by torch.optim.SGD or SparseAdam on the CPU."""
    rng, B, rows = np.random.default_rng(0), 300, {}  # B: samples per chip
    table = HashEmbeddingBag(1 << 16, DIM, LR, torch.accelerator.current_accelerator(), optimizer=optimizer)
    none = 10_000  # padding: a row that stays zero
    ref = torch.nn.Embedding(none + 1, DIM, sparse=True, _weight=torch.zeros(none + 1, DIM, dtype=torch.float64))
    train = {"sgd": torch.optim.SGD, "adam": torch.optim.SparseAdam}[optimizer](ref.parameters(), lr=LR)

    def want(f, ids):
        at = torch.tensor([[rows.setdefault((f, i), len(rows)) if i >= 0 else none for i in bag] for bag in ids.tolist()])
        real = (at < none)[..., None]
        return (ref(at) * real).sum(1) / real.sum(1).clamp(min=1)

    mine = slice(CHIP * B, (CHIP + 1) * B)
    for step in range(5):
        ids = [rng.integers(0, 3000, (CHIPS * B, k)) * 1_000_003 for k in (1, 3, 8)]
        ids[1][rng.random(ids[1].shape) < 0.3] = -1  # padding
        ids[2][rng.random(ids[2].shape) < 0.3] = 7   # a very popular id
        features = [torch.from_numpy(x[mine]) for x in ids]
        out = table(table.pack(features) if step % 2 else features)
        right = torch.stack([want(f, x) for f, x in enumerate(ids)])
        np.testing.assert_allclose(out.detach().cpu(), right.detach()[:, mine], atol=2e-4)
        grad = torch.from_numpy(rng.standard_normal(right.shape).astype(np.float32))
        out.backward(grad[:, mine].to(out.device))
        train.zero_grad()
        right.backward(grad.double())
        train.step()
    table.eval()
    unknown = torch.full((B, 1), 5)
    got = table([features[0], unknown]).cpu()  # eval: reads the same vectors, adds nothing
    np.testing.assert_allclose(got[0], want(0, ids[0]).detach()[mine], atol=2e-4)
    assert not got[1].any() and not table([features[0], unknown])[1].any()


@pytest.mark.skipif(CHIPS > 1, reason="reads one chip's table directly")
@pytest.mark.parametrize("slots, new_ids", [(1 << 16, 30_000), (1 << 12, 100_000), (1 << 10, 100_000)])
def test_slots_and_lru_match_one_at_a_time(slots, new_ids):
    rng, table = np.random.default_rng(slots), HashEmbeddingBag(slots, DIM, LR, torch.accelerator.current_accelerator(), optimizer="adam")
    keys, seen = np.full(slots, -1), np.full(slots, -1)
    for now in range(1, 6):
        ids = rng.integers(0, new_ids, 2048) * 1_000_003
        table.rows, old = torch.ones_like(table.rows), keys.copy()
        table([torch.from_numpy(ids[:, None])])
        lo, hi = torch.from_numpy(ids).view(torch.int32).view(-1, 2).unbind(1)
        buckets = [b.cpu().numpy() for b in find_buckets(hi.contiguous().to("tpu"), lo.contiguous().to("tpu"), slots // 16)]
        places = [[b * 16 + np.arange(16) for b in pair] for pair in zip(*buckets)]
        for x, (a, b) in zip(ids, places):  # refresh the ids already there
            seen[[s for s in (*a, *b) if keys[s] == x]] = now
        for x, (a, b) in zip(ids, places):  # then place the new ones
            if x in keys[a] or x in keys[b]:
                continue
            a = b if (seen[b].min(), -(seen[b] < 0).sum()) < (seen[a].min(), -(seen[a] < 0).sum()) else a
            if seen[a].min() < now:
                s = a[seen[a].argmin()]
                keys[s], seen[s] = x, now
        got = table.keys.cpu().numpy().reshape(-1, 32)
        np.testing.assert_array_equal(((got[:, :16].astype(np.int64) << 32) | got[:, 16:].view(np.uint32)).reshape(-1), keys)
        np.testing.assert_array_equal(table.last_used.cpu().numpy(), seen)
        rows = table.rows.cpu().numpy().reshape(slots, -1)  # a new id starts from zeros, Adam's averages too
        np.testing.assert_array_equal(rows, np.repeat((keys == old)[:, None], rows.shape[1], 1))
