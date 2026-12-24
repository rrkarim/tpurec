"""Checks the table on a TPU against simple references. Skipped without one."""
import numpy as np
import pytest
import torch
from jax import Array

torch_tpu = pytest.importorskip("torch_tpu")
if not torch.accelerator.is_available():
    pytest.skip("needs a TPU", allow_module_level=True)

from torch_tpu._internal import pallas  # noqa: E402

from tpurec import HashEmbeddingBag, kernels  # noqa: E402

DIM, LR = 16, 0.5


def _buckets(hi: Array, lo: Array, n: int) -> tuple[Array, Array]:
    return tuple(kernels.buckets(hi, lo, n))


find_buckets = pallas.jax_op("tpurec_tests::buckets", _buckets)


def test_trains_like_a_dict_of_vectors():
    rng, table = np.random.default_rng(0), HashEmbeddingBag(1 << 16, DIM, LR, torch.accelerator.current_accelerator())
    vecs = {}  # (feature, id) -> vector
    for step in range(5):
        ids = [rng.integers(0, 3000, (300, k)) * 1_000_003 for k in (1, 3, 8)]
        ids[1][rng.random(ids[1].shape) < 0.3] = -1  # padding
        ids[2][rng.random(ids[2].shape) < 0.3] = 7   # a very popular id
        features = [torch.from_numpy(x) for x in ids]
        out = table(table.pack(features) if step % 2 else features)
        grads = [rng.standard_normal((300, DIM)).astype(np.float32) for _ in ids]
        steps = []
        for f, (x, y, g) in enumerate(zip(ids, out, grads)):
            for bag, got, grad in zip(x, y.detach().cpu().numpy(), g):
                real = [i for i in bag if i >= 0]
                want = sum((vecs.get((f, i), np.zeros(DIM)) for i in real), np.zeros(DIM)) / max(len(real), 1)
                np.testing.assert_allclose(got, want, atol=1e-4)
                steps += [((f, i), -LR * grad / len(real)) for i in real]
        out.backward(torch.from_numpy(np.stack(grads)).to(out.device))
        for key, step in steps:
            vecs[key] = vecs.get(key, np.zeros(DIM)) + step


@pytest.mark.parametrize("slots, new_ids", [(1 << 16, 30_000), (1 << 12, 100_000), (1 << 10, 100_000)])
def test_slots_and_lru_match_one_at_a_time(slots, new_ids):
    rng, table = np.random.default_rng(slots), HashEmbeddingBag(slots, DIM, LR, torch.accelerator.current_accelerator())
    keys, seen = np.full(slots, -1), np.full(slots, -1)
    for now in range(1, 6):
        ids = rng.integers(0, new_ids, 2048) * 1_000_003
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
        np.testing.assert_array_equal(table.seen.cpu().numpy(), seen)
