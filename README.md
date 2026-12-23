# tpurec

Collision-free hash embeddings for PyTorch, running on TPU SparseCores.

Use raw 64-bit ids directly: no vocabulary, no `id % table_size`. Each id gets its own row, found by
comparing the whole id. When the table is full, the least recently used ids make room.

```python
from tpurec import HashEmbeddingBag

table = HashEmbeddingBag(slots=1 << 26, dim=16, lr=0.05, device="tpu")
user, items = table([user_ids, item_ids])   # int64 tensors [batch, ids per sample] -> [batch, 16] each
loss(user, items).backward()                # also updates the table (SGD)
```

## Install

```bash
pip install -e . --extra-index-url https://download.pytorch.org/whl/cpu
```

Needs a TPU v6e and [TorchTPU](https://github.com/google-pytorch/torch_tpu).

## Train a DLRM

```bash
python examples/dlrm.py
```

## Save and load

```python
done = tpurec.save("gs://bucket/run/1000", model, optimizer, step=1000)  # returns once the TPU is free
done.result()                                                             # wait for the files
step = tpurec.load(tpurec.latest("gs://bucket/run"), model, optimizer)["step"]
```

Tables go as raw 64 MB chunks, many at once, to a folder or a bucket. An unfinished save is never picked up.

## Criteo

`examples/criteo.py` trains a DLRM on the Criteo Kaggle logs (45.8M ads), tests on the last day, and resumes
from its checkpoints. `--modulo` runs the same model with the usual `id % rows` for comparison.

One pass on one v6e chip, dim 16, batch 16,384, table learning rate 0.003 (0.01 is unstable). The data has 29.6M different ids:

| rows | seed | tpurec AUC | `id % rows` AUC |
|---|---|---|---|
| 67M | 0 | 0.80475 | 0.80463 |
| 67M | 1 | 0.80504 | 0.80501 |
| 1M | 0 | 0.80219 | 0.80394 |

With room for every id the two tie. With far too few rows, sharing a row beats dropping the least recently used id.

A step of 16,384 samples takes 8.6 ms, against 7.1 ms for `id % rows`. Whole runs at 67M rows, input included, vary: 1.2-1.5M
samples/s against 1.3-1.8M (three runs each).

A 10.2 GB table (134M rows) saves to a bucket in 14.4 s, with the TPU stalled for 4.5 s, and loads in 11.3 s.

## How it works

| Step | Runs on | What it does |
|---|---|---|
| `find` | SparseCores | Hashes each id to two buckets of 16 slots, compares keys, inserts new ids |
| `lookup` | SparseCores | Reads the rows and sums them per sample |
| `update` | SparseCores | Adds the gradients of equal ids together and writes each row once |

Keys, last-used times and vectors all live in HBM. Each of the chip's 32 SparseCore tiles writes only
its own part of the table, so inserts need no atomics. The kernels are in
[`kernels.py`](tpurec/kernels.py), written in JAX Pallas and registered as PyTorch ops.
The idea follows Meta's [MPZCH](https://arxiv.org/abs/2602.17050).

## Limits

One v6e chip, plain SGD for the table, ids below 2^56.

## Test

```bash
pytest tests/test_compile.py tests/test_checkpoint.py   # no TPU needed
pytest                                                  # on a TPU
```
