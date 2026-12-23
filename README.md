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
pytest tests/test_compile.py   # no TPU needed
pytest                         # on a TPU
```
