# tpurec

Collision-free hash embeddings for recommendation models in PyTorch, running on the SparseCores of a TPU.

- **Raw 64-bit ids.** No vocabulary, no `id % table_size`, no index on the host.
- **No collisions.** The whole id is compared, so two ids never share a row.
- **Never full.** When there is no room, the least recently used id makes some.
- **SGD or Adam**, one chip or many, and fast checkpoints.

```python
from tpurec import HashEmbeddingBag

table = HashEmbeddingBag(slots=1 << 26, dim=16, lr=0.05, device="tpu")
user, items = table([user_ids, item_ids])   # int64 tensors [batch, ids per sample] -> [batch, 16] each
loss(user, items).backward()                # also updates the table
```

## Install

Needs a TPU v6e and [TorchTPU](https://github.com/google-pytorch/torch_tpu).

```bash
git clone https://github.com/rrkarim/tpurec && cd tpurec
pip install -e . --extra-index-url https://download.pytorch.org/whl/cpu
python examples/dlrm.py
```

The versions of jax, libtpu and torch_tpu are pinned: the kernels use parts of them that still change.

## Use

**Adam.** `HashEmbeddingBag(..., lr=1e-3, optimizer="adam")` matches `torch.optim.SparseAdam`: only the ids of the batch
change. A row takes three times the memory.

**Loader threads** can prepare ids ahead of time with `table.pack([user_ids, item_ids])`; pass the result to `table`. Use
the TPU itself from one thread only. TorchTPU can merge the work of two threads into a new program, and compiling one
stops training for up to 18 s.

**Many chips.** Start one process per chip:

```bash
eval $(python -m torch.tpu.distributed | sed 's/^/export /')
torchrun --nproc_per_node=4 examples/dlrm.py
```

After `torch.distributed.init_process_group("tpu_dist")`, a table spreads over all chips and every chip can use every id.
Each chip passes its own part of the batch. Average the gradients of the dense layers yourself, as the example does.

**Checkpoints** go to a folder or a bucket. An unfinished one is never picked up.

```python
done = tpurec.save("gs://bucket/run/1000", model, optimizer, step=1000)  # returns once the TPU is free
done.result()                                                             # waits for the files
step = tpurec.load(tpurec.latest("gs://bucket/run"), model, optimizer)["step"]
```

## Speed

[`examples/criteo.py`](examples/criteo.py) trains a DLRM on the Criteo Kaggle logs: 45.8M ads with 26 ids each, 67M rows of
16 numbers, 16,384 ads per chip and step, data loading included.

| chips | table | samples/s | ms/step | test AUC |
|---|---|---|---|---|
| 1 | SGD | 2.52M | 6.5 | 0.8049 |
| 1 | Adam | 2.14M | 7.7 | 0.8070 |
| 4 | SGD | 6.75M | 9.7 | 0.7993 |
| 4 | Adam | 5.92M | 11.1 | 0.8047 |

The AUC is the mean of 3 seeds after one pass, tested on the last day. Four chips take four times the batch, which learns
less in one pass. At the same total batch they reach the AUC of one chip (0.8052 and 0.8071).

`id % rows` on one chip and SGD trains at 3.6M samples/s, and reaches the same AUC while the table has room to spare.

A 10.2 GB table saves to a bucket in 14.4 s, stopping training for 4.5 s, and loads in 11.3 s.

## How it works

| Step | What it does |
|---|---|
| `find` | Hashes each id to two buckets of 16 slots, compares the stored ids, and gives new ids a slot |
| `lookup` | Reads the vectors and sums them per sample |
| `update` | Sums the gradients of equal ids and updates each row, during `backward()` |

Stored ids, last-used times and vectors all live in the TPU's memory (HBM). Each of the 32 SparseCore tiles writes only the
ids of its own part of the table, so inserts need no atomics. The dense layers run on the TensorCore as usual.

With many chips, each different id of a batch goes once to the chip that owns it, picked by hash. That chip finds it and
sends the vector back. Gradients take the same way.

Read the code in this order: [`embedding.py`](tpurec/embedding.py) is the PyTorch module, [`kernels.py`](tpurec/kernels.py)
has the SparseCore kernels, written in JAX Pallas, and [`sharding.py`](tpurec/sharding.py) spreads a table over chips.

The idea follows Meta's [MPZCH](https://arxiv.org/abs/2602.17050).

## Limits

- TPU v6e only.
- Ids below 2^56, and at most 128 features per table: the other bits hold the number of the feature.
- A new id reads as zero for one step if both its buckets are full of ids used in that same step.
- The number of chips is a power of two, and a checkpoint loads on as many chips as saved it.

## Test

```bash
pytest --ignore tests/test_table.py                         # no TPU needed
pytest                                                      # on a TPU
torchrun --nproc_per_node=4 -m pytest tests/test_table.py   # on 4 chips
```
