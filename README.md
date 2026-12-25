# tpurec

Collision-free hash embeddings for PyTorch, running on TPU SparseCores.

Use raw 64-bit ids directly: no vocabulary, no `id % table_size`. Each id gets its own row, found by
comparing the whole id. When the table is full, the least recently used ids make room.

```python
from tpurec import HashEmbeddingBag

table = HashEmbeddingBag(slots=1 << 26, dim=16, lr=0.05, device="tpu")
user, items = table([user_ids, item_ids])   # int64 tensors [batch, ids per sample] -> [batch, 16] each
loss(user, items).backward()                # also updates the table
```

The table trains with SGD, or with Adam: `HashEmbeddingBag(..., lr=1e-3, optimizer="adam")`. It matches
`torch.optim.SparseAdam`: only the ids of the batch change. Adam's two averages sit beside each vector, so a row takes
three times the memory, and an id that is dropped takes them along.

Loader threads can prepare ids ahead of time with `table.pack([user_ids, item_ids])`; pass the result to `table`.
Use the TPU from one thread only: TorchTPU can merge ops of different threads into new programs, and compiling one
stops training for up to 18 s.

## Install

```bash
pip install -e . --extra-index-url https://download.pytorch.org/whl/cpu
```

Needs a TPU v6e and [TorchTPU](https://github.com/google-pytorch/torch_tpu).

## Train a DLRM

```bash
python examples/dlrm.py
```

On 4 chips, one process each:

```bash
eval $(python -m torch.tpu.distributed | sed 's/^/export /')
torchrun --nproc_per_node=4 examples/dlrm.py
```

After `torch.distributed.init_process_group("tpu_dist")` the slots of a table are spread over all chips, and every chip
can use every id. Each chip passes its own part of the batch. Average the dense gradients yourself, as the example does.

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

One pass over the 6 training days, 67M rows, dim 16, input included. Learning rates were picked on the 6th day, not on the
test day:

| chips | ads per step | table | learning rate | test AUC | samples/s |
|---|---|---|---|---|---|
| 1 | 16,384 | SGD | 0.002 | 0.8049 (3 seeds) | 2.52M |
| 1 | 16,384 | Adam | 0.003 | **0.8070** (3 seeds) | 2.14M |
| 4 | 16,384 | SGD | 0.002 | 0.8052 | 4.02M |
| 4 | 16,384 | Adam | 0.003 | 0.8071 | 4.08M |
| 4 | 65,536 | SGD | 0.001 | 0.7993 (3 seeds) | 6.75M |
| 4 | 65,536 | Adam | 0.008 | 0.8047 (3 seeds) | 5.92M |

SGD breaks down when its learning rate is too high, and at 65,536 ads per step two of the three rates tried broke down.

Against `id % rows`, one chip, SGD with learning rate 0.003. The data has 29.6M different ids:

| rows | seed | tpurec AUC | `id % rows` AUC |
|---|---|---|---|
| 67M | 0 | 0.80469 | 0.80481 |
| 67M | 1 | 0.80505 | 0.80403 |
| 67M | 2 | 0.80485 | 0.80489 |
| 1M | 0 | 0.80219 | 0.80394 |

With room for every id the two tie. With far too few rows, sharing a row beats dropping the least recently used id.

`id % rows` trains at 3.6M samples/s (4.6 ms/step), tpurec at 2.5M (6.6 ms/step).

A 10.2 GB table (134M rows) saves to a bucket in 14.4 s, with the TPU stalled for 4.5 s, and loads in 11.3 s.

## How it works

| Step | Runs on | What it does |
|---|---|---|
| `find` | SparseCores | Hashes each id to two buckets of 16 slots, compares keys, inserts new ids |
| `lookup` | SparseCores | Reads the rows and sums them per sample |
| `update` | SparseCores | Adds the gradients of equal ids together and updates each row, with SGD or Adam |

With several chips, [`sharding.py`](tpurec/sharding.py) sends each different id once to the chip that owns it, picked by
hash. That chip runs `find` and `lookup` and sends the vectors back. Gradients take the same way to `update`.

Keys, last-used times and vectors all live in HBM. Each of the chip's 32 SparseCore tiles writes only
its own part of the table, so inserts need no atomics. The kernels are in
[`kernels.py`](tpurec/kernels.py), written in JAX Pallas and registered as PyTorch ops.
The idea follows Meta's [MPZCH](https://arxiv.org/abs/2602.17050).

## Limits

TPU v6e, SGD or Adam for the table, ids below 2^56. The number of chips is a power of two, and a checkpoint loads on as many
chips as saved it.

## Test

```bash
pytest tests/test_compile.py tests/test_checkpoint.py   # no TPU needed
pytest                                                  # on a TPU
torchrun --nproc_per_node=4 -m pytest tests/test_table.py   # on 4 chips
```
