"""Train a DLRM on the Criteo Kaggle click logs: 45.8M ads over 7 days; the last day is the test set.
train.txt: from the Kaggle Display Advertising Challenge.

    python examples/criteo.py train.txt --checkpoints gs://bucket/criteo     # run again to resume
    torchrun --nproc_per_node=4 examples/criteo.py train.txt                 # on 4 chips, see dlrm.py
"""
import argparse
import fcntl
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.distributed as dist
import torch_tpu  # noqa: F401  registers the "tpu" device
from dlrm import DENSE, DLRM, average_grads, start
from torch import nn

import tpurec


class ModuloEmbeddingBag(tpurec.HashEmbeddingBag):
    """The usual way, for comparison: row = hash(id) % rows, so different ids can share a row."""

    def _encode(self, ids):
        mixed = (ids ^ (ids >> 32)) * 0x9E3779B97F4A7C1
        return torch.where(ids < 0, -1, (mixed ^ (mixed >> 29)) % len(self.last_used)).int()

    def _find(self, slots):
        return slots


def prepare(path):
    """Text -> arrays beside it: clicks, dense (log scale) and the raw 32-bit ids + 1 (0: missing)."""
    names = [f"{path}.{x}.npy" for x in ("clicks", "dense", "ids")]
    if not all(map(os.path.exists, names)):
        import polars as pl
        t = pl.read_csv(path, separator="\t", has_header=False, infer_schema=False)
        c = t.columns
        dense = t.select(pl.col(c[1:DENSE + 1]).cast(pl.Float32).fill_null(0).clip(0).log1p())
        ids = t.select(pl.col(c[DENSE + 1:]).str.to_integer(base=16, dtype=pl.Int64).fill_null(-1) + 1).cast(pl.UInt32)
        for name, x in zip(names, (t[c[0]].cast(pl.Float32), dense, ids)):
            np.save(name, x.to_numpy())
    return [np.load(name, mmap_mode="r") for name in names]


def batches(data, first, stop, size, table, device):
    """This chip's part of rows first..stop in time order, read ahead by threads.

    Only the caller's thread uses the TPU: TorchTPU can merge ops of different threads into a new program, and compile it.
    """
    def read(i):
        clicks, dense, ids = (torch.from_numpy(np.array(x[i:i + size])) for x in data)
        return dense, table.pack(list((ids.long() - 1).unsqueeze(2).unbind(1))), clicks

    def send(batch):
        dense, ids, clicks = batch.result()
        return dense.to(device, non_blocking=True), ids, clicks.to(device, non_blocking=True)

    chip, chips = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    with ThreadPoolExecutor(4) as pool:
        ahead = deque()
        for i in range(first, stop - chips * size + 1, chips * size):
            ahead.append(pool.submit(read, i + chip * size))
            if len(ahead) == 8:
                yield send(ahead.popleft())
        yield from map(send, ahead)


def auc(scores, clicks):
    _, place, count = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(count) - (count - 1) / 2)[place]
    pos = clicks.sum()
    return (ranks[clicks > 0].sum() - pos * (pos + 1) / 2) / (pos * (len(clicks) - pos))


def gather(x, chips):
    """x of all chips, on the host."""
    if chips > 1:
        dist.all_gather(parts := [torch.empty_like(x) for _ in range(chips)], x)
        x = torch.cat(parts)
    return x.cpu()


@torch.no_grad()
def evaluate(model, data, first, stop, size, device, chips):
    model.eval()
    out = [(model(dense, ids), clicks) for dense, ids, clicks in batches(data, first, stop, size, model.table, device)]
    model.train()
    scores, clicks = (gather(torch.cat(x), chips) for x in zip(*out))
    return auc(scores.numpy(), clicks.numpy()), nn.functional.binary_cross_entropy_with_logits(scores, clicks).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path", help="train.txt")
    p.add_argument("--checkpoints", help="folder or gs://bucket/folder to save to and resume from")
    p.add_argument("--save-every", type=int, default=1000, help="steps")
    p.add_argument("--slots", type=int, default=1 << 26)
    p.add_argument("--dim", type=int, default=16)
    p.add_argument("--batch", type=int, default=16384, help="per chip")
    p.add_argument("--adam", action="store_true", help="train the table with Adam instead of SGD")
    p.add_argument("--lr", type=float, help="of the table; default 0.001 for Adam, 0.003 per sample for SGD")
    p.add_argument("--part", type=float, default=1.0, help="train on this share of the 6 days, the latest")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--modulo", action="store_true", help="the usual id %% rows instead of hash embeddings")
    a = p.parse_args()

    a.lr = a.lr or (0.001 if a.adam else 0.003)

    chip, chips, device = start()
    if a.modulo and chips > 1:
        p.error("--modulo runs on one chip")
    with open(f"{a.path}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # one process prepares, the others wait
        data = prepare(a.path)
    end = len(data[0]) * 6 // 7
    begin = int(end * (1 - a.part))
    torch.manual_seed(a.seed)
    kind = ModuloEmbeddingBag if a.modulo else tpurec.HashEmbeddingBag
    how = dict(lr=a.lr, optimizer="adam") if a.adam else dict(lr=a.lr * a.batch)
    model = DLRM(kind(a.slots, a.dim, device=device, **how), device)
    adam, step = torch.optim.Adam(model.parameters(), lr=1e-3), 0
    if a.checkpoints and (last := tpurec.latest(a.checkpoints)):
        step = tpurec.load(last, model, adam)["step"]
        if chip == 0:
            print(f"resumed at step {step}", flush=True)

    first, t, saved = step, time.perf_counter(), None
    for dense, ids, clicks in batches(data, begin + step * chips * a.batch, end, a.batch, model.table, device):
        loss = nn.functional.binary_cross_entropy_with_logits(model(dense, ids), clicks)
        adam.zero_grad()
        loss.backward()
        average_grads(model, chips)
        adam.step()
        step += 1
        if step == first + 20:  # the first steps compile
            loss.item()
            t = time.perf_counter()
        if step % 100 == 0:
            value = loss.item()  # waits for the TPU: batches it hasn't reached yet take up its memory
            if step % 500 == 0 and chip == 0:
                print(f"step {step}: loss {value:.4f}", flush=True)
        if a.checkpoints and step % a.save_every == 0:
            saved = saved and saved.result()  # one save at a time
            saved = tpurec.save(f"{a.checkpoints}/{step}", model, adam, step=step)
    loss.item()
    speed = (step - first - 20) * chips * a.batch / (time.perf_counter() - t)
    saved = saved and saved.result()
    score, logloss = evaluate(model, data, end, len(data[0]), a.batch, device, chips)
    used = int(gather((model.table.last_used >= 0).sum()[None], chips).sum())
    if chip == 0:
        print(f"{kind.__name__}, {chips} chips, {a.slots:,} rows, {'Adam' if a.adam else 'SGD'}, lr {a.lr}, seed {a.seed}: "
              f"test AUC {score:.5f}, logloss {logloss:.5f}, {speed:,.0f} samples/s, {used:,} rows used", flush=True)


if __name__ == "__main__":
    main()
