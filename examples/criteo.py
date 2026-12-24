"""Train a DLRM on the Criteo Kaggle click logs: 45.8M ads over 7 days; the last day is the test set.
train.txt: from the Kaggle Display Advertising Challenge.

    python examples/criteo.py train.txt --checkpoints gs://bucket/criteo     # run again to resume
"""
import argparse
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch_tpu  # noqa: F401  registers the "tpu" device
from dlrm import DENSE, DLRM
from torch import nn

import tpurec


class ModuloEmbeddingBag(tpurec.HashEmbeddingBag):
    """The usual way, for comparison: row = hash(id) % rows, so different ids can share a row."""

    def encode(self, ids):
        mixed = (ids ^ (ids >> 32)) * 0x9E3779B97F4A7C1
        return torch.where(ids < 0, -1, (mixed ^ (mixed >> 29)) % len(self.seen)).int()

    def slots(self, rows):
        return rows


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


def batches(data, start, stop, size, table, device):
    """Batches of rows start..stop in time order, read ahead by threads.

    Only the caller's thread uses the TPU: TorchTPU can merge ops of different threads into a new program, and compile it.
    """
    def read(i):
        clicks, dense, ids = (torch.from_numpy(np.array(x[i:i + size])) for x in data)
        return dense, table.pack(list((ids.long() - 1).unsqueeze(2).unbind(1))), clicks

    def send(batch):
        dense, ids, clicks = batch.result()
        return dense.to(device, non_blocking=True), ids, clicks.to(device, non_blocking=True)

    with ThreadPoolExecutor(4) as pool:
        ahead = deque()
        for i in range(start, stop - size + 1, size):
            ahead.append(pool.submit(read, i))
            if len(ahead) == 8:
                yield send(ahead.popleft())
        yield from map(send, ahead)


def auc(scores, clicks):
    _, place, count = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(count) - (count - 1) / 2)[place]
    pos = clicks.sum()
    return (ranks[clicks > 0].sum() - pos * (pos + 1) / 2) / (pos * (len(clicks) - pos))


@torch.no_grad()
def evaluate(model, data, start, stop, size, device):
    model.eval()
    out = [(model(dense, ids), clicks) for dense, ids, clicks in batches(data, start, stop, size, model.table, device)]
    model.train()
    scores, clicks = torch.cat([s.cpu() for s, _ in out]), torch.cat([c.cpu() for _, c in out])
    return auc(scores.numpy(), clicks.numpy()), nn.functional.binary_cross_entropy_with_logits(scores, clicks).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path", help="train.txt")
    p.add_argument("--checkpoints", help="folder or gs://bucket/folder to save to and resume from")
    p.add_argument("--save-every", type=int, default=1000, help="steps")
    p.add_argument("--slots", type=int, default=1 << 26)
    p.add_argument("--dim", type=int, default=16)
    p.add_argument("--batch", type=int, default=16384)
    p.add_argument("--lr", type=float, default=0.003, help="of the table, per sample")
    p.add_argument("--part", type=float, default=1.0, help="train on this share of the 6 days, the latest")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--modulo", action="store_true", help="the usual id %% rows instead of hash embeddings")
    a = p.parse_args()

    data = prepare(a.path)
    end = len(data[0]) * 6 // 7
    start = int(end * (1 - a.part))
    torch.manual_seed(a.seed)
    device = torch.accelerator.current_accelerator()
    kind = ModuloEmbeddingBag if a.modulo else tpurec.HashEmbeddingBag
    model = DLRM(kind(a.slots, a.dim, a.lr * a.batch, device), device)
    adam, step = torch.optim.Adam(model.parameters(), lr=1e-3), 0
    if a.checkpoints and (last := tpurec.latest(a.checkpoints)):
        step = tpurec.load(last, model, adam)["step"]
        print(f"resumed at step {step}", flush=True)

    first, t, saved = step, time.perf_counter(), None
    for dense, ids, clicks in batches(data, start + step * a.batch, end, a.batch, model.table, device):
        loss = nn.functional.binary_cross_entropy_with_logits(model(dense, ids), clicks)
        adam.zero_grad()
        loss.backward()
        adam.step()
        step += 1
        if step == first + 20:  # the first steps compile
            loss.item()
            t = time.perf_counter()
        if step % 100 == 0:
            value = loss.item()  # waits for the TPU: batches it hasn't reached yet take up its memory
            if step % 500 == 0:
                print(f"step {step}: loss {value:.4f}", flush=True)
        if a.checkpoints and step % a.save_every == 0:
            saved = saved and saved.result()  # one save at a time
            saved = tpurec.save(f"{a.checkpoints}/{step}", model, adam, step=step)
    loss.item()
    speed = (step - first - 20) * a.batch / (time.perf_counter() - t)
    saved = saved and saved.result()
    score, logloss = evaluate(model, data, end, len(data[0]), a.batch, device)
    print(f"{kind.__name__}, {a.slots:,} rows, lr {a.lr}, seed {a.seed}: "
          f"test AUC {score:.5f}, logloss {logloss:.5f}, {speed:,.0f} samples/s, "
          f"{int((model.table.seen >= 0).sum()):,} rows used", flush=True)


if __name__ == "__main__":
    main()
