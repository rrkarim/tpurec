"""Train a small DLRM on random click data with hashed embeddings on SparseCore.

    python examples/dlrm.py                             # on a TPU v6e
    torchrun --nproc_per_node=4 examples/dlrm.py        # on 4 chips, after: eval $(python -m torch.tpu.distributed | sed 's/^/export /')
"""
import argparse
import os
import time

import torch
import torch.distributed as dist
import torch_tpu  # noqa: F401  registers the "tpu" device
from torch import nn

from tpurec import HashEmbeddingBag

DENSE, SPARSE = 13, 26  # as in the Criteo click logs


def mlp(*sizes):
    layers = [layer for a, b in zip(sizes, sizes[1:]) for layer in (nn.Linear(a, b), nn.ReLU())]
    return nn.Sequential(*layers[:-1])


class DLRM(nn.Module):
    def __init__(self, table, device):
        super().__init__()
        self.table = table
        self.bottom = mlp(DENSE, 512, 256, 64, table.dim).to(device)
        self.top = mlp(table.dim + (SPARSE + 1) ** 2, 512, 256, 1).to(device)
        self.compiled = torch.compile(self.mix, backend="tpu")  # one TPU program instead of many small ones

    def forward(self, dense, ids):
        return self.compiled(dense, self.table(ids))

    def mix(self, dense, vecs):
        d = self.bottom(dense)
        x = torch.cat([d[None], vecs]).transpose(0, 1)         # [batch, 1 + SPARSE, dim]
        pairs = torch.bmm(x, x.transpose(1, 2)).flatten(1)     # every pair's dot product
        return self.top(torch.cat([d, pairs], 1)).squeeze(1)


def start():
    """-> this chip's number, how many there are, its device."""
    if "RANK" in os.environ:  # set by torchrun
        dist.init_process_group(backend="tpu_dist")
        return dist.get_rank(), dist.get_world_size(), torch.device("tpu")
    return 0, 1, torch.accelerator.current_accelerator()


def average_grads(model, chips):
    """Makes the dense gradients the same on all chips. The table does its own."""
    if chips > 1:
        params = list(model.parameters())
        grads = torch.cat([p.grad.flatten() for p in params])
        dist.all_reduce(grads)
        for p, g in zip(params, (grads / chips).split([p.numel() for p in params])):
            p.grad = g.view_as(p)


def batches(batch, ids_per_feature):
    """Random ids, a few of them very popular; clicks depend on a hidden value of each id."""
    while True:
        ids = (torch.rand(batch, SPARSE, dtype=torch.float64) * torch.log(torch.tensor(ids_per_feature))).exp().long()
        ids = ids * 0x9E3779B97F4A7C1 % (1 << 56)              # raw ids are large, as in real logs
        dense = torch.randn(batch, DENSE)
        score = dense[:, 0] + (ids[:, :8] % 1000 / 500 - 1).sum(1)
        yield dense, list(ids[:, :, None].unbind(1)), torch.bernoulli(torch.sigmoid(score))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--slots", type=int, default=1 << 24)
    p.add_argument("--dim", type=int, default=16)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--ids", type=float, default=1e5, help="distinct ids per feature")
    p.add_argument("--adam", action="store_true", help="train the table with Adam instead of SGD")
    a = p.parse_args()

    chip, chips, device = start()
    torch.manual_seed(0)  # the same model on every chip
    how = dict(lr=1e-2, optimizer="adam") if a.adam else dict(lr=0.05 * a.batch)
    model = DLRM(HashEmbeddingBag(a.slots, a.dim, device=device, **how), device)
    adam = torch.optim.Adam(model.parameters(), lr=1e-3)       # the dense layers; the table updates itself
    torch.manual_seed(chip)  # different data
    t = time.perf_counter()
    for step, (dense, ids, clicks) in zip(range(1, a.steps + 1), batches(a.batch, a.ids)):
        loss = nn.functional.binary_cross_entropy_with_logits(model(dense.to(device, non_blocking=True), ids),
                                                                    clicks.to(device, non_blocking=True))
        adam.zero_grad()
        loss.backward()
        average_grads(model, chips)
        adam.step()
        if step % 50 == 0 and chip == 0:
            print(f"step {step}: loss {loss.item():.4f}, {1e3 * (time.perf_counter() - t) / 50:.1f} ms/step", flush=True)
            t = time.perf_counter()


if __name__ == "__main__":
    main()
