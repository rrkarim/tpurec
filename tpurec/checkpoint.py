"""Fast checkpoints: every table as raw 64 MB chunks, many at once, to a folder or a gs:// bucket."""
import io
import os
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor

import tensorstore as ts
import torch
import torch.distributed as dist
from torch.utils._pytree import tree_map

from .embedding import HashEmbeddingBag, chips

CHUNK = 1 << 24  # numbers per chunk
PIECE = 1 << 28  # numbers per copy off the TPU: 1 GB
CONTEXT = ts.Context({"file_io_concurrency": {"limit": 64}, "gcs_request_concurrency": {"limit": 64}})
POOL = ThreadPoolExecutor()


def _url(path):
    return (path if "://" in str(path) else "file://" + os.path.abspath(path)).rstrip("/") + "/"


def _store(path, name, **new):
    return ts.open({"driver": "zarr3", "kvstore": f"{_url(path)}{name}/"}, context=CONTEXT, **new).result()


def _files(path):
    return ts.KvStore.open(_url(path), context=CONTEXT).result()


def _mine(path):
    """This chip's part of a checkpoint. Load it on as many chips as saved it."""
    return f"{path}/{dist.get_rank()}-of-{chips()}" if chips() > 1 else path


def _tables(model):
    return {name or "table": m for name, m in model.named_modules() if isinstance(m, HashEmbeddingBag)}


def save(path, model, optimizer=None, **extra) -> Future:
    """Saves the model, its tables and the optimizer. Returns once the TPU is free; .result() waits for the files."""
    path, writes, steps = _mine(path), [], {}
    for name, table in _tables(model).items():
        steps[name] = table.step
        for part in ("keys", "seen", "vecs"):
            x = getattr(table, part)
            store = _store(path, f"{name}.{part}", create=True, delete_existing=True, dtype=str(x.dtype)[6:], shape=x.shape,
                           chunk_layout=ts.ChunkLayout(chunk_shape=[min(CHUNK, len(x))]))
            for i, piece in enumerate(x.split(PIECE)):
                at = i * PIECE
                writes.append(store[at:at + len(piece)].write(piece.cpu().numpy(), can_reference_source_data_indefinitely=True))
    state = dict(model=model.state_dict(), optimizer=optimizer and optimizer.state_dict(), steps=steps, extra=extra)
    torch.save(tree_map(lambda x: x.cpu() if isinstance(x, torch.Tensor) else x, state), small := io.BytesIO())

    def finish():
        for w in writes:
            w.result()
        _files(path).write("state.pt", small.getvalue()).result()  # last: a checkpoint without it is unfinished
    return POOL.submit(finish)


def load(path, model, optimizer=None) -> dict:
    """Restores what save() wrote, into a model of the same shape. Returns the extra values given to save()."""
    path = _mine(path)
    state = torch.load(io.BytesIO(_files(path).read("state.pt").result().value), weights_only=True)
    for name, table in _tables(model).items():
        table.step, dev = state["steps"][name], table.keys.device
        reads = {part: _store(path, f"{name}.{part}") for part in ("keys", "seen", "vecs")}
        for part, store in reads.items():
            if store.shape != tuple(getattr(table, part).shape):
                raise ValueError(f"{name}.{part}: the checkpoint has {store.shape}, the model {tuple(getattr(table, part).shape)}")
        reads = {part: store.read() for part, store in reads.items()}
        for part, x in reads.items():
            setattr(table, part, None)  # frees the TPU memory first
            setattr(table, part, torch.from_numpy(x.result()).to(dev))
    model.load_state_dict(state["model"])
    if optimizer:
        optimizer.load_state_dict(state["optimizer"])
    return state["extra"]


def latest(folder) -> str | None:
    """The newest finished checkpoint among folder/<step>, or None."""
    parts = Counter(int(k.split(b"/")[0]) for k in _files(folder).list().result() if k.endswith(b"/state.pt"))
    steps = [step for step, n in parts.items() if n >= chips()]
    return f"{str(folder).rstrip('/')}/{max(steps)}" if steps else None
