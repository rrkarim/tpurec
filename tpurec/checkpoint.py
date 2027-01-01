"""Fast checkpoints: every table as raw 64 MB chunks, many at once, to a folder or a gs:// bucket."""
import io
import os
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor

import tensorstore as ts
import torch
import torch.distributed as dist
from torch.utils._pytree import tree_map

from .embedding import HashEmbeddingBag, chip_count

PARTS = "keys", "last_used", "rows"  # the arrays of a table
CHUNK = 1 << 24  # numbers per chunk in the store: 64 MB
PIECE = 1 << 28  # numbers per copy off the TPU: 1 GB
CONTEXT = ts.Context({"file_io_concurrency": {"limit": 64}, "gcs_request_concurrency": {"limit": 64}})
BACKGROUND = ThreadPoolExecutor()


def save(path, model, optimizer=None, **extra) -> Future:
    """Saves the model, its tables and the optimizer. Returns once the TPU is free; .result() waits for the files."""
    path = _own_part(path)
    tables = _tables(model)
    writes = [write for name, table in tables.items() for part in PARTS
              for write in _write(path, f"{name}.{part}", getattr(table, part))]

    state = dict(model=model.state_dict(), optimizer=optimizer and optimizer.state_dict(),
                 steps={name: table.step for name, table in tables.items()}, extra=extra)
    state = tree_map(lambda x: x.cpu() if isinstance(x, torch.Tensor) else x, state)
    torch.save(state, state_file := io.BytesIO())

    def finish():
        for write in writes:
            write.result()
        _folder(path).write("state.pt", state_file.getvalue()).result()  # last: without it, a checkpoint is unfinished
    return BACKGROUND.submit(finish)


def load(path, model, optimizer=None) -> dict:
    """Restores what save() wrote, into a model of the same shape. Returns the extra values given to save()."""
    path = _own_part(path)
    state = torch.load(io.BytesIO(_folder(path).read("state.pt").result().value), weights_only=True)
    for name, table in _tables(model).items():
        stores = {part: _array(path, f"{name}.{part}") for part in PARTS}
        for part, store in stores.items():
            if store.shape != (shape := tuple(getattr(table, part).shape)):
                raise ValueError(f"{name}.{part}: the checkpoint has {store.shape}, the model {shape}")
        device = table.keys.device
        reads = {part: store.read() for part, store in stores.items()}
        for part, read in reads.items():
            setattr(table, part, None)  # frees the TPU memory first
            setattr(table, part, torch.from_numpy(read.result()).to(device))
        table.step = state["steps"][name]
    model.load_state_dict(state["model"])
    if optimizer:
        optimizer.load_state_dict(state["optimizer"])
    return state["extra"]


def latest(folder) -> str | None:
    """The newest finished checkpoint among folder/<step>, or None."""
    files = _folder(folder).list().result()
    finished = Counter(int(name.split(b"/")[0]) for name in files if name.endswith(b"/state.pt"))  # one file per chip
    steps = [step for step, count in finished.items() if count >= chip_count()]
    return f"{str(folder).rstrip('/')}/{max(steps)}" if steps else None


def _tables(model):
    return {name or "table": module for name, module in model.named_modules() if isinstance(module, HashEmbeddingBag)}


def _own_part(path):
    """Where this chip keeps its part of a checkpoint."""
    return path if chip_count() == 1 else f"{path}/{dist.get_rank()}-of-{chip_count()}"


def _write(path, name, x):
    """Copies x off the TPU piece by piece and starts to write each. Returns the unfinished writes."""
    layout = ts.ChunkLayout(chunk_shape=[min(CHUNK, len(x))])
    store = _array(path, name, create=True, delete_existing=True, dtype=str(x.dtype).removeprefix("torch."), shape=x.shape,
                   chunk_layout=layout)
    writes = []
    for i, piece in enumerate(x.split(PIECE)):
        place = store[i * PIECE:i * PIECE + len(piece)]
        writes.append(place.write(piece.cpu().numpy(), can_reference_source_data_indefinitely=True))
    return writes


def _url(path):
    return (path if "://" in str(path) else "file://" + os.path.abspath(path)).rstrip("/") + "/"


def _folder(path):
    return ts.KvStore.open(_url(path), context=CONTEXT).result()


def _array(path, name, **new):
    return ts.open({"driver": "zarr3", "kvstore": f"{_url(path)}{name}/"}, context=CONTEXT, **new).result()
