import os

os.environ.setdefault("TPU_PREMAPPED_BUFFER_SIZE", str(4 << 30))  # copies to the TPU go 7x faster; read when the TPU starts

from .checkpoint import latest, load, save  # noqa: E402
from .embedding import HashEmbeddingBag  # noqa: E402

__all__ = ["HashEmbeddingBag", "latest", "load", "save"]
