"""Collision-free hash embeddings for PyTorch, running on TPU SparseCores."""
import os

# Copies to the TPU go 7 times faster through premapped memory. Read once, when the TPU starts.
os.environ.setdefault("TPU_PREMAPPED_BUFFER_SIZE", str(4 << 30))

from .checkpoint import latest, load, save  # noqa: E402
from .embedding import HashEmbeddingBag  # noqa: E402

__all__ = ["HashEmbeddingBag", "latest", "load", "save"]
