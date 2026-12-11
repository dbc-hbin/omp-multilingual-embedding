import sys

from embedding_api import MODEL, create_app
from embedding_batches import Encoder


class UnsupportedPlatformError(RuntimeError):
    """No accelerated Harrier backend is available for this operating system."""


def load_encoder() -> Encoder:
    if sys.platform == "darwin":
        from mlx_backend import load_mlx_encoder

        return load_mlx_encoder(MODEL)
    if sys.platform == "linux":
        from torch_backend import load_torch_encoder

        return load_torch_encoder(MODEL)
    raise UnsupportedPlatformError(f"Unsupported platform for GPU embeddings: {sys.platform}")


app = create_app(load_encoder())
