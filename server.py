import sys
from collections.abc import Callable
from typing import Annotated, Final, Literal, assert_never

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

MODEL: Final = "microsoft/harrier-oss-v1-0.6b"
MAX_TOKENS: Final = 512
Text = Annotated[str, Field(strict=True, min_length=1, max_length=32768)]
Encoder = Callable[[list[str], int], tuple[list[list[float]], int]]


class UnsupportedPlatformError(RuntimeError):
    """No accelerated Harrier backend is available for this operating system."""


class EmbeddingRequest(BaseModel):
    model_config = ConfigDict(frozen=True)
    model: Literal["microsoft/harrier-oss-v1-0.6b"] = MODEL
    input: Text | Annotated[list[Text], Field(min_length=1, max_length=64)]
    encoding_format: Literal["float"] = "float"


def load_encoder() -> Encoder:
    if sys.platform == "darwin":
        from mlx_backend import load_mlx_encoder

        return load_mlx_encoder(MODEL)
    if sys.platform == "linux":
        from cuda_backend import load_cuda_encoder

        return load_cuda_encoder(MODEL)
    raise UnsupportedPlatformError(f"Unsupported platform for GPU embeddings: {sys.platform}")


encode = load_encoder()
app = FastAPI()


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "local"}]}


@app.post("/v1/embeddings")
async def embeddings(request: EmbeddingRequest) -> JSONResponse:
    match request.input:
        case str() as text:
            texts = [text]
        case list() as batch:
            texts = batch
        case unreachable:
            assert_never(unreachable)
    # Run one GPU batch at a time in this server process.
    vectors, tokens = encode(texts, MAX_TOKENS)
    return JSONResponse({
        "object": "list",
        "model": MODEL,
        "data": [
            {"object": "embedding", "index": index, "embedding": vector}
            for index, vector in enumerate(vectors)
        ],
        "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
    })
