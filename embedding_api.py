from typing import Annotated, Final, Literal

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from embedding_batches import Encoder

MODEL: Final = "microsoft/harrier-oss-v1-0.6b"
Text = Annotated[str, Field(strict=True, min_length=1)]


class EmbeddingRequest(BaseModel):
    model_config = ConfigDict(frozen=True)
    model: Literal["microsoft/harrier-oss-v1-0.6b"] = MODEL
    input: Text | Annotated[list[Text], Field(min_length=1, max_length=64)]
    encoding_format: Literal["float"] = "float"


def create_app(encode: Encoder) -> FastAPI:
    app = FastAPI()

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "local"}]}

    @app.post("/v1/embeddings")
    async def embeddings(request: EmbeddingRequest) -> JSONResponse:
        texts = [request.input] if isinstance(request.input, str) else request.input
        # Run GPU batches serially in this server process.
        vectors, tokens = encode(texts)
        return JSONResponse({
            "object": "list",
            "model": MODEL,
            "data": [
                {"object": "embedding", "index": index, "embedding": vector}
                for index, vector in enumerate(vectors)
            ],
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        })

    return app
