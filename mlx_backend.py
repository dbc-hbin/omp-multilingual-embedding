from collections.abc import Callable

import mlx.core as mx
from mlx_embeddings import load


def load_mlx_encoder(model_id: str) -> Callable[[list[str], int], tuple[list[list[float]], int]]:
    """Load the official Harrier checkpoint on the Apple GPU."""
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(256 * 1024 * 1024)
    model, wrapper = load(model_id, tokenizer_config={"padding_side": "right"})
    tokenizer = getattr(wrapper, "_tokenizer", wrapper)

    def encode(texts: list[str], max_tokens: int) -> tuple[list[list[float]], int]:
        inputs = tokenizer(texts, return_tensors="np", padding=True, truncation=True, max_length=max_tokens)
        mask = inputs["attention_mask"]
        output = model(mx.array(inputs["input_ids"]), attention_mask=mx.array(mask)).text_embeds
        # Re-normalize the BF16 pooled vectors in FP32 before returning them.
        pooled = output.astype(mx.float32)
        vectors = pooled / mx.linalg.norm(pooled, axis=-1, keepdims=True)
        return vectors.tolist(), int(mask.sum())

    return encode
