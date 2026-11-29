from pathlib import Path

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx_lm.models.qwen3 import ModelArgs, Qwen3Model
from mlx_lm.utils import load_model
from transformers import AutoTokenizer

from embedding_batches import Encoder, make_encoder


def load_mlx_encoder(model_id: str) -> Encoder:
    """Load the official Harrier checkpoint on the Apple GPU."""
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(256 * 1024 * 1024)
    path = Path(snapshot_download(model_id, allow_patterns=["*.json", "*.txt", "model*.safetensors"]))
    # The checkpoint contains the Qwen3 backbone's unprefixed weights, not an LM head.
    model, _ = load_model(path, get_model_classes=lambda config: (Qwen3Model, ModelArgs))
    tokenizer = AutoTokenizer.from_pretrained(path, padding_side="right")

    def run_batch(rows: list[list[int]]) -> list[list[float]]:
        inputs = tokenizer.pad({"input_ids": rows}, padding=True, return_tensors="np", return_attention_mask=False)
        # Fused causal attention needs no dense mask. A token cannot see its right padding.
        hidden = model(mx.array(inputs["input_ids"]))
        last = mx.array([len(tokens) - 1 for tokens in rows])
        pooled = hidden[mx.arange(len(rows)), last].astype(mx.float32)
        vectors = pooled / mx.linalg.norm(pooled, axis=-1, keepdims=True)
        return vectors.tolist()

    return make_encoder(tokenizer, run_batch)
