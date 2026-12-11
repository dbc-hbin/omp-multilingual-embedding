"""Prepare or serve an 8-bit Harrier checkpoint with a file-backed token table."""

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.qwen3 import ModelArgs, Qwen3Model
from tokenizers import Tokenizer

from embedding_batches import MAX_TOKENS, Encoder, encode_rows
from mlx_quantized import REVISION, make_pooled_batch, prepare_checkpoint, run_cli

QUANT = {"group_size": 128, "bits": 8, "mode": "affine"}
LAYOUT = "harrier-q8-mapped-v1"
PARTS = ("weight", "scales", "biases")


def _arrange_weights(output, config, weights):
    config["harrier_layout"] = LAYOUT
    for part in PARTS:
        name = f"embed_tokens.{part}"
        np.save(output / f"{name}.npy", np.asarray(weights.pop(name)), allow_pickle=False)
    # Concatenate already-quantized rows, without dequantizing or requantizing.
    for i in range(config["num_hidden_layers"]):
        for module, dst, sources in (
            ("self_attn", "qkv", ("q_proj", "k_proj", "v_proj")),
            ("mlp", "gate_up", ("gate_proj", "up_proj")),
        ):
            prefix = f"layers.{i}.{module}."
            for part in PARTS:
                rows = [weights.pop(f"{prefix}{src}.{part}") for src in sources]
                weights[f"{prefix}{dst}.{part}"] = mx.concatenate(rows, axis=0)


def prepare(output: Path) -> None:
    prepare_checkpoint(output, QUANT, arrange_weights=_arrange_weights)


def load_q8_encoder(path: Path) -> Encoder:
    config = json.loads((path / "config.json").read_text())
    if (config.get("harrier_source_revision") != REVISION or config.get("quantization") != QUANT
            or config.get("harrier_layout") != LAYOUT):
        raise ValueError("Expected a checkpoint created by mlx_q8.py prepare")
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(0)
    args = ModelArgs.from_dict(config)
    model = Qwen3Model(args)
    del model.embed_tokens
    for layer in model.layers:
        attn, mlp = layer.self_attn, layer.mlp
        qkv_width = (attn.n_heads + 2 * attn.n_kv_heads) * args.head_dim
        attn.qkv = nn.Linear(args.hidden_size, qkv_width, bias=False)
        mlp.gate_up = nn.Linear(args.hidden_size, 2 * args.intermediate_size, bias=False)
        del attn.q_proj, attn.k_proj, attn.v_proj, mlp.gate_proj, mlp.up_proj
    nn.quantize(model, **QUANT)
    model.load_weights(str(path / "model.safetensors"), strict=True)
    model.eval()
    mx.eval(model.parameters())

    files = [path / f"embed_tokens.{part}.npy" for part in PARTS]
    groups = args.hidden_size // QUANT["group_size"]
    widths = (args.hidden_size // 4, groups, groups)
    for file, width, dtype in zip(files, widths, (np.uint32, np.float16, np.float16), strict=True):
        array = np.load(file, mmap_mode="r", allow_pickle=False)
        if array.shape != (args.vocab_size, width) or array.dtype != dtype:
            raise ValueError("Invalid Q8 embedding table shape or dtype")

    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=MAX_TOKENS)
    tokenizer.no_padding()

    def embed_rows(rows):
        ids = np.full((len(rows), max(map(len, rows))), config["pad_token_id"], dtype=np.int32)
        for index, row in enumerate(rows):
            ids[index, :len(row)] = row
        # Release each read-only mapping after gathering, even as new vocabulary is encountered.
        weight, scales, biases = (
            mx.array(np.load(file, mmap_mode="r", allow_pickle=False)[ids]) for file in files
        )
        return mx.dequantize(weight, scales, biases, **QUANT)

    run_batch = make_pooled_batch(model, embed_rows)

    def encode(texts):
        return encode_rows([item.ids for item in tokenizer.encode_batch(texts)], run_batch)

    return encode


if __name__ == "__main__":
    run_cli(__doc__, prepare, load_q8_encoder, 18328)
