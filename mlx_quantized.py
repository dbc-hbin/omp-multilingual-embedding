"""Shared checkpoint preparation and pooled MLX inference for quantized Harrier."""

import argparse
import json
import shutil
from pathlib import Path

import mlx.core as mx
from huggingface_hub import hf_hub_download
from mlx_lm.models.qwen3 import swiglu

from embedding_api import MODEL, create_app

REVISION = "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee"
TOKENIZER_FILES = (
    "tokenizer.json", "tokenizer_config.json", "added_tokens.json",
    "special_tokens_map.json", "vocab.json", "merges.txt",
)


def prepare_checkpoint(output: Path, quant: dict, *, arrange_weights=None) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    files = {
        name: Path(hf_hub_download(MODEL, name, revision=REVISION))
        for name in ("config.json", "model.safetensors", *TOKENIZER_FILES)
    }
    config = json.loads(files["config.json"].read_text())
    config.update(quantization=quant, quantize_activations=False, harrier_source_revision=REVISION)
    weights = {}
    for name, weight in mx.load(str(files["model.safetensors"])).items():
        if weight.ndim != 2:
            weights[name] = weight.astype(mx.float16)
            continue
        # Quantize the original BF16 values; only cast the resulting metadata.
        packed, scales, biases = mx.quantize(weight, **quant)
        prefix = name.removesuffix(".weight")
        weights[name] = packed
        weights[f"{prefix}.scales"] = scales.astype(mx.float16)
        weights[f"{prefix}.biases"] = biases.astype(mx.float16)
    output.mkdir(parents=True)
    if arrange_weights is not None:
        arrange_weights(output, config, weights)
    mx.save_safetensors(str(output / "model.safetensors"), weights)
    for filename in TOKENIZER_FILES:
        shutil.copyfile(files[filename], output / filename)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")


def make_pooled_batch(model, embed_rows):
    def block(layer, x, last=None):
        attn, mlp = layer.self_attn, layer.mlp
        batch, length, _ = x.shape
        head_dim = model.args.head_dim
        cuts = [attn.n_heads * head_dim, (attn.n_heads + attn.n_kv_heads) * head_dim]
        q, k, v = mx.split(attn.qkv(layer.input_layernorm(x)), cuts, axis=-1)
        q = attn.rope(attn.q_norm(q.reshape(batch, length, -1, head_dim)).transpose(0, 2, 1, 3))
        k = attn.rope(attn.k_norm(k.reshape(batch, length, -1, head_dim)).transpose(0, 2, 1, 3))
        v = v.reshape(batch, length, -1, head_dim).transpose(0, 2, 1, 3)
        z = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale, mask="causal")
        z = z.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        if last is not None:
            # Only the pooled row needs the final layer's output projection and MLP.
            z = z[mx.arange(batch), last][:, None, :]
            x = x[mx.arange(batch), last][:, None, :]
        x = x + attn.o_proj(z)
        gate, up = mx.split(mlp.gate_up(layer.post_attention_layernorm(x)), 2, axis=-1)
        return x + mlp.down_proj(swiglu(gate, up))

    def compile_group(layers):
        @mx.compile
        def apply(x):
            for layer in layers:
                x = block(layer, x)
            return x

        return apply

    prefix = model.layers[:-1]
    groups = [compile_group(prefix[i:i + 4]) for i in range(0, len(prefix), 4)]

    @mx.compile
    def finish(x, last):
        pooled = model.norm(block(model.layers[-1], x, last)[:, 0]).astype(mx.float32)
        return pooled / mx.linalg.norm(pooled, axis=-1, keepdims=True)

    def run_batch(rows):
        x = embed_rows(rows)
        # Reclaim intermediate activations between groups on larger batches.
        flush = mx.eval if x.shape[0] * x.shape[1] >= 128 else mx.async_eval
        for group in groups:
            x = group(x)
            flush(x)
        return finish(x, mx.array([len(row) - 1 for row in rows])).tolist()

    return run_batch


def run_cli(description, prepare, load_encoder, port):
    parser = argparse.ArgumentParser(description=description)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="write a new local checkpoint").add_argument("directory", type=Path)
    commands.add_parser("serve", help=f"serve this checkpoint on 127.0.0.1:{port}").add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.directory)
    else:
        import uvicorn

        uvicorn.run(create_app(load_encoder(args.directory)), host="127.0.0.1", port=port)
