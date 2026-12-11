from collections.abc import Callable
from typing import Final

from transformers import PreTrainedTokenizerBase

MAX_TOKENS: Final = 32_768
SHORT_BATCH_MAX_TOKENS: Final = 512
type Encoder = Callable[[list[str]], tuple[list[list[float]], int]]


def make_encoder(
    tokenizer: PreTrainedTokenizerBase,
    run_batch: Callable[[list[list[int]]], list[list[float]]],
) -> Encoder:
    """Tokenize once and isolate long inputs before padding any GPU batch."""
    def encode(texts: list[str]) -> tuple[list[list[float]], int]:
        rows: list[list[int]] = tokenizer(
            texts, truncation=True, max_length=MAX_TOKENS, return_attention_mask=False,
        )["input_ids"]
        return encode_rows(rows, run_batch)

    return encode


def encode_rows(
    rows: list[list[int]],
    run_batch: Callable[[list[list[int]]], list[list[float]]],
) -> tuple[list[list[float]], int]:
    vectors: list[list[float]] = [[] for _ in rows]
    short: list[tuple[int, list[int]]] = []
    for index, tokens in enumerate(rows):
        if len(tokens) <= SHORT_BATCH_MAX_TOKENS:
            short.append((index, tokens))
        else:
            (vectors[index],) = run_batch([tokens])
    if short:
        batch = run_batch([tokens for _, tokens in short])
        for (index, _), vector in zip(short, batch, strict=True):
            vectors[index] = vector
    return vectors, sum(map(len, rows))
