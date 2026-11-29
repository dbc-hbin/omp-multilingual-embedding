import torch
from torch.nn.functional import normalize
from transformers import AutoModel, AutoTokenizer

from embedding_batches import Encoder, make_encoder


class CudaUnavailableError(RuntimeError):
    """CUDA or native BF16 support is missing."""


def load_cuda_encoder(model_id: str) -> Encoder:
    """Load the official Harrier checkpoint in BF16 on the NVIDIA GPU."""
    if not torch.cuda.is_available():
        raise CudaUnavailableError("CUDA is unavailable; install the CUDA PyTorch build and an NVIDIA driver.")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise CudaUnavailableError("Harrier CUDA requires a GPU with native BF16 support.")

    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="right")
    model = AutoModel.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.to(device).eval()

    @torch.inference_mode()
    def run_batch(tokens: list[list[int]]) -> list[list[float]]:
        inputs = tokenizer.pad({"input_ids": tokens}, padding=True, return_tensors="pt").to(device)
        mask = inputs["attention_mask"]
        hidden = model(**inputs, use_cache=False).last_hidden_state
        # With right padding, the token count gives the last non-padding position.
        lengths = mask.sum(dim=1)
        rows = torch.arange(len(tokens), device=device)
        vectors = normalize(hidden[rows, lengths - 1].float(), dim=1)
        return vectors.tolist()

    return make_encoder(tokenizer, run_batch)
