"""Shared embedding factory; importing this module never loads a model."""
from typing import Optional
from common import config


class EmbeddingBudgetError(ValueError):
    """Fatal preparation refusal: a complete embedding input would be truncated."""


def _resolve_embed_device() -> str:
    device = config.embed().device
    if device != "auto":
        return device
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def build_embed_model(model_name: Optional[str] = None, device: Optional[str] = None,
                      max_length: Optional[int] = None, batch_size: Optional[int] = None):
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    ec = config.embed()
    return HuggingFaceEmbedding(
        model_name=model_name or ec.model, device=device or _resolve_embed_device(),
        model_kwargs={"torch_dtype": ec.dtype}, max_length=max_length or ec.max_length,
        embed_batch_size=batch_size or ec.batch_size,
    )


def signature() -> dict:
    ec = config.embed()
    return {"model": ec.model, "max_length": ec.max_length}
