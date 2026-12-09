"""Actual HuggingFace text payload counts; never truncate source to fit."""
from __future__ import annotations

from llama_index.core.schema import MetadataMode

from common.embedding import EmbeddingBudgetError

EMBEDDING_PAYLOAD_POLICY = "code-full-embedding-payload-v1"


def validate_embedding_payload(nodes, embed_model, *, phase):
    """Match HuggingFaceEmbedding -> SentenceTransformer.encode(prompt_name=text).

    Use the *attached* tokenizer, prompts and effective limits, not a separately
    downloaded tokenizer or a hardcoded model/cache path. Explicitly injected
    non-HF embedding providers (including offline stubs) own their token limits.
    This function is called outside transformation caching, before inference.
    """
    model = getattr(embed_model, "_model", None)
    if model is None:
        if embed_model.class_name() == "HuggingFaceEmbedding":
            raise EmbeddingBudgetError("Cannot verify code embedding: missing HuggingFace model/tokenizer")
        return
    tokenizer = model.tokenizer
    limits = (embed_model.max_length, model.max_seq_length)
    if tokenizer is None or any(not isinstance(value, int) or value <= 0 for value in limits):
        raise EmbeddingBudgetError("Cannot verify code embedding tokenizer/sequence limit")
    limit = min(limits)
    prompt = model.prompts.get("text") or ""
    for node in nodes:
        payload = prompt + node.get_content(metadata_mode=MetadataMode.EMBED)
        count = len(tokenizer.encode(payload, add_special_tokens=True, truncation=False))
        if count > limit:
            path = node.metadata.get("file_path", "")
            raise EmbeddingBudgetError(
                f"Code embedding payload overflow ({phase}): file={path!r}, "
                f"node={node.node_id}, source=[{node.start_char_idx}:{node.end_char_idx}), "
                f"tokens={count}, limit={limit}; no truncation or embedding attempted. "
                "Use a token-safe source partition in a new index; the previous document is retained."
            )
