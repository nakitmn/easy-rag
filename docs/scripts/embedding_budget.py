"""Check actual HF embedding inputs before any embedding batch can truncate them."""
from llama_index.core.schema import MetadataMode


def validate_embedding_payload(nodes, embed_model):
    # The product factory returns HuggingFaceEmbedding backed by SentenceTransformer.
    # Explicitly injected embeddings (offline stubs/other providers) own their limits.
    model = getattr(embed_model, "_model", None)
    if model is None:
        return
    tokenizer = model.tokenizer
    limit = min(embed_model.max_length, model.max_seq_length)
    prompt = model.prompts.get("text") or ""
    for node in nodes:
        payload = prompt + node.get_content(metadata_mode=MetadataMode.EMBED)
        count = len(tokenizer.encode(payload, add_special_tokens=True, truncation=False))
        if count > limit:
            m = node.metadata
            raise ValueError(f"Markdown embedding payload {count} tokens exceeds {limit}; "
                             f"{m.get('file_path', '')} source [{m['char_start']}:{m['char_end']}]; "
                             "reduce RAG_DOCS_CHUNK_MAX_CHARS or contextual headings; no embedding attempted")
