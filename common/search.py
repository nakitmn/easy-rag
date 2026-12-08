"""Independent index loading/retrieval and optional synthesis, without LLM setup."""
from __future__ import annotations
import json
from pathlib import Path
from llama_index.core.schema import MetadataMode
from common import config
from common.embedding import build_embed_model, signature
from common.indexing import IndexLock, MANIFEST, MARKER, load_stores, read_manifest, validate_stores

ANSWER_SYSTEM_PROMPT = (
    "Ты — ассистент по документации и кодовой базе C#. Отвечай по-русски, кратко. "
    "Опирайся ТОЛЬКО на приведённые материалы, ссылайся на них как [1], [2]. "
    "Называй конкретные файлы и разделы/методы. Если ответа в материалах нет, "
    "скажи об этом и не выдумывай."
)


def _find_rag_profile(value):
    if isinstance(value, dict):
        if isinstance(value.get("rag_profile"), str):
            return value["rag_profile"]
        values = value.values()
    elif isinstance(value, list):
        values = value
    else:
        return None
    for item in values:
        found = _find_rag_profile(item)
        if found is not None:
            return found
    return None


def _read_index_profile(directory: Path):
    if (directory / "rag_meta.json").exists():
        with (directory / "rag_meta.json").open(encoding="utf-8") as stream:
            return json.load(stream).get("profile")
    with (directory / "docstore.json").open(encoding="utf-8") as stream:
        return _find_rag_profile(json.load(stream))


def load_index(index_dir: Path, embed_model=None, *, expected_kind=None, embed_factory=None):
    directory = Path(index_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Index unavailable: {directory}")
    if (directory / MARKER).exists():
        raise RuntimeError(f"Index locked or unfinished write: {directory / MARKER}")
    # Lock both manifest and stores as one consistent read. Legacy writers do not
    # participate in this protocol and must be stopped before a query.
    with IndexLock(directory):
        manifest = None
        if not (directory / "index_store.json").is_file():
            raise FileNotFoundError(f"Index stores missing: {directory}")
        if (directory / MANIFEST).exists():
            manifest = read_manifest(directory)
            if expected_kind and manifest["kind"] != expected_kind:
                raise ValueError(f"Expected {expected_kind} index, found {manifest['kind']}")
            if manifest["signature"].get("embedding") != signature():
                raise ValueError("Index embedding model/max_length differs from configuration")
        else:
            if expected_kind == "docs":
                raise ValueError("Legacy C# storage cannot be used as a docs index")
            profile = _read_index_profile(directory)
            if not isinstance(profile, str):
                raise ValueError("Missing legacy embedding profile; cannot establish compatibility")
            if profile.split(":", 1)[-1] != config.embed().model:
                raise ValueError(f"Legacy embedding mismatch: {profile}")
        model = embed_model if embed_model is not None else (embed_factory or build_embed_model)()
        index = load_stores(directory, model)
        if manifest is not None:
            validate_stores(index, manifest)
        return index


def retrieve(index, question: str, top_k: int):
    return index.as_retriever(similarity_top_k=top_k).retrieve(question)


def build_context(chunks) -> str:
    limit = config.retrieval().source_max_chars
    blocks = []
    for i, chunk in enumerate(chunks, 1):
        m = chunk.metadata
        content = chunk.get_content(metadata_mode=MetadataMode.NONE)
        if len(content) > limit:
            content = content[:limit] + "\n… (обрезано)"
        score = f"{chunk.score:.3f}" if chunk.score is not None else "-"
        source = f"[{i}] {m.get('kind', 'code')} Файл: {m.get('file_path', '?')} (score={score})"
        if m.get("kind") == "docs":
            source += f"\nРаздел: {' > '.join(m.get('heading_path', []))} [section {m.get('section_ordinal')}, part {m.get('part_ordinal')}]"
            source += f"\nСтроки: {m.get('line_start')}–{m.get('line_end')}; символы: {m.get('char_start')}:{m.get('char_end')}"
        else:
            source += f"\nОписание: {m.get('section_summary', '(без enrichment)')}"
            source += f"\nКлючевые слова: {m.get('excerpt_keywords', '-')}"
        blocks.append(source + "\n" + content)
    return "\n\n".join(blocks)


def synthesize(llm, question, chunks, *, system_prompt=ANSWER_SYSTEM_PROMPT,
               context_builder=build_context, material_label="Материалы"):
    from llama_index.core.llms import ChatMessage, MessageRole
    messages = [ChatMessage(role=MessageRole.SYSTEM, content=system_prompt),
                ChatMessage(role=MessageRole.USER,
                            content=f"Вопрос: {question}\n\n{material_label}:\n\n{context_builder(chunks)}")]
    try:
        return str(llm.chat(messages).message.content).strip()
    except Exception as exc:
        raise RuntimeError(f"Query LLM analysis failed: {exc}") from exc


def combined_retrieve(question, directories, top_k, *, embed_model=None):
    chunks, errors = [], []
    model = embed_model
    model_error = None

    def get_model():
        nonlocal model, model_error
        if model_error is not None:
            raise RuntimeError(f"Shared embedding unavailable: {model_error}")
        if model is None:
            try:
                model = build_embed_model()
            except Exception as exc:
                model_error = exc
                raise RuntimeError(f"Shared embedding unavailable: {exc}") from exc
        return model
    # One configured model, lazily built after a compatible index has opened.
    for kind in ("docs", "code"):
        directory = directories.get(kind)
        if directory is None:
            continue
        try:
            index = load_index(directory, model, expected_kind=kind, embed_factory=get_model)
            found = retrieve(index, question, top_k)
            chunks.extend(sorted(found, key=lambda n: n.score if n.score is not None else float('-inf'), reverse=True))
        except config.ConfigError:
            raise
        except Exception as exc:
            errors.append(f"{kind} index {directory}: {exc}")
    return chunks, errors
