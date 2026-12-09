"""Шаг 2: AST-чанкинг + enrichment + эмбеддинг → персистентный векторный индекс.

Нарезку, extractors и заголовки переиспользует из ``ast_llamaindex`` (файл не
редактируется). Enrichment — LLM домена ``enrichment`` (конфиг в корневом
``.env``, см. ``config.py``), эмбеддинг — локальная модель (``RAG_EMBED_*``).

Инкрементальность: docstore hashes по стабильным id документов
(sha256 от repo-relative пути) — неизменённые файлы пропускаются до сплиттера
(0 LLM-вызовов, 0 эмбеддингов). Маркер ``rag_profile`` в metadata входит в
hash документа: смена режима (enrich↔plain) или embedding-модели переиндексирует
всё, а не смешивает несовместимые векторы.

Каталог индекса (``--index-dir``) принадлежит клиенту — дефолтов нет. Индекс:
docstore.json, index_store.json, default__vector_store.json (+ стабы) и
``rag_meta.json`` с корнем корпуса (schema v2 — путь относительно каталога
индекса, поэтому rag_meta.json одинаков на любой машине и индекс можно
коммитить в git; legacy v1 с абсолютным путём читается и мигрирует при
первом прогоне) и профилем. Root-guard: повторный прогон с другим ``--path``
— ошибка без ``--switch-root``; смена профиля (enrich↔plain
или embedding-модель) — предупреждение с подсказкой ``--reset``.

Подготовка выполняется без persistent docstore/vector_store; старый документ
заменяется лишь после token preflight, enrichment и embedding. Повторные прогоны
только обновляют, ничего не удаляют (частичный прогон по подпапке безопасен). ``--prune`` удаляет
документы, отсутствующие в текущем прогоне, — вручную (``delete_ref_doc`` +
``vector_store.delete``): встроенный UPSERTS_AND_DELETE в 0.14.x несовместим с
чанками в docstore — сносит их как «пропавшие документы», потому что
``get_all_document_hashes()`` возвращает id всех записей, включая чанки.

Батч-персист: документы нарезаются на батчи по ``RAG_BATCH_SIZE`` из .env,
индекс персистится после каждого батча — падение длинного прогона (429/
таймаут LLM) теряет только текущий батч, а docstore-дедуп даёт бесплатный
resume при перезапуске. Упавший батч деградирует до per-file-прогона: битые
файлы фиксируются и пропускаются (сводка в конце), остальные обрабатываются;
несколько файлов подряд с ошибками останавливают прогон (guard от полного
outage эндпоинта).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.extractors.interface import DEFAULT_NODE_TEXT_TEMPLATE
from llama_index.core.schema import BaseNode, Document, TransformComponent

import config
from common.indexing import MANIFEST, MARKER, delete_document, update_index
from common.sources import scan_sources
from common.embedding import signature as embedding_signature
from ast_llamaindex import (
    EXCLUDE_DIRS,
    SUPPORTED_LANGUAGES,
    _build_extractors,
    _build_splitter,
    _inject_context_headers,
)
from llm_provider import LLMConfigError, build_enrichment_llm
from enrichment_lifecycle import EnrichmentSession, require_sync_enrichment_context
from semantic_chunks import CHUNK_POLICY
from embedding_budget import EMBEDDING_PAYLOAD_POLICY, validate_embedding_payload
from common.embedding import EmbeddingBudgetError

# Metadata-ключи, НЕ попадающие в текст эмбеддинга и LLM-контекста. Всё
# остальное (file_path, section_summary, excerpt_keywords) — попадает.
EXCLUDED_METADATA_KEYS = [
    "file_name",
    "file_size",
    "creation_date",
    "last_modified_date",
    "rag_profile",
]

# Guard от полного outage эндпоинта: per-file-фолбэк с ретраями OpenAI-клиента
# может подолгу жечь время на каждом файле подряд; стоп после N неудач
# (прогресс уже персистнут, перезапуск продолжит с места остановки).
_MAX_CONSECUTIVE_FILE_FAILURES = 10


# --- rag_meta.json ---------------------------------------------------------------

def _read_meta(index_dir: Path) -> Optional[dict]:
    meta_path = index_dir / "rag_meta.json"
    if not meta_path.exists():
        return None
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _chunk_policy() -> dict:
    return {"splitter": CHUNK_POLICY, "max_chars": config.chunking().chunk_max_chars}


def _embedding_payload_policy() -> dict:
    return {"policy": EMBEDDING_PAYLOAD_POLICY, "embedding": embedding_signature()}


def _write_meta(index_dir: Path, corpus_root: Path, profile: str) -> None:
    try:
        # Относительный от каталога индекса корень делает rag_meta.json
        # одинаковым на любой машине — индекс можно коммитить в git.
        saved_root: str = os.path.relpath(
            corpus_root.resolve(), start=index_dir.resolve()
        )
    except ValueError:
        # Windows: корпус и индекс на разных дисках — относительный путь
        # невозможен, храним абсолютный.
        saved_root = str(corpus_root.resolve())
    meta = {
        "schema_version": 2,
        "corpus_root": saved_root,
        "profile": profile,
        "chunk_policy": _chunk_policy(),
        "embedding_payload_policy": _embedding_payload_policy(),
    }
    index_dir.mkdir(parents=True, exist_ok=True)
    with (index_dir / "rag_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _resolve_saved_root(index_dir: Path, raw: str) -> Path:
    """Legacy v1: абсолютный corpus_root — как записан; schema v2: резолв от каталога индекса."""
    saved = Path(raw)
    if saved.is_absolute():
        return saved.resolve()
    return (index_dir.resolve() / saved).resolve()


# --- Embedding ----------------------------------------------------------------

from common.embedding import _resolve_embed_device, build_embed_model


def _ensure_enrichment_llm_alive(llm) -> None:
    """Префлайт enrichment-эндпоинта: понятная ошибка вместо httpx-трейсбека."""
    import httpx

    base = str(getattr(llm, "api_base", "")).rstrip("/")
    # Cloud-эндпоинты (z.ai) требуют Authorization — LM Studio игнорирует ключ.
    headers = {}
    if getattr(llm, "api_key", None):
        headers["Authorization"] = f"Bearer {llm.api_key}"
    try:
        r = httpx.get(
            f"{base}/models",
            timeout=config.enrichment_llm().preflight_timeout_s,
            headers=headers,
        )
        r.raise_for_status()
    except Exception as e:
        raise LLMConfigError(
            f"LLM enrichment-домена недоступна: {base} ({e})\n"
            "Проверь, что эндпоинт запущен/доступен и ключ верен "
            "(RAG_ENRICHMENT_BASE_URL / RAG_ENRICHMENT_API_KEY)."
        ) from e


# --- Стабильные id и нормализация документов -----------------------------------

def _stable_doc_id(rel_path: str) -> str:
    return hashlib.sha256(f"rag-doc:{rel_path}".encode()).hexdigest()


def _normalize_documents(
    documents: List[Document],
    corpus_root: Path,
    enrich: bool,
    embed_model_name: str,
) -> None:
    """In-place: абсолютный file_path → repo-relative, маркер rag_profile,
    стабильный ``id_`` (наследуется чанками как ref_doc_id)."""
    profile = ("enrich" if enrich else "plain") + f":{embed_model_name}"
    root = corpus_root.resolve()
    for d in documents:
        fp = Path(d.metadata["file_path"])
        rel = fp.resolve().relative_to(root).as_posix()
        d.metadata["file_path"] = rel
        d.metadata["rag_profile"] = profile
        # Даты SimpleDirectoryReader входят в Document.hash: без выбрасывания
        # любой git checkout/перенос корпуса меняет mtime и ломает docstore-дедуп.
        d.metadata.pop("creation_date", None)
        d.metadata.pop("last_modified_date", None)
        d.id_ = _stable_doc_id(rel)


# --- Transformation: заголовки + excluded-ключи metadata -----------------------

class HeaderMetadataTransform(TransformComponent):
    """Заголовки ``// File: … / Chunk i/n`` ПОСЛЕ extractors (те видят чистый
    код) и ДО embed_model (заголовок участвует в эмбеддинге), плюс
    excluded-ключи metadata.

    Обязателен именно TransformComponent: IngestionPipeline 0.14.x — pydantic-
    модель и plain-callable в transformations не пропускает.
    """

    def __call__(self, nodes: Sequence[BaseNode], **kwargs) -> Sequence[BaseNode]:
        _inject_context_headers(list(nodes))
        for n in nodes:
            n.excluded_embed_metadata_keys = EXCLUDED_METADATA_KEYS[:]
            n.excluded_llm_metadata_keys = EXCLUDED_METADATA_KEYS[:]
        return nodes


def _prepare_code_nodes(documents, splitter, extractors, embed_model, session):
    """Private staging: check known input before LLM, final input before embedding.

    Neither pipeline has a persistent docstore/vector_store. Budget checks live
    outside the transformation cache and always run, including cached responses.
    """
    nodes = list(splitter(documents))
    projected = [node.model_copy(deep=True) for node in nodes]
    if extractors:
        for node in projected:
            node.text_template = DEFAULT_NODE_TEXT_TEMPLATE
    HeaderMetadataTransform()(projected)
    validate_embedding_payload(projected, embed_model, phase="before-enrichment")

    pipeline = IngestionPipeline(transformations=[*extractors, HeaderMetadataTransform()])
    nodes = list(session.run(pipeline, nodes=nodes) if extractors else pipeline.run(nodes=nodes))
    validate_embedding_payload(nodes, embed_model, phase="before-embedding")
    embedding = IngestionPipeline(transformations=[embed_model])
    return list(session.run(embedding, nodes=nodes) if extractors else embedding.run(nodes=nodes))


def _replace_legacy_documents(index, sc, documents, nodes):
    """Replace only after the entire private preparation succeeded."""
    grouped = {doc.id_: [] for doc in documents}
    for node in nodes:
        if node.ref_doc_id not in grouped:
            raise ValueError(f"Prepared code node has unknown source: {node.node_id}")
        grouped[node.ref_doc_id].append(node)
    for doc in documents:
        delete_document(index, doc.id_)
        if grouped[doc.id_]:
            index.insert_nodes(grouped[doc.id_])
        sc.docstore.add_documents([doc], allow_update=True)
        sc.docstore.set_document_hash(doc.id_, doc.hash)


# --- Storage -------------------------------------------------------------------

def _load_or_create_index(
    sc: StorageContext, persist_dir: Path, embed_model
) -> VectorStoreIndex:
    """Релоад переиспользует уже созданный index_struct; только новый — пустой.

    IngestionPipeline с vector_store= не регистрирует index_struct в
    index_store, поэтому ``load_index_from_storage`` без этого паттерна падает.
    """
    if (persist_dir / "index_store.json").exists():
        return load_index_from_storage(sc, embed_model=embed_model)
    return VectorStoreIndex(nodes=[], storage_context=sc, embed_model=embed_model)


def _vector_count(vector_store) -> int:
    try:
        data = vector_store.to_dict()
        d = data.get("data", data)
        return len(d.get("embedding_dict", {}))
    except Exception:
        return -1


# --- Главный вход ----------------------------------------------------------------

def build_index(
    code_path: Path,
    index_dir: Path,
    *,
    enrich: bool = True,
    max_files: Optional[int] = None,
    batch_size: Optional[int] = None,
    prune: bool = False,
    reset: bool = False,
    switch_root: bool = False,
) -> Dict:
    """Построить/обновить векторный индекс по папке с исходниками.

    ``max_files``/``batch_size`` = None → из конфига (``config.chunking()``).
    Каталог индекса принадлежит клиенту; корень корпуса фиксируется в
    ``rag_meta.json`` — повторный прогон с другим корнем без ``--switch-root``
    падает root-guard'ом.

    Возвращает статистику: files_loaded/processed/skipped/failed,
    chunks_indexed, docstore_docs, vectors, тайминги.
    """
    if enrich:
        require_sync_enrichment_context()
    ec = config.embed()
    if max_files is None:
        max_files = config.chunking().max_files
    if batch_size is None:
        batch_size = config.chunking().batch_size
    if batch_size < 1:
        raise ValueError(f"batch_size должен быть ≥ 1, получено {batch_size}")

    profile = ("enrich" if enrich else "plain") + f":{ec.model}"
    persist_dir = Path(index_dir)
    if (persist_dir / MANIFEST).exists() or (persist_dir / MARKER).exists():
        raise ValueError("Sources index/unfinished write cannot be updated with --path; use sources mode or a new directory")
    if (not reset and persist_dir.exists() and any(persist_dir.iterdir()) and
            not (persist_dir / "index_store.json").is_file()):
        raise ValueError("Unknown/incomplete legacy storage; use a new directory")
    meta = _read_meta(persist_dir)
    if (not reset and (persist_dir / "index_store.json").exists() and
            (not meta or meta.get("embedding_payload_policy") != _embedding_payload_policy())):
        raise ValueError("Code embedding payload policy changed or is unknown; use a new index directory")
    if reset and persist_dir.exists():
        shutil.rmtree(persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    if meta:
        saved_root = _resolve_saved_root(persist_dir, meta.get("corpus_root", ""))
        current_root = Path(code_path).resolve()
        if saved_root != current_root:
            if not switch_root:
                raise SystemExit(
                    "❌ Corpus root индекса не совпадает с --path:\n"
                    f"   в индексе: {saved_root}\n"
                    f"   передано:  {current_root}\n"
                    "   Варианты: указать --path сохранённого корня; собрать "
                    "отдельный индекс (--index-dir <новый каталог>); сменить "
                    "корень осознанно — --switch-root (совет: добить смену "
                    "прогоном с --prune — doc-id старых путей станут сиротами)."
                )
            print(
                f"⚠️  Смена corpus root: {saved_root} → {current_root}. "
                "Doc-id старых путей останутся в индексе сиротами — добей "
                "смену прогоном с --prune."
            )
        elif meta.get("profile") != profile:
            print(
                f"⚠️  Профиль индекса {meta.get('profile')} ≠ текущий {profile}. "
                "Неизменённые файлы не будут пересчитаны — для полной "
                "пересборки запусти с --reset. Прогон продолжается."
            )

    if (not reset and (persist_dir / "index_store.json").exists() and
            (not meta or meta.get("chunk_policy") != _chunk_policy())):
        raise ValueError("C# chunk policy changed or is unknown; rebuild in a new index directory")

    t0 = time.perf_counter()
    print(
        f"🧠 Embedding: {ec.model} (device={_resolve_embed_device()}, "
        f"dtype={ec.dtype}, max_length={ec.max_length})"
    )
    embed_model = build_embed_model()
    Settings.embed_model = embed_model  # для insert_nodes и ретривера

    t_setup = time.perf_counter() - t0

    sc = (
        StorageContext.from_defaults(persist_dir=str(persist_dir))
        if (persist_dir / "docstore.json").exists()
        else StorageContext.from_defaults()
    )
    index = _load_or_create_index(sc, persist_dir, embed_model)

    print(f"📂 Загрузка файлов из {code_path}...")
    legacy_scan = None
    if prune:
        legacy_scan = scan_sources([Path(code_path)], set(SUPPORTED_LANGUAGES),
                                   [pattern.split("/")[1] for pattern in EXCLUDE_DIRS])
        documents = []
        for observation in legacy_scan.files.values():
            try:
                documents.extend(SimpleDirectoryReader(
                    input_files=[str(observation.path)], errors="strict", raise_on_error=True
                ).load_data())
            except Exception as exc:
                legacy_scan.errors.append(f"Read {observation.path}: {exc}")
    else:
        reader = SimpleDirectoryReader(
            input_dir=str(code_path), recursive=True, exclude=EXCLUDE_DIRS,
            required_exts=list(SUPPORTED_LANGUAGES.keys()),
        )
        documents = reader.load_data()
    if max_files is not None:
        documents = documents[:max_files]
    _normalize_documents(documents, Path(code_path), enrich, ec.model)
    print(f"📄 Загружено документов: {len(documents)}")

    hashes_before = {
        d.id_: sc.docstore.get_document_hash(d.id_) for d in documents
    }

    splitters = {ext: _build_splitter(ext) for ext in SUPPORTED_LANGUAGES}
    # Resolve enrichment only after dedup: no-op updates need no LLM or loop.
    needs_enrichment = enrich and any(d.hash != hashes_before[d.id_] for d in documents)
    llm = None
    if needs_enrichment:
        llm = build_enrichment_llm()
        _ensure_enrichment_llm_alive(llm)
        cc = config.chunking()
        extractors = _build_extractors(llm, cc.num_workers, cc.num_keywords)
    else:
        extractors = ()

    failed: Dict[str, Tuple[str, str]] = {}  # id_ → (file_path, error)
    consecutive_failures = 0
    all_nodes: List[BaseNode] = []
    t_run = time.perf_counter()
    with EnrichmentSession() as session:
        session.set_llm(llm)

        for ext, splitter in splitters.items():
            docs = [
                d
                for d in documents
                if Path(d.metadata.get("file_path", "")).suffix.lower() == ext
            ]
            if not docs:
                continue
            n_batches = (len(docs) + batch_size - 1) // batch_size
            mode = "AST + enrichment + embedding" if enrich else "AST + embedding"
            print(
                f"🔧 [{ext}] {mode}: {len(docs)} файлов, "
                f"{n_batches} батчей по ≤{batch_size}..."
            )
            for bi in range(n_batches):
                batch = docs[bi * batch_size : (bi + 1) * batch_size]
                changed = [d for d in batch if d.hash != hashes_before[d.id_]]
                ready: List[Document] = []
                nodes: List[BaseNode] = []
                try:
                    if changed:
                        nodes = _prepare_code_nodes(changed, splitter, extractors, embed_model, session)
                        ready = changed
                    consecutive_failures = 0
                except EmbeddingBudgetError:
                    raise
                except Exception:
                    # Битый файл или сбой эндпоинта не должен валить батч:
                    # изолируем per-file (неизменённые доки дедуп пропустит
                    # бесплатно, без LLM).
                    for d in changed:
                        try:
                            nodes.extend(_prepare_code_nodes([d], splitter, extractors, embed_model, session))
                            ready.append(d)
                            consecutive_failures = 0
                        except EmbeddingBudgetError:
                            raise
                        except Exception as e:
                            consecutive_failures += 1
                            failed[d.id_] = (
                                d.metadata.get("file_path", d.id_),
                                str(e),
                            )
                            print(
                                f"   ⚠️  Файл не проиндексирован: "
                                f"{failed[d.id_][0]} ({str(e)[:160]})"
                            )
                            if consecutive_failures >= _MAX_CONSECUTIVE_FILE_FAILURES:
                                print(
                                    f"\n❌ {_MAX_CONSECUTIVE_FILE_FAILURES} файлов "
                                    "подряд не проиндексированы — эндпоинт "
                                    "недоступен или файлы битые. Останавливаю "
                                    f"прогон; прогресс персистнут ({persist_dir}). "
                                    "Перезапусти позже — продолжит с места остановки."
                                )
                                raise RuntimeError(
                                    f"{_MAX_CONSECUTIVE_FILE_FAILURES} файлов "
                                    "подряд не проиндексированы"
                                ) from e
                _replace_legacy_documents(index, sc, ready, nodes)
                all_nodes.extend(nodes)
                # Only successfully prepared documents have been replaced.
                batch_changed = [
                    d
                    for d in batch
                    if d.id_ not in failed
                    and sc.docstore.get_document_hash(d.id_) != hashes_before[d.id_]
                ]
                if nodes or batch_changed:
                    sc.persist(persist_dir=str(persist_dir))
                    _write_meta(persist_dir, Path(code_path).resolve(), profile)
                failed_here = sum(1 for d in batch if d.id_ in failed)
                print(
                    f"   📦 [{ext}] батч {bi + 1}/{n_batches}: "
                    f"обработано {len(batch_changed)}, "
                    f"пропущено {len(batch) - len(batch_changed) - failed_here}, "
                    f"не удалось {failed_here} "
                    f"({time.perf_counter() - t_run:.0f} с)"
                )
    t_pipeline = time.perf_counter() - t_run

    # Финальный безусловный персист: флашит --prune-удаления и удаления
    # упавших документов, когда все батчи оказались no-op (персист по условию).
    prune_skipped = bool(prune and (max_files is not None or not legacy_scan.complete or failed))
    if prune_skipped:
        print("Prune skipped: limited/incomplete scan or preparation failure")
        for error in legacy_scan.errors:
            print(f"ERROR: {error}")
    elif prune:
        doc_ids_now = {d.id_ for d in documents}
        stored_doc_ids = {
            n.id_ for n in sc.docstore.docs.values() if isinstance(n, Document)
        }
        for doc_id in sorted(stored_doc_ids - doc_ids_now):
            delete_document(index, doc_id)

    sc.persist(persist_dir=str(persist_dir))
    _write_meta(persist_dir, Path(code_path).resolve(), profile)

    # Doc с 0 чанков (например, пустой файл) не виден в all_nodes — считаем
    # processed по смене hash-записи в docstore, а не по узлам.
    processed_ids = {
        d.id_
        for d in documents
        if d.id_ not in failed
        and sc.docstore.get_document_hash(d.id_) != hashes_before[d.id_]
    }
    stats = {
        "complete": not failed and not prune_skipped,
        "prune_skipped": prune_skipped,
        "files_loaded": len(documents),
        "files_processed": len(processed_ids),
        "files_skipped": len(documents) - len(processed_ids) - len(failed),
        "files_failed": len(failed),
        "chunks_indexed": len(all_nodes),
        "docstore_docs": len(sc.docstore.docs),
        "vectors": _vector_count(sc.vector_store),
        "t_setup_s": round(t_setup, 1),
        "t_pipeline_s": round(t_pipeline, 1),
        "t_total_s": round(time.perf_counter() - t0, 1),
    }
    if failed:
        print(
            f"\n⚠️  Не проиндексировано файлов: {len(failed)} "
            "(повтори прогон — они будут ретраены):"
        )
        for file_path, err in failed.values():
            print(f"   • {file_path}: {err[:160]}")
    print(f"\n✅ Индекс: {persist_dir}")
    for k, v in stats.items():
        print(f"   {k}: {v}")
    return stats


def build_sources_index(sources, index_dir, *, exclusions, enrich=True,
                        max_files=None, batch_size=None, embed_model=None):
    if enrich:
        require_sync_enrichment_context()
    cc = config.chunking()
    model = embed_model if embed_model is not None else build_embed_model()
    components = None
    setup_error = None

    def prepare(doc, embed):
        nonlocal components, setup_error
        if setup_error is not None:
            raise RuntimeError(f"C# sources setup failed earlier in this update: {setup_error}") from setup_error
        if components is None:
            try:
                llm = None
                if enrich:
                    llm = build_enrichment_llm()
                    session.set_llm(llm)
                    _ensure_enrichment_llm_alive(llm)
                extractors = _build_extractors(llm, cc.num_workers, cc.num_keywords) if enrich else ()
                components = (_build_splitter(".cs"), extractors)
            except Exception as exc:
                # This setup is shared by all files, not a per-document retry.
                setup_error = exc
                raise
        splitter, extractors = components
        return _prepare_code_nodes([doc], splitter, extractors, embed, session)

    def read_document(path):
        return SimpleDirectoryReader(input_files=[str(path)], errors="strict",
                                     raise_on_error=True).load_data()[0]

    with EnrichmentSession() as session:
        return update_index(
            kind="code", roots=sources, exclusions=exclusions, index_dir=index_dir,
            signature={"identity": 1, "splitter": CHUNK_POLICY, "max_chars": cc.chunk_max_chars,
                       "embedding_payload_policy": EMBEDDING_PAYLOAD_POLICY,
                       "enrich": enrich, "embedding": embedding_signature()},
            embed_model=model, prepare=prepare, read_document=read_document,
            batch_size=cc.batch_size if batch_size is None else batch_size,
            max_files=cc.max_files if max_files is None else max_files,
        )


if __name__ == "__main__":
    import textwrap

    cc = config.chunking()

    parser = argparse.ArgumentParser(
        prog="build_index.py",
        description=(
            "Построить/обновить векторный индекс: AST-чанкинг + enrichment "
            "(LLM-домен enrichment) + embedding → SimpleVectorStore."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Примеры (относительные пути — от текущего каталога):
              # оффлайн (без LLM — быстро, для смоука):
              python build_index.py --path ./src --index-dir /tmp/idx --no-enrich

              # полный прогон с enrichment (ключи в корневом .env, см. config.py):
              python build_index.py --path ./src --index-dir ~/.rag/myproject

              # пересоздать индекс с нуля:
              python build_index.py --path ./src --index-dir ~/.rag/myproject --reset

              # удалить из индекса документы, которых нет в прогоне:
              python build_index.py --path ./src --index-dir ~/.rag/myproject --prune
        """),
    )
    parser.add_argument("--source", type=Path, action="append", help="repeatable sources override")
    parser.add_argument("--path", type=Path,
                        help="папка с исходниками (обязательный)")
    parser.add_argument("--index-dir", type=Path, required=True,
                        help="каталог индекса (обязательный)")
    parser.add_argument("--no-enrich", action="store_true",
                        help="без LLM-enrichment (оффлайн)")
    parser.add_argument("--max-files", type=int, default=cc.max_files,
                        help="лимит загружаемых файлов (дев-прогон)")
    parser.add_argument("--batch-size", type=int, default=cc.batch_size,
                        help=f"файлов на батч: персист индекса после каждого "
                             f"батча (по умолчанию: {cc.batch_size})")
    parser.add_argument("--prune", action="store_true",
                        help="удалить из индекса документы, отсутствующие в текущем прогоне")
    parser.add_argument("--reset", action="store_true",
                        help="снести каталог индекса перед прогоном")
    parser.add_argument("--switch-root", action="store_true",
                        help="осознанно сменить corpus root существующего индекса")
    args = parser.parse_args()

    try:
        if args.path is not None and args.source is not None:
            parser.error("--path and --source cannot be combined")
        if args.path is None:
            if args.reset or args.switch_root or args.prune:
                parser.error("--reset/--switch-root/--prune belong to legacy --path; sources updates prune safely automatically")
            sources_cfg = config.sources("code", args.source)
            result = build_sources_index(sources_cfg.roots, args.index_dir,
                                         exclusions=sources_cfg.exclude_names,
                                         enrich=not args.no_enrich, max_files=args.max_files,
                                         batch_size=args.batch_size)
            sys.exit(0 if result["complete"] else 1)
        result = build_index(
            code_path=args.path,
            index_dir=args.index_dir,
            enrich=not args.no_enrich,
            max_files=args.max_files,
            batch_size=args.batch_size,
            prune=args.prune,
            reset=args.reset,
            switch_root=args.switch_root,
        )
        sys.exit(0 if result["complete"] else 1)
    except (config.ConfigError, ValueError, OSError, RuntimeError) as e:
        sys.exit(str(e))
