"""Ordinary LlamaIndex stores plus a small source manifest and exclusive marker.

Preparation is isolated from persisted stores. Persist is deliberately NOT a crash
transaction: a failed persist leaves the marker and requires recovery/rebuild.
"""
from __future__ import annotations

import copy
import json
import os
import uuid
from pathlib import Path

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.schema import Document, NodeRelationship

from common.sources import identity, in_scope, scan_sources
from common.embedding import EmbeddingBudgetError

MANIFEST = "rag_sources.json"
MARKER = ".rag-lock"


def read_manifest(directory: Path) -> dict:
    with (directory / MANIFEST).open(encoding="utf-8") as stream:
        value = json.load(stream)
    if (not isinstance(value, dict) or value.get("manifest_version") != 1 or
            value.get("kind") not in {"docs", "code"} or
            not isinstance(value.get("signature"), dict) or
            not isinstance(value.get("sources"), dict) or
            not isinstance(value.get("documents"), dict)):
        raise ValueError(f"Invalid source manifest: {directory}")
    for sid, source in value["sources"].items():
        if (not isinstance(source, dict) or not isinstance(source.get("canonical"), str) or
                not source["canonical"] or not isinstance(source.get("aliases"), list) or
                any(not isinstance(alias, str) for alias in source["aliases"]) or
                sid != identity("source:v1:", source["canonical"])):
            raise ValueError(f"Invalid source record {sid}")
    for did, doc in value["documents"].items():
        if (not isinstance(doc, dict) or not isinstance(doc.get("canonical"), str) or
                not isinstance(doc.get("owners"), list) or not doc["owners"] or
                any(not isinstance(sid, str) or sid not in value["sources"] for sid in doc["owners"]) or
                not isinstance(doc.get("node_ids"), list) or
                any(not isinstance(node_id, str) for node_id in doc["node_ids"]) or
                not isinstance(doc.get("hash"), str) or
                did != identity(f"doc:v1:{value['kind']}:", doc["canonical"])):
            raise ValueError(f"Invalid document record {did}")
    return value


class IndexLock:
    def __init__(self, directory: Path):
        self.path = directory / MARKER
        self.keep = False
        self.token = f"pid={os.getpid()} operation={uuid.uuid4()}\n"

    def __enter__(self):
        try:
            with self.path.open("x", encoding="utf-8") as stream:
                stream.write(self.token)
        except FileExistsError as exc:
            raise RuntimeError(f"Index locked or unfinished write: {self.path}; recover from backup or rebuild in a new directory") from exc
        return self

    def __exit__(self, *exc):
        if not self.keep:
            if self.path.read_text(encoding="utf-8") != self.token:
                raise RuntimeError(f"Lock ownership changed; marker retained: {self.path}")
            self.path.unlink()


def delete_document(index, doc_id: str) -> None:
    index.delete_ref_doc(doc_id, delete_from_docstore=True)
    # Empty documents have no ref-doc relation; remove their hash/source too.
    index.docstore.delete_document(doc_id, raise_error=False)


def load_stores(directory: Path, embed_model):
    sc = StorageContext.from_defaults(persist_dir=str(directory))
    index = load_index_from_storage(sc, embed_model=embed_model)
    validate_stores(index)
    return index


def validate_stores(index, manifest=None) -> None:
    """Detect valid-JSON data loss instead of reporting a silently empty index.

    Legacy prune could leave unused index-structure entries; tolerate those when
    vectors still exist. Sources stores have a complete manifest and must agree.
    """
    mapping = index.index_struct.nodes_dict
    vectors = set(index.storage_context.vector_store.to_dict()["embedding_dict"])
    if not vectors and mapping:
        raise ValueError("Index structure has nodes but vector store is empty/corrupt")
    if any(vid not in mapping or not index.docstore.document_exists(mapping[vid]) for vid in vectors):
        raise ValueError("Vector/index/docstore references disagree")
    if manifest is not None:
        expected = {nid for doc in manifest["documents"].values() for nid in doc["node_ids"]}
        if expected != vectors or expected != set(mapping.values()):
            raise ValueError("Source manifest/index/vector node sets disagree")
        if set(index.docstore.docs) != expected | set(manifest["documents"]):
            raise ValueError("Source manifest/docstore records disagree")


def update_index(*, kind: str, roots: list[Path], exclusions: list[str], index_dir: Path,
                 signature: dict, embed_model, prepare, batch_size: int,
                 max_files: int | None = None, read_document=None) -> dict:
    if kind not in {"docs", "code"} or not roots:
        raise ValueError("Invalid kind or empty sources")
    if batch_size < 1 or (max_files is not None and max_files < 1):
        raise ValueError("batch_size/max_files must be positive")
    directory = Path(index_dir)
    if (directory / MARKER).exists():
        raise RuntimeError(f"Index locked or unfinished write: {directory / MARKER}")
    # An unknown nonempty directory is not a new index. Check before mkdir/lock.
    existing = directory.exists() and any(directory.iterdir())
    if existing and not (directory / MANIFEST).is_file():
        raise ValueError("Legacy/unknown storage cannot be updated in sources mode; use a new index directory")
    directory.mkdir(parents=True, exist_ok=True)
    with IndexLock(directory) as lock:
        # Another writer may have finished between the initial check and lock.
        existing = any(p.name != MARKER for p in directory.iterdir())
        if existing and not (directory / MANIFEST).is_file():
            raise ValueError("Unknown/legacy storage; use a new directory")
        if existing:
            manifest = read_manifest(directory)
            if manifest["kind"] != kind or manifest["signature"] != signature:
                raise ValueError("Index kind/embedding/structural signature mismatch; use a new directory")
            index = load_stores(directory, embed_model)
            validate_stores(index, manifest)
        else:
            manifest = {"manifest_version": 1, "kind": kind, "signature": signature,
                        "sources": {}, "documents": {}}
            index = VectorStoreIndex(nodes=[], embed_model=embed_model)
        scan = scan_sources(roots, {".md"} if kind == "docs" else {".cs"}, exclusions,
                            manifest["sources"])
        manifest = copy.deepcopy(manifest)
        manifest["sources"] = scan.sources
        manifest["exclusions"] = list(exclusions)
        errors = list(scan.errors)
        if max_files is not None:
            errors.append("Limited scan (--max-files): prune disabled")
        stats = {"processed": 0, "skipped": 0, "deleted": 0, "retained_hidden": 0}

        def persist():
            # Keep the marker if ANY part of the multi-file write fails.
            lock.keep = True
            index.storage_context.persist(persist_dir=str(directory))
            with (directory / MANIFEST).open("w", encoding="utf-8") as stream:
                json.dump(manifest, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
            lock.keep = False

        items = sorted(scan.files.items())
        if max_files is not None:
            items = items[:max_files]
        for offset in range(0, len(items), batch_size):
            prepared = []
            for key, observation in items[offset:offset + batch_size]:
                doc_id = identity(f"doc:v1:{kind}:", key)
                old = manifest["documents"].get(doc_id)
                try:
                    if read_document:
                        doc = read_document(observation.path)
                    else:
                        with observation.path.open(encoding="utf-8-sig", errors="strict", newline=None) as stream:
                            doc = Document(text=stream.read())
                    doc.id_ = doc_id
                    doc.metadata = {"file_path": str(observation.path), "file_name": observation.path.name, "kind": kind}
                    content_hash = identity("text:v1:", doc.text)
                    owners = sorted(observation.owners | set(old["owners"] if old else []))
                    if old and old["hash"] == content_hash:
                        old["owners"] = owners
                        stats["skipped"] += 1
                        continue
                    # No persistent docstore/vector_store in this pipeline.
                    nodes = list(prepare(doc, embed_model)) if doc.text else []
                    for part, node in enumerate(nodes):
                        node.id_ = identity("node:v1:", f"{doc_id}:{node.metadata.get('section_ordinal', 0)}:{part}")
                        node.relationships[NodeRelationship.SOURCE] = doc.as_related_node_info()
                        if node.embedding is None:
                            raise ValueError("Preparation returned a node without embedding")
                    record = {"canonical": key, "display": str(observation.path), "owners": owners,
                              "hash": content_hash, "node_ids": [n.node_id for n in nodes]}
                    prepared.append((doc, nodes, record))
                except EmbeddingBudgetError:
                    # A deterministic model-budget failure cannot improve by
                    # continuing the corpus. No prepared document is replaced.
                    raise
                except Exception as exc:
                    for sid in observation.owners:
                        scan.sources[sid]["complete"] = False
                    errors.append(f"Read/preparation {observation.path}: {exc}")
            # An insertion failure aborts before persist; never save this context.
            for doc, nodes, record in prepared:
                delete_document(index, doc.id_)
                if nodes:
                    index.insert_nodes(nodes)
                index.docstore.add_documents([doc], allow_update=True)
                index.docstore.set_document_hash(doc.id_, record["hash"])
                manifest["documents"][doc.id_] = record
                stats["processed"] += 1
            if prepared:
                persist()

        observed = set(scan.files)
        for doc_id, record in list(manifest["documents"].items()):
            if record["canonical"] in observed:
                continue
            covered = all(
                scan.sources[sid].get("active") and scan.sources[sid].get("complete") and
                in_scope(record["canonical"], scan.sources[sid]["canonical"], exclusions)
                for sid in record["owners"]
            )
            if not covered:
                stats["retained_hidden"] += 1
            elif not errors:
                delete_document(index, doc_id)
                del manifest["documents"][doc_id]
                stats["deleted"] += 1
        persist()
        stats.update(complete=not errors, errors=errors, prune_skipped=bool(errors))
        for error in errors:
            print(f"ERROR: {error}")
        if errors:
            print("Prune skipped: incomplete update")
        if stats["retained_hidden"]:
            print(f"Retained {stats['retained_hidden']} hidden/inactive-owner documents; use a new directory for a clean corpus")
        return stats
