"""Offline, read-only before/after corpus audit; writes evidence only to --output.

Run: python tests/audit_ast_chunks.py CORPUS --budget 8000 --output DIR
No config, models, ingestion pipeline or persisted index is opened.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import socket
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ast/scripts"))

from llama_index.core.node_parser import CodeSplitter
from llama_index.core import SimpleDirectoryReader
from llama_index.core.schema import Document
from tree_sitter import Language, Parser
import tree_sitter_c_sharp
from source_spans import SourceSpanCodeSplitter


def category(text):
    # Exactly the stopped run auditor's categories, for comparable counts.
    text = text.strip()
    if text and not re.search(r"\w", text):
        return "punctuation_only"
    if text and all(re.fullmatch(r"using\s+[^;]+;", line.strip()) for line in text.splitlines() if line.strip()):
        return "imports_only"
    if re.fullmatch(r"namespace\s+[\w.]+\s*[;{]?", text):
        return "namespace_only"
    if len(text) < 350 and re.search(r"\b(class|struct|interface|enum)\s+\w+", text) and "{" not in text and "}" not in text:
        return "type_declaration_only"
    return "body_or_context"


def audit(corpus, output, budget):
    output.mkdir(parents=True, exist_ok=True)
    parser = Parser(Language(tree_sitter_c_sharp.language()))
    kwargs = dict(language="c_sharp", max_chars=budget, parser=parser, tokenizer=list)
    splitters = {"before": CodeSplitter(**kwargs), "after": SourceSpanCodeSplitter(**kwargs)}
    summary = {k: {"files": 0, "nodes": 0, "categories": Counter(), "size_bins": Counter(),
                   "violations": [], "files_with_orphans": 0, "max_chars": 0,
                   "duplicate_text_extras": 0, "chunks_per_file": Counter(),
                   "context_nodes": 0, "comments_only": 0} for k in splitters}
    examples = {}
    inventory = []
    with (output / "nodes.jsonl").open("w", encoding="utf-8") as evidence:
        for path in sorted(corpus.rglob("*.cs")):
            raw_before = path.read_bytes()
            # Use precisely the production reader (not Path.read_text, which
            # normalizes CRLF and changes both budgets and coordinates).
            text = SimpleDirectoryReader(input_files=[str(path)], errors="strict",
                                         raise_on_error=True).load_data()[0].text
            rel = path.relative_to(corpus).as_posix()
            raw_after = path.read_bytes()
            inventory.append({"path": rel, "sha256": hashlib.sha256(raw_after).hexdigest()})
            for mode, splitter in splitters.items():
                stats = summary[mode]
                stats["files"] += 1
                if raw_before != raw_after:
                    stats["violations"].append([rel, "source changed during read"])
                try:
                    chunks = splitter.split_text(text)
                    if mode == "after":
                        nodes = splitter([Document(text=text, id_="audit", metadata={"file_path": rel})])
                        assert [n.text for n in nodes] == chunks
                    else:
                        nodes = None
                    stats["chunks_per_file"][len(chunks)] += 1
                    end = 0
                    orphan = False
                    counts = Counter(chunks)
                    stats["duplicate_text_extras"] += sum(n - 1 for n in counts.values())
                    for i, chunk in enumerate(chunks):
                        start = end
                        while start < len(text) and text[start].isspace():
                            start += 1
                        stop = start + len(chunk)
                        if text[start:stop] != chunk:
                            stats["violations"].append([rel, i, "span/coverage mismatch"])
                        if nodes and (nodes[i].start_char_idx, nodes[i].end_char_idx) != (start, stop):
                            stats["violations"].append([rel, i, "node span mismatch"])
                        if len(chunk) > budget:
                            stats["violations"].append([rel, i, "budget", len(chunk)])
                        cat = category(chunk)
                        if not re.sub(r"/\*.*?\*/|//[^\n]*", "", chunk, flags=re.S).strip():
                            stats["comments_only"] += 1
                        if nodes and nodes[i].metadata.get("code_context"):
                            stats["context_nodes"] += 1
                        orphan |= cat != "body_or_context"
                        stats["categories"][cat] += 1
                        stats["nodes"] += 1
                        stats["max_chars"] = max(stats["max_chars"], len(chunk))
                        size_bin = next((f"<{b}" for b in (250, 1000, 4000, 8000) if len(chunk) < b), ">=8000")
                        stats["size_bins"][size_bin] += 1
                        record = dict(mode=mode, path=rel, ordinal=i, total=len(chunks),
                                      start=start, end=stop, chars=len(chunk), category=cat, text=chunk)
                        if nodes:
                            record["code_context"] = nodes[i].metadata.get("code_context")
                        evidence.write(json.dumps(record, ensure_ascii=False) + "\n")
                        if path.name in {"FightGroupSubjects.cs", "StageCameraSession.cs"}:
                            examples.setdefault(rel, {}).setdefault(mode, []).append(record)
                        end = stop
                    if text[end:].strip():
                        stats["violations"].append([rel, "unconsumed tail"])
                    stats["files_with_orphans"] += int(orphan)
                except Exception as exc:
                    stats["violations"].append([rel, type(exc).__name__, str(exc)])
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--budget", type=int, required=True)
    args = ap.parse_args()
    with patch.object(socket.socket, "connect", side_effect=AssertionError("Network forbidden")), \
         patch.object(socket.socket, "connect_ex", side_effect=AssertionError("Network forbidden")):
        summary = audit(args.corpus, args.output, args.budget)
        raise SystemExit(1 if any(s["violations"] for s in summary.values()) else 0)
