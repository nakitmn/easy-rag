"""Read-only full-corpus Markdown audit. Loads tokenizer JSON, never model weights.

Run with explicit roots, baseline evidence/splitter, tokenizer JSON and output dir.
No source size/count caps, embeddings, index writes, environment or network access.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import socket
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llama_index.core.schema import Document, MetadataMode, TextNode
from tokenizers import Tokenizer
from common.sources import canonical, identity, scan_sources
from docs.scripts.markdown_splitter import MarkdownSplitter, frontmatter_end, SPLITTER_POLICY


def sha(data):
    return hashlib.sha256(data).hexdigest()


def headings_only(raw):
    lines = [line for line in raw.splitlines() if line.strip()]
    i = 0
    while i < len(lines):
        if re.match(r"^ {0,3}#{1,6}(?:[ \t]|$)", lines[i]):
            i += 1
        elif i + 1 < len(lines) and re.fullmatch(r" {0,3}(?:=+|-+)[ \t]*", lines[i + 1]):
            i += 2
        else:
            return False
    return bool(lines)


def fences_with_body(text):
    result, current, offset = [], None, 0
    for line in text.splitlines(keepends=True):
        match = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)", line)
        if current:
            marker, a, content_start = current
            if re.fullmatch(r" {0,3}" + re.escape(marker[0]) + "{" + str(len(marker)) + r",}[ \t]*", line.rstrip("\r\n")):
                if text[content_start:offset].strip():
                    result.append((a, content_start, offset, offset + len(line)))
                current = None
        elif match and not (match[1][0] == "`" and "`" in match[2]):
            current = (match[1], offset, offset + len(line))
        offset += len(line)
    if current and text[current[2]:].strip():
        result.append((current[1], current[2], len(text), len(text)))
    return result


def tables(text):
    """Independent inventory: delimiter-validated, top-level pipe tables outside fences."""
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    def cells(line):
        if len(line) - len(line.lstrip(" ")) > 3:
            return []
        line = line.strip()
        parts = re.split(r"(?<!\\)\|", line)
        if len(parts) == 1:
            return []
        if not parts[0]:
            parts.pop(0)
        if not parts[-1]:
            parts.pop()
        return [p.strip() for p in parts]
    result, fence = [], None
    i = 0
    while i < len(lines):
        match = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)", lines[i])
        if fence:
            if re.fullmatch(r" {0,3}" + re.escape(fence[0]) + "{" + str(len(fence)) + r",}[ \t]*", lines[i].rstrip("\r\n")):
                fence = None
            i += 1
            continue
        if match:
            fence = match[1]
            i += 1
            continue
        if i + 1 < len(lines):
            h, d = cells(lines[i]), cells(lines[i + 1])
            if h and len(h) == len(d) and all(re.fullmatch(r":?-+:?", c) for c in d):
                j = i + 2
                while j < len(lines) and cells(lines[j]) and not re.match(r"^ {0,3}(?:#{1,6}\s|`{3,}|~{3,})", lines[j]):
                    j += 1
                result.append({"start": offsets[i], "header_end": offsets[i + 2], "end": offsets[j],
                               "columns": h, "schema": text[offsets[i]:offsets[i + 2]]})
                i = j
                continue
        i += 1
    return result


def summarize(text, nodes, expected_start, budget, tokenizer, token_limit, inventory, doc_id):
    errors, records, cursor = [], [], expected_start
    if not nodes and not text[expected_start:].strip():
        cursor = len(text)
    missing, front_nodes, legacy_missing = [], [], []
    whitespace, stranded, delimiters = [], [], []
    code = fences_with_body(text)
    counts = Counter()
    for i, n in enumerate(nodes):
        m = n.metadata
        a, b = m["char_start"], m["char_end"]
        end = len(n.text) - m["source_suffix_chars"]
        raw = n.text[m["source_prefix_chars"]:end]
        if a != cursor or raw != text[a:b] or b <= a:
            errors.append({"issue": "raw/span/order/duplication", "ordinal": i, "span": [a, b], "cursor": cursor})
        if m["line_start"] != text[:a].count("\n") + 1 or m["line_end"] != text[:b - 1].count("\n") + 1:
            errors.append({"issue": "line metadata", "ordinal": i})
        cursor = b
        context_chars = m.get("context_prefix_chars", len(n.text) - len(raw) - m["source_suffix_chars"])
        bounded_chars = len(n.text) - context_chars
        tokens = len(tokenizer.encode(n.get_content(metadata_mode=MetadataMode.EMBED)).ids)
        if bounded_chars > budget:
            errors.append({"issue": "char budget", "ordinal": i, "chars": bounded_chars})
        if tokens > token_limit:
            errors.append({"issue": "token budget", "ordinal": i, "tokens": tokens})
        if a < frontmatter_end(text):
            front_nodes.append(i)
        if not raw.strip():
            whitespace.append(i)
        if (headings_only(raw) and i + 1 < len(nodes) and m["heading_path"] and
                len(nodes[i + 1].metadata["heading_path"]) > len(m["heading_path"]) and
                nodes[i + 1].metadata["heading_path"][:len(m["heading_path"])] == m["heading_path"]):
            stranded.append(i)
        for fa, ca, cb, fb in code:
            if a < fb and b > fa and not text[max(a, ca):min(b, cb)].strip():
                other = text[a:min(b, fa)] + text[max(a, fb):b]
                if not other.strip() or headings_only(other):
                    delimiters.append(i)
                    break
        for span in m.get("leading_heading_spans", []):
            path = span["heading_path"]
            if (not a <= span["char_start"] < span["char_end"] <= b or
                    not headings_only(text[span["char_start"]:span["char_end"]]) or
                    not len(path) < len(m["heading_path"]) or m["heading_path"][:len(path)] != path):
                errors.append({"issue": "leading heading provenance", "ordinal": i, "span": span})
        for table in inventory:
            if a >= table["header_end"] and a < table["end"]:
                if table["schema"] not in n.text:
                    missing.append({"ordinal": i, "span": [a, b], "table_start": table["start"]})
        first = raw.splitlines()[0] if raw.splitlines() else ""
        previous = text[:a].splitlines()[-1] if a else ""
        if first.lstrip().startswith("|") and previous.lstrip().startswith("|") and not re.search(r"^\s*\|?\s*:?-{3,}", raw, re.M):
            # Original audit heuristic, now checking actual retrieval text too.
            if not any(t["schema"] in n.text for t in inventory if t["header_end"] <= a < t["end"]):
                legacy_missing.append(i)
        counts["under80" if len(raw.strip()) < 80 else "80to249" if len(raw) < 250 else
               "250to999" if len(raw) < 1000 else "1000to2999" if len(raw) < 3000 else "3000plus"] += 1
        records.append({"id": identity("node:v1:", f"{doc_id}:{m['section_ordinal']}:{i}"),
                        "metadata": m, "raw": raw, "retrieval": n.text, "embedding_tokens": tokens,
                        "bounded_chars": bounded_chars, "source_excerpt": text[max(0, a - 150):min(len(text), b + 150)]})
    if cursor != len(text):
        errors.append({"issue": "uncovered body tail", "cursor": cursor, "length": len(text)})
    return {"nodes": len(nodes), "distribution": dict(counts), "violations": errors,
            "frontmatter_retrieval_nodes": front_nodes, "missing_schema": missing,
            "legacy_missing_schema": legacy_missing, "whitespace_only_nodes": whitespace,
            "stranded_parent_nodes": stranded, "delimiter_only_split_nodes": delimiters, "chunks": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, action="append", required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--baseline-splitter", type=Path, required=True)
    parser.add_argument("--tokenizer-json", type=Path, required=True)
    parser.add_argument("--max-chars", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate-before", type=Path, help="Frozen previous candidate audit.json, distinct from HEAD baseline")
    args = parser.parse_args()
    socket.socket.connect = lambda *a, **k: (_ for _ in ()).throw(AssertionError("audit network forbidden"))
    tokenizer = Tokenizer.from_file(str(args.tokenizer_json))
    tokenizer.no_truncation()
    spec = importlib.util.spec_from_file_location("baseline_markdown", args.baseline_splitter)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    manifest = json.loads((args.evidence / "full-ingestion-manifest.json").read_text(encoding="utf-8-sig"))
    prior = None
    if args.candidate_before:
        frozen = json.loads(args.candidate_before.read_text(encoding="utf-8"))
        prior = {canonical(Path(f["path"])): f for f in frozen["files"]}
    expected = {f["canonical"]: f for f in manifest["files"] if f["kind"] == "docs"}
    # Match the audited scanner's explicit exclusions, not a new cap or limit.
    exclusions = manifest["scans"]["docs"]["exclusions"]
    scan = scan_sources(args.root, {".md"}, exclusions)
    report = {"policy": SPLITTER_POLICY, "budget_chars": args.max_chars, "budget_tokens": args.max_tokens,
              "tokenizer_json_sha256": sha(args.tokenizer_json.read_bytes()), "roots": [str(r) for r in args.root],
              "errors": list(scan.errors), "files": []}
    if set(expected) != set(scan.files):
        report["errors"].append({"inventory_mismatch": sorted(set(expected) ^ set(scan.files))})
    totals = {phase: Counter() for phase in (("before", "candidate_before", "after") if prior else ("before", "after"))}
    distributions = {phase: Counter() for phase in totals}
    for key, obs in sorted(scan.files.items()):
        raw_bytes = obs.path.read_bytes()
        with obs.path.open(encoding="utf-8-sig", errors="strict", newline=None) as stream:
            text = stream.read()
        if key not in expected or sha(raw_bytes) != expected[key]["raw_sha256"]:
            report["errors"].append({"source_drift": str(obs.path)})
        did = identity("doc:v1:docs:", canonical(obs.path))
        doc = Document(text=text, id_=did, metadata={"file_path": str(obs.path), "file_name": obs.path.name, "kind": "docs"})
        inventory = tables(text)
        row = {"path": str(obs.path), "raw_sha256": sha(raw_bytes), "chars": len(text),
               "frontmatter_end": frontmatter_end(text), "tables": inventory}
        versions = [("before", baseline.MarkdownSplitter, 0)]
        if prior:
            versions.append(("candidate_before", None, frontmatter_end(text)))
        versions.append(("after", MarkdownSplitter, frontmatter_end(text)))
        for phase, splitter, begin in versions:
            try:
                if splitter:
                    nodes = splitter(max_chars=args.max_chars)([doc])
                else:
                    if prior[key]["raw_sha256"] != sha(raw_bytes):
                        raise ValueError("frozen candidate source drift")
                    nodes = []
                    for record in prior[key]["after"]["chunks"]:
                        m = record["metadata"]
                        service = [k for k in m if k not in {"kind", "file_path", "heading_path", "file_name"}]
                        nodes.append(TextNode(text=record["retrieval"], metadata=m, excluded_embed_metadata_keys=service))
                result = summarize(text, nodes, begin, args.max_chars, tokenizer, args.max_tokens, inventory, did)
                if phase == "before" and len(nodes) != expected[key]["node_count"]:
                    report["errors"].append({"baseline_node_count_drift": str(obs.path)})
                if phase == "before":
                    for n, prior_chunk in zip(nodes, expected[key]["chunks"]):
                        if sha(n.text.encode()) != prior_chunk["text_sha256"]:
                            report["errors"].append({"baseline_text_drift": str(obs.path), "ordinal": prior_chunk["ordinal"]})
                elif any(n.metadata["body_start"] != begin for n in nodes):
                    report["errors"].append({"body_metadata": str(obs.path)})
                for metric in ("violations", "frontmatter_retrieval_nodes", "missing_schema", "legacy_missing_schema",
                               "whitespace_only_nodes", "stranded_parent_nodes", "delimiter_only_split_nodes"):
                    totals[phase][metric] += len(result[metric])
                totals[phase]["nodes"] += len(nodes)
                totals[phase]["max_bounded_chars"] = max([totals[phase]["max_bounded_chars"], *(n["bounded_chars"] for n in result["chunks"])])
                totals[phase]["max_embedding_tokens"] = max([totals[phase]["max_embedding_tokens"], *(n["embedding_tokens"] for n in result["chunks"])])
                distributions[phase].update(result["distribution"])
                row[phase] = result
            except Exception as exc:
                report["errors"].append({"path": str(obs.path), "phase": phase, "error": str(exc)})
        report["files"].append(row)
        if sha(obs.path.read_bytes()) != sha(raw_bytes):
            report["errors"].append({"source_changed_during_audit": str(obs.path)})
    report["totals"] = {p: dict(v, distribution=dict(distributions[p])) for p, v in totals.items()}
    report["file_count"] = len(report["files"])
    report["frontmatter_files"] = sum(bool(f["frontmatter_end"]) for f in report["files"])
    report["table_count"] = sum(len(f["tables"]) for f in report["files"])
    report["pass"] = not report["errors"] and all(not totals["after"][k] for k in
            ("violations", "frontmatter_retrieval_nodes", "missing_schema", "legacy_missing_schema",
             "whitespace_only_nodes", "stranded_parent_nodes", "delimiter_only_split_nodes"))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {k: v for k, v in report.items() if k != "files"}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
