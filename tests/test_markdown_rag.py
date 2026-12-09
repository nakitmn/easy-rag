"""Offline acceptance: temporary corpora, deterministic embeddings, no models/network."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import runpy
import socket
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
TEMP_BASE = Path(tempfile.gettempdir())
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ast/scripts"))
from llama_index.core import StorageContext
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.schema import Document
from llama_index.core.bridge.pydantic import PrivateAttr
from common import config, indexing, search, sources
from docs.scripts.markdown_splitter import MarkdownSplitter
from docs.scripts.build_index import build_index as build_docs


def module(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


code = module("test_code_build", "ast/scripts/build_index.py")
legacy_query = module("test_code_query", "ast/scripts/query.py")
query = module("test_root_query", "query.py")


class CountingEmbedding(BaseEmbedding):
    _calls: int = PrivateAttr(default=0)
    _fail: bool = PrivateAttr(default=False)

    def _get_text_embedding(self, text):
        self._calls += 1
        if self._fail:
            raise RuntimeError("embedding preparation failure")
        return [float("auth" in text.lower()), float("cache" in text.lower()), 0.1]

    def _get_query_embedding(self, query):
        return self._get_text_embedding(query)

    async def _aget_query_embedding(self, query):
        return self._get_query_embedding(query)


ENV = {
    "RAG_EMBED_MODEL": "test-counting", "RAG_EMBED_DEVICE": "cpu",
    "RAG_EMBED_DTYPE": "float32", "RAG_EMBED_MAX_LENGTH": "1000", "RAG_EMBED_BATCH_SIZE": "2",
    "RAG_NUM_WORKERS": "1", "RAG_MAX_FILES": "", "RAG_CHUNK_MAX_CHARS": "100",
    "RAG_NUM_KEYWORDS": "2", "RAG_BATCH_SIZE": "2", "RAG_TOP_K": "2", "RAG_SOURCE_MAX_CHARS": "3000",
    "RAG_DOCS_CHUNK_MAX_CHARS": "80", "RAG_DOCS_BATCH_SIZE": "2",
    "RAG_CODE_EXCLUDE_NAMES": '[".*","bin","obj"]', "RAG_DOCS_EXCLUDE_NAMES": '[".*","bin","obj"]',
}


class OfflineCase(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(os.environ, ENV, clear=True))
        # Windows asyncio creates a private loopback wakeup socketpair. Permit
        # only this stdlib primitive; all application network remains forbidden.
        real_pair, real_connect = socket.socketpair, socket.socket.connect
        pairing = threading.local()
        def socketpair(*args, **kwargs):
            pairing.active = True
            try:
                return real_pair(*args, **kwargs)
            finally:
                pairing.active = False
        def connect(sock, address):
            if getattr(pairing, "active", False) and address[0] == "127.0.0.1":
                return real_connect(sock, address)
            raise AssertionError("Real network forbidden")
        self.stack.enter_context(patch("socket.socketpair", socketpair))
        self.stack.enter_context(patch("socket.socket.connect", connect))
        for target in ("socket.socket.connect_ex",
                       "common.embedding.build_embed_model", "common.search.build_embed_model",
                       "docs.scripts.build_index.build_embed_model", "test_code_build.build_enrichment_llm",
                       "test_code_build._ensure_enrichment_llm_alive", "test_root_query.build_query_llm"):
            self.stack.enter_context(patch(target, side_effect=AssertionError("Real network/model/LLM factory forbidden")))
        self.stack.enter_context(patch("test_code_build.build_embed_model", side_effect=AssertionError("Real embedding forbidden")))
        self.tmp = Path(self.stack.enter_context(tempfile.TemporaryDirectory(dir=TEMP_BASE)))
        self.root = self.tmp / "docs"
        self.root.mkdir()
        self.idx = self.tmp / "docs-index"
        self.embed = CountingEmbedding(model_name="test-counting")
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.stack.enter_context(contextlib.redirect_stderr(io.StringIO()))

    def write(self, name="README.md", text="# Auth\nAuthentication token rules.\n"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def build(self, roots=None, exclusions=None, **kw):
        return build_docs(roots or [self.root], self.idx,
                          exclusions=[] if exclusions is None else exclusions,
                          embed_model=self.embed, **kw)

    def manifest(self, directory=None):
        return indexing.read_manifest(directory or self.idx)

    def load(self, directory=None, kind="docs"):
        return search.load_index(directory or self.idx, self.embed, expected_kind=kind)

    def snapshot(self, directory=None):
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (directory or self.idx).iterdir() if p.is_file()}

    def assert_nodes(self, expected, directory=None):
        index = self.load(directory)
        sc = index.storage_context
        self.assertEqual(set(index.index_struct.nodes_dict), set(expected))
        data = sc.vector_store.to_dict()["embedding_dict"]
        self.assertEqual(set(data), set(expected))
        actual = set(sc.docstore.docs) - set(self.manifest(directory)["documents"])
        self.assertEqual(actual, set(expected))


class SplitterTests(OfflineCase):
    def test_headings_fences_long_lines_and_exact_spans(self):
        text = ("intro\n# Auth\none\n## Repeat\n```csharp\n# not heading\n" + "x" * 240 +
                "\n````\n## Repeat\n~~~text\n## still code\n~~~\nTitle\n=====\n" +
                "z" * 200 + "\n```unclosed\n# code at EOF")
        nodes = MarkdownSplitter(max_chars=45)([Document(text=text, metadata={"file_path": "README.md"})])
        reconstructed = ""
        for node in nodes:
            m = node.metadata
            a, b = m["char_start"], m["char_end"]
            self.assertEqual(len(reconstructed), a)
            suffix = m["source_suffix_chars"]
            raw = node.text[m["source_prefix_chars"]:len(node.text) - suffix if suffix else None]
            self.assertEqual(raw, text[a:b])
            self.assertLessEqual(len(raw), 45)
            self.assertEqual(m["line_start"], text[:a].count("\n") + 1)
            reconstructed += raw
        self.assertEqual(reconstructed, text)
        paths = {tuple(n.metadata["heading_path"]) for n in nodes}
        self.assertEqual(paths, {(), ("Auth",), ("Auth", "Repeat"), ("Title",)})
        repeated = {n.metadata["section_ordinal"] for n in nodes if n.metadata["heading_path"] == ["Auth", "Repeat"]}
        self.assertEqual(len(repeated), 2)
        self.assertTrue(any(n.metadata["fence_continuation"] for n in nodes))
        self.assertTrue(nodes[-1].metadata["fence_synthetic_close"])

    def test_short_fence_not_split_and_empty(self):
        text = "# Auth\n\n~~~cs\n# protected\n~~~\n"
        nodes = MarkdownSplitter(max_chars=100)([Document(text=text)])
        self.assertEqual(len(nodes), 1)
        self.assertIn("~~~cs\n# protected\n~~~", nodes[0].text)
        self.assertEqual(MarkdownSplitter(max_chars=10)([Document(text="")]), [])


class SourcesAndUpdatesTests(OfflineCase):
    def test_canonical_file_collision_aborts_before_any_upsert(self):
        old = self.write("second.md", "previous indexed version")
        unrelated = self.write("unrelated.md", "old unrelated version")
        real_canonical, real_scandir = sources.canonical, os.scandir
        names = {"first.md", "second.md", "third.md"}

        def colliding(path):
            path = Path(path)
            if path.parent == self.root and path.name in names:
                return real_canonical(self.root / "same.md")
            return real_canonical(path)

        with patch("common.sources.canonical", side_effect=colliding):
            self.build()
            before, calls = self.snapshot(), self.embed._calls
            self.write("first.md", "conflicting new file")
            self.write("third.md", "third conflicting file")
            old.write_text("changed second physical file", encoding="utf-8")
            unrelated.write_text("new unrelated version", encoding="utf-8")
            for order in (("first.md", "second.md", "third.md"),
                          ("second.md", "first.md", "third.md")):
                with self.subTest(order=order):
                    @contextlib.contextmanager
                    def ordered_scan(path):
                        with real_scandir(path) as entries:
                            entries = list(entries)
                            if Path(path) == self.root:
                                priority = {name: i for i, name in enumerate(("unrelated.md", *order))}
                                entries.sort(key=lambda e: priority[e.name])
                            yield iter(entries)

                    with patch("common.sources.os.scandir", side_effect=ordered_scan):
                        with self.assertRaisesRegex(ValueError, "Canonical file collision"):
                            self.build([self.root, self.root])
                    self.assertEqual(self.snapshot(), before)
                    self.assertEqual(self.embed._calls, calls)
                    texts = [d.text for d in self.load().docstore.docs.values() if isinstance(d, Document)]
                    self.assertIn("previous indexed version", texts)
                    self.assertIn("old unrelated version", texts)

    def test_canonical_root_collision_aborts_accumulated_observations(self):
        roots = [self.root / name for name in ("first", "second", "third")]
        for root in roots:
            root.mkdir()
            (root / "auth.md").write_text("previous indexed version" if root == roots[1]
                                        else "conflicting " + root.name, encoding="utf-8")
        real_canonical = sources.canonical

        def colliding(path):
            path = Path(path)
            for root in roots:
                if path == root or root in path.parents:
                    return real_canonical(roots[1] / path.relative_to(root))
            return real_canonical(path)

        with patch("common.sources.canonical", side_effect=colliding):
            self.build([roots[1]])
            before, calls = self.snapshot(), self.embed._calls
            (roots[1] / "auth.md").write_text("changed old physical file", encoding="utf-8")
            for order in ((roots[0], roots[1], roots[2], roots[0]),
                          (roots[1], roots[0], roots[2], roots[1])):
                with self.subTest(order=order):
                    with self.assertRaisesRegex(ValueError, "Canonical root collision"):
                        self.build(list(order))
                    self.assertEqual(self.snapshot(), before)
                    self.assertEqual(self.embed._calls, calls)
                    texts = [d.text for d in self.load().docstore.docs.values() if isinstance(d, Document)]
                    self.assertEqual(texts, ["previous indexed version"])

    def test_overlap_external_aliases_and_noop_owners(self):
        path = self.write("nested/A.MD")
        outside = self.tmp / "external"
        outside.mkdir()
        (outside / "README.md").write_text("# Cache\ncache docs", encoding="utf-8")
        stats = self.build([self.root, self.root / ".", outside])
        self.assertEqual(stats["processed"], 2)
        calls = self.embed._calls
        path.touch()
        self.build([self.root / "nested", outside, self.root])
        self.assertEqual(self.embed._calls, calls)
        records = self.manifest()["documents"]
        self.assertEqual(len(records), 2)
        owned = next(r for r in records.values() if r["display"] == str(path.resolve()))
        self.assertEqual(len(owned["owners"]), 2)
        self.assert_nodes([n for r in records.values() for n in r["node_ids"]])
        if os.name == "nt":
            self.build([Path(str(self.root).upper().replace("\\", "/")), outside, self.root / "nested"])
            self.assertEqual(self.embed._calls, calls)

    def test_incremental_shorten_empty_delete_rename(self):
        path = self.write(text="# Auth\n" + "long auth\n" * 80)
        self.build()
        first = set(next(iter(self.manifest()["documents"].values()))["node_ids"])
        calls = self.embed._calls
        self.assertEqual(self.build()["skipped"], 1)
        self.assertEqual(self.embed._calls, calls)
        path.write_text("# Auth\nshort", encoding="utf-8")
        self.assertEqual(self.build()["processed"], 1)
        record = next(iter(self.manifest()["documents"].values()))
        self.assertLess(len(record["node_ids"]), len(first))
        self.assert_nodes(record["node_ids"])
        path.write_text("", encoding="utf-8")
        self.build()
        self.assert_nodes([])
        self.assertEqual(len(self.manifest()["documents"]), 1)
        path.write_text("auth", encoding="utf-8")
        self.build()
        path.rename(self.root / "renamed.md")
        self.assertEqual(self.build()["deleted"], 1)
        (self.root / "renamed.md").unlink()
        self.assertEqual(self.build()["deleted"], 1)
        self.assertEqual(self.manifest()["documents"], {})
        self.assert_nodes([])

    def test_removed_source_and_changed_exclusions_preserve_hidden(self):
        self.write("nested/auth.md")
        self.write("bin/ignored.md")
        outside = self.tmp / "external"
        outside.mkdir()
        (outside / "note.md").write_text("note", encoding="utf-8")
        self.build([self.root, self.root / "nested", outside], exclusions=["bin"])
        self.assertEqual(len(self.manifest()["documents"]), 2)
        stats = self.build([self.root], exclusions=["bin", "nested"])
        self.assertEqual(stats["retained_hidden"], 2)
        self.assertEqual(len(self.manifest()["documents"]), 2)
        stats = self.build([self.root], exclusions=[])
        self.assertEqual(stats["processed"], 1)
        self.assertEqual(len(self.manifest()["documents"]), 3)

    def test_prepare_failure_retains_old_and_blocks_all_prune(self):
        changed = self.write("changed.md")
        gone = self.write("gone.md")
        self.build()
        before = self.snapshot()
        changed.write_text("new auth text", encoding="utf-8")
        gone.unlink()
        self.embed._fail = True
        stats = self.build()
        self.assertFalse(stats["complete"])
        self.assertEqual(len(self.manifest()["documents"]), 2)
        self.assertEqual(before["docstore.json"], self.snapshot()["docstore.json"])
        self.assertIn("Authentication", str(self.load().docstore.docs))

    def test_read_decode_failure_missing_root_and_max_files(self):
        bad = self.write("bad.md")
        gone = self.write("gone.md")
        self.build()
        gone.unlink()
        bad.write_bytes(b"\xff\xfe")
        self.assertFalse(self.build()["complete"])
        self.assertEqual(len(self.manifest()["documents"]), 2)
        bad.write_text("auth", encoding="utf-8")
        self.assertFalse(self.build(max_files=1)["complete"])
        moved = self.root.with_name("moved")
        self.root.rename(moved)
        self.assertFalse(self.build()["complete"])
        self.assertEqual(len(self.manifest()["documents"]), 2)

    def test_scandir_failure_parent_child_both_directions(self):
        self.write("child/auth.md")
        gone = self.write("gone.md")
        roots = [self.root, self.root / "child"]
        self.build(roots)
        gone.unlink()
        real_scan = os.scandir
        for fail in roots:
            with self.subTest(fail=fail):
                def scan(path):
                    if Path(path) == fail:
                        raise PermissionError("injected walk denial")
                    return real_scan(path)
                with patch("common.sources.os.scandir", side_effect=scan):
                    stats = self.build(roots)
                self.assertFalse(stats["complete"])
                self.assertEqual(len(self.manifest()["documents"]), 2)

    def test_persist_failure_leaves_marker_and_read_fails(self):
        self.write()
        self.build()
        self.write(text="new auth")
        with patch.object(StorageContext, "persist", side_effect=OSError("disk failure")):
            with self.assertRaises(OSError):
                self.build()
        self.assertTrue((self.idx / indexing.MARKER).exists())
        with self.assertRaisesRegex(RuntimeError, "unfinished"):
            self.load()

    def test_insertion_failure_never_persists_mutated_context(self):
        self.write()
        self.build()
        before = self.snapshot()
        self.write(text="new auth")
        from llama_index.core import VectorStoreIndex
        with patch.object(VectorStoreIndex, "insert_nodes", side_effect=RuntimeError("insert failed")):
            with self.assertRaises(RuntimeError):
                self.build()
        self.assertEqual(before, self.snapshot())

    def test_lock_excludes_reader_and_never_removes_another_operation(self):
        self.write()
        self.build()
        with indexing.IndexLock(self.idx):
            with self.assertRaises(RuntimeError):
                self.load()
        with self.assertRaisesRegex(RuntimeError, "ownership"):
            with indexing.IndexLock(self.idx) as lock:
                lock.path.write_text("other operation", encoding="utf-8")
        self.assertEqual((self.idx / indexing.MARKER).read_text(encoding="utf-8"), "other operation")

    def test_kind_signature_unknown_storage_guards(self):
        self.write()
        self.build()
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "mismatch"):
            code.build_sources_index([self.root], self.idx, exclusions=[], enrich=False, embed_model=self.embed)
        with patch.dict(os.environ, {"RAG_DOCS_CHUNK_MAX_CHARS": "99"}):
            with self.assertRaisesRegex(ValueError, "signature mismatch"):
                self.build()
        with self.assertRaisesRegex(ValueError, "Sources index"):
            code.build_index(self.root, self.idx, enrich=False, reset=True)
        self.assertEqual(before, self.snapshot())
        unknown = self.tmp / "unknown"
        unknown.mkdir()
        (unknown / "docstore.json").write_text("broken", encoding="utf-8")
        with self.assertRaises(ValueError):
            build_docs([self.root], unknown, exclusions=[], embed_model=self.embed)

    def test_scandir_iterator_stat_and_read_failures_allow_positive_updates(self):
        gone = self.write("gone.md")
        stable = self.write("stable.md")
        self.build()
        gone.unlink()
        real_scan = os.scandir

        class BadIterator:
            def __enter__(self):
                self.scan = real_scan(stable.parent)
                self.it = iter(self.scan)
                return self
            def __exit__(self, *exc):
                self.scan.close()
            def __iter__(self):
                return self
            def __next__(self):
                if getattr(self, "yielded", False):
                    raise OSError("iterator stopped midway")
                self.yielded = True
                return next(self.it)

        with patch("common.sources.os.scandir", side_effect=lambda p: BadIterator() if Path(p) == self.root else real_scan(p)):
            self.assertFalse(self.build()["complete"])
        self.assertIn(sources.identity("doc:v1:docs:", sources.canonical(gone.resolve())), self.manifest()["documents"])
        # A stat failure is independent of root scanning success.
        class Entry:
            name, path = stable.name, str(stable)
            def is_symlink(self):
                return False
            def stat(self, **kw):
                raise PermissionError("stat denied")
        with patch("common.sources.os.scandir", side_effect=lambda p: contextlib.nullcontext(iter([Entry()])) if Path(p) == self.root else real_scan(p)):
            self.assertFalse(self.build()["complete"])
        self.write("new.md", "new auth")
        real_open = Path.open
        def guarded_open(path, *a, **kw):
            if path == stable:
                raise PermissionError("read denied")
            return real_open(path, *a, **kw)
        with patch.object(Path, "open", guarded_open):
            stats = self.build()
        self.assertFalse(stats["complete"])
        self.assertEqual(stats["processed"], 1)
        self.assertEqual(len(self.manifest()["documents"]), 3)

    def test_no_prune_when_saved_owner_removed_even_if_other_owner_succeeds(self):
        file = self.write("child/auth.md")
        self.build([self.root, self.root / "child"])
        file.unlink()
        stats = self.build([self.root])
        self.assertTrue(stats["complete"])
        self.assertEqual(stats["deleted"], 0)
        self.assertEqual(stats["retained_hidden"], 1)
        self.assertEqual(self.build([self.root, self.root / "child"])["deleted"], 1)

    def test_empty_root_and_manifest_corruption_are_distinct(self):
        self.assertTrue(self.build()["complete"])
        self.assertEqual(self.manifest()["documents"], {})
        (self.idx / indexing.MANIFEST).write_text("{}", encoding="utf-8")
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.build()
        self.assertEqual(before, self.snapshot())

    def test_nested_link_disables_prune_and_explicit_root_still_works(self):
        path = self.write("child/auth.md")
        gone = self.write("gone.md")
        self.build()
        gone.unlink()
        original = Path.is_junction
        def junction(p):
            return p == path.parent or original(p)
        with patch.object(Path, "is_junction", junction):
            stats = self.build([self.root, path.parent])
        self.assertFalse(stats["complete"])
        self.assertEqual(len(self.manifest()["documents"]), 2)
        self.assertTrue(any("Nested link" in e for e in stats["errors"]))

    def test_normalization_bom_crlf_and_exclusion_case(self):
        file = self.write()
        file.write_bytes(b"\xef\xbb\xbf# Auth\r\ntext\r\n")
        self.write("OBJ/ignored.md")
        self.build(exclusions=["obj"])
        if os.name == "nt":
            self.assertEqual(len(self.manifest()["documents"]), 1)
        calls = self.embed._calls
        file.write_bytes(b"# Auth\ntext\n")
        self.assertEqual(self.build(exclusions=["obj"])["processed"], 0)
        self.assertEqual(calls, self.embed._calls)


class CodeAndQueryTests(OfflineCase):
    def setUp(self):
        super().setUp()
        self.csroot = self.tmp / "code"
        self.csroot.mkdir()
        self.cs = self.csroot / "Auth.cs"
        self.cs.write_text("class Auth { public bool CheckToken(string token) { return token != null; } }", encoding="utf-8")
        self.csidx = self.tmp / "code-index"

    def build_code(self):
        return code.build_sources_index([self.csroot], self.csidx, exclusions=[],
                                        enrich=False, embed_model=self.embed)

    def build_both(self):
        self.write(text="# Auth\nAuthentication checks bearer tokens before login.\n")
        self.build()
        self.build_code()

    def test_updates_independent_and_code_incremental_empty_delete(self):
        self.build_both()
        docs_before = self.snapshot()
        self.cs.write_text("class Auth {}", encoding="utf-8")
        self.assertEqual(self.build_code()["processed"], 1)
        self.assertEqual(docs_before, self.snapshot())
        calls = self.embed._calls
        self.assertEqual(self.build_code()["skipped"], 1)
        self.assertEqual(calls, self.embed._calls)
        code_before = self.snapshot(self.csidx)
        self.write(text="# Auth\nnew auth docs")
        self.build()
        self.assertEqual(code_before, self.snapshot(self.csidx))
        self.cs.write_text("", encoding="utf-8")
        self.build_code()
        self.assertEqual(self.load(self.csidx, "code").index_struct.nodes_dict, {})
        self.cs.unlink()
        self.assertEqual(self.build_code()["deleted"], 1)

    def test_code_enrichment_noop_does_not_create_llm_or_split(self):
        # Prepare with plain path, then use an equivalent enriched profile fixture
        # to establish that no-op never enters factories/splitter/extractors.
        self.build_code()
        manifest = self.manifest(self.csidx)
        manifest["signature"]["enrich"] = True
        (self.csidx / indexing.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
        with patch.object(code, "_build_splitter", side_effect=AssertionError("split forbidden")):
            stats = code.build_sources_index([self.csroot], self.csidx, exclusions=[],
                                            enrich=True, embed_model=self.embed)
        self.assertEqual(stats["skipped"], 1)

    def test_enrichment_setup_outage_is_cached_and_preserves_old_data(self):
        files = [self.cs]
        for i in range(11):
            path = self.csroot / f"Auth{i}.cs"
            path.write_text(f"class Auth{i} {{}}", encoding="utf-8")
            files.append(path)
        gone = self.csroot / "Gone.cs"
        gone.write_text("class Gone {}", encoding="utf-8")

        def build():
            return code.build_sources_index([self.csroot], self.csidx, exclusions=[],
                                            enrich=True, embed_model=self.embed)

        with patch.object(code, "build_enrichment_llm", return_value=object()) as factory, \
                patch.object(code, "_ensure_enrichment_llm_alive") as preflight, \
                patch.object(code, "_build_extractors", return_value=()):
            self.assertEqual(build()["processed"], 13)
            factory.reset_mock()
            preflight.reset_mock()
            self.assertEqual(build()["skipped"], 13)
            factory.assert_not_called()
            preflight.assert_not_called()

        before, calls = self.snapshot(self.csidx), self.embed._calls
        for i, path in enumerate(files):
            path.write_text(f"class Changed{i} {{}}", encoding="utf-8")
        gone.unlink()
        with patch.object(code, "build_enrichment_llm", return_value=object()) as factory, \
                patch.object(code, "_ensure_enrichment_llm_alive",
                             side_effect=code.LLMConfigError("injected endpoint unavailable")) as preflight:
            stats = build()
        factory.assert_called_once()
        preflight.assert_called_once()
        self.assertFalse(stats["complete"])
        self.assertTrue(stats["prune_skipped"])
        self.assertEqual(stats["processed"], 0)
        self.assertEqual(stats["deleted"], 0)
        self.assertEqual(len(stats["errors"]), 12)
        self.assertTrue(all("injected endpoint unavailable" in err for err in stats["errors"]))
        self.assertEqual(self.embed._calls, calls)
        after = self.snapshot(self.csidx)
        for name in before.keys() - {indexing.MANIFEST}:
            self.assertEqual(after[name], before[name], name)
        index = self.load(self.csidx, "code")
        self.assertEqual(len(self.manifest(self.csidx)["documents"]), 13)
        texts = [d.text for d in index.docstore.docs.values() if isinstance(d, Document)]
        self.assertIn("class Gone {}", texts)
        self.assertFalse(any("Changed" in text for text in texts))
        # A later run retries common setup once and can publish the replacements.
        with patch.object(code, "build_enrichment_llm", return_value=object()) as factory, \
                patch.object(code, "_ensure_enrichment_llm_alive") as preflight, \
                patch.object(code, "_build_extractors", return_value=()):
            recovered = build()
        factory.assert_called_once()
        preflight.assert_called_once()
        self.assertTrue(recovered["complete"])
        self.assertEqual(recovered["processed"], 12)
        self.assertEqual(recovered["deleted"], 1)

    def test_auth_query_docs_first_numbered_raw_and_analyze_stub(self):
        self.build_both()
        chunks, errors = search.combined_retrieve("auth", {"code": self.csidx, "docs": self.idx}, 2, embed_model=self.embed)
        self.assertEqual(errors, [])
        self.assertEqual([n.metadata["kind"] for n in chunks], ["docs", "code"])
        self.assertIn("Authentication", chunks[0].text)
        self.assertIn("CheckToken", chunks[1].text)
        out = io.StringIO()
        argv = ["--docs-index-dir", str(self.idx), "--code-index-dir", str(self.csidx), "auth"]
        with patch("common.search.build_embed_model", return_value=self.embed) as factory, contextlib.redirect_stdout(out):
            self.assertEqual(query.main(argv), 0)
            factory.assert_called_once()
        material = out.getvalue()
        self.assertLess(material.index("[1] docs"), material.index("[2] code"))
        self.assertIn("README.md", material)
        self.assertIn("Auth.cs", material)
        self.assertIn("Раздел: Auth", material)
        class ChatStub:
            def chat(self, messages):
                self.messages = messages
                return SimpleNamespace(message=SimpleNamespace(content="Auth answer [1] [2]"))
        chat = ChatStub()
        out = io.StringIO()
        with patch("common.search.build_embed_model", return_value=self.embed), patch.object(query, "build_query_llm", return_value=chat), contextlib.redirect_stdout(out):
            self.assertEqual(query.main(argv + ["--analyze"]), 0)
        self.assertIn("Auth answer [1] [2]", out.getvalue())
        self.assertIn("[2] code", chat.messages[1].content)
        self.assertIn("[1] docs", chat.messages[1].content)
        with patch.dict(os.environ, {"RAG_SOURCE_MAX_CHARS": "8"}):
            self.assertIn("обрезано", search.build_context(chunks))

    def test_analysis_failure_leaves_raw_material(self):
        self.build_both()
        out = io.StringIO()
        with patch("common.search.build_embed_model", return_value=self.embed), patch.object(query, "build_query_llm", side_effect=RuntimeError("LLM offline")), contextlib.redirect_stdout(out):
            self.assertEqual(query.main(["--docs-index-dir", str(self.idx), "auth", "--analyze"]), 1)
        self.assertIn("Authentication", out.getvalue())

    def test_missing_corrupt_locked_unreadable_mismatch_each_side(self):
        self.build_both()
        for kind, directory in (("docs", self.idx), ("code", self.csidx)):
            with self.subTest(kind=kind):
                dirs = {"docs": self.idx, "code": self.csidx}
                dirs[kind] = self.tmp / "absent"
                found, errors = search.combined_retrieve("auth", dirs, 2, embed_model=self.embed)
                self.assertEqual(len(found), 1)
                self.assertIn(kind, errors[0])
                store = directory / "index_store.json"
                original = store.read_bytes()
                store.write_text("not JSON", encoding="utf-8")
                found, errors = search.combined_retrieve("auth", {"docs": self.idx, "code": self.csidx}, 2, embed_model=self.embed)
                self.assertEqual(len(found), 1)
                self.assertEqual(len(errors), 1)
                store.write_bytes(original)
                marker = directory / indexing.MARKER
                marker.write_text("crashed", encoding="utf-8")
                found, errors = search.combined_retrieve("auth", {"docs": self.idx, "code": self.csidx}, 2, embed_model=self.embed)
                self.assertEqual(len(found), 1)
                self.assertIn("unfinished", errors[0])
                marker.unlink()
                real_load = search.load_stores
                def denied(path, model):
                    if path == directory:
                        raise PermissionError("unreadable index")
                    return real_load(path, model)
                with patch("common.search.load_stores", side_effect=denied):
                    found, errors = search.combined_retrieve("auth", {"docs": self.idx, "code": self.csidx}, 2, embed_model=self.embed)
                self.assertEqual(len(found), 1)
                manifest = directory / indexing.MANIFEST
                original = manifest.read_bytes()
                data = self.manifest(directory)
                data["signature"]["embedding"]["model"] = "other"
                manifest.write_text(json.dumps(data), encoding="utf-8")
                found, errors = search.combined_retrieve("auth", {"docs": self.idx, "code": self.csidx}, 2, embed_model=self.embed)
                self.assertEqual(len(found), 1)
                self.assertIn("embedding", errors[0])
                manifest.write_bytes(original)

    def test_both_fail_empty_and_shared_factory_failure(self):
        found, errors = search.combined_retrieve("auth", {"docs": self.idx, "code": self.csidx}, 2)
        self.assertEqual(found, [])
        self.assertEqual(len(errors), 2)
        self.build()
        found, errors = search.combined_retrieve("auth", {"docs": self.idx}, 2, embed_model=self.embed)
        self.assertEqual((found, errors), ([], []))
        self.build_both()
        with patch("common.search.build_embed_model", side_effect=RuntimeError("model offline")) as factory:
            found, errors = search.combined_retrieve("auth", {"docs": self.idx, "code": self.csidx}, 2)
        self.assertEqual(found, [])
        self.assertEqual(len(errors), 2)
        factory.assert_called_once()
        self.assertTrue(all("Shared embedding" in e for e in errors))

    def test_valid_json_store_data_loss_is_reported_as_error(self):
        self.build_both()
        vector_file = self.idx / "default__vector_store.json"
        data = json.loads(vector_file.read_text(encoding="utf-8"))
        data["embedding_dict"] = {}
        vector_file.write_text(json.dumps(data), encoding="utf-8")
        found, errors = search.combined_retrieve("auth", {"docs": self.idx, "code": self.csidx}, 2, embed_model=self.embed)
        self.assertEqual(len(found), 1)
        self.assertEqual(len(errors), 1)
        self.assertIn("empty/corrupt", errors[0])
        before = self.snapshot()
        with self.assertRaises(ValueError):
            self.build()
        self.assertEqual(before, self.snapshot())

    def test_legacy_v1_v2_profile_fallback_load_and_guards(self):
        with patch.object(code, "build_embed_model", return_value=self.embed):
            result = code.build_index(self.csroot, self.csidx, enrich=False)
        self.assertTrue(result["complete"])
        legacy_id = code._stable_doc_id("Auth.cs")
        self.assertEqual(legacy_id, hashlib.sha256(b"rag-doc:Auth.cs").hexdigest())
        self.assertIn(legacy_id, self.load(self.csidx, "code").docstore.docs)
        meta = self.csidx / "rag_meta.json"
        for version in (1, 2, None):
            if version is not None:
                meta.write_text(json.dumps({"schema_version": version, "corpus_root": str(self.csroot) if version == 1 else "../code", "profile": "plain:test-counting"}), encoding="utf-8")
            else:
                meta.unlink()
            with patch("common.search.build_embed_model", return_value=self.embed):
                index = legacy_query.load_index(self.csidx)
                self.assertEqual(len(legacy_query.retrieve(index, "auth", 2)), 1)
            self.write()
            self.build()
            found, errors = search.combined_retrieve("auth", {"docs": self.idx, "code": self.csidx}, 2, embed_model=self.embed)
            self.assertEqual(len(found), 2)
            self.assertEqual(errors, [])
        before = self.snapshot(self.csidx)
        with self.assertRaises(ValueError):
            self.build_code()
        self.assertEqual(before, self.snapshot(self.csidx))

    def test_legacy_prune_gate_and_full_api_removes_index_struct(self):
        gone = self.csroot / "Gone.cs"
        gone.write_text("class Gone {}", encoding="utf-8")
        with patch.object(code, "build_embed_model", return_value=self.embed):
            code.build_index(self.csroot, self.csidx, enrich=False)
            gone.unlink()
            stats = code.build_index(self.csroot, self.csidx, enrich=False, prune=True, max_files=1)
            self.assertFalse(stats["complete"])
            self.assertEqual(len(self.load(self.csidx, "code").index_struct.nodes_dict), 2)
            real_scan = os.scandir
            def denied(path):
                if Path(path) == self.csroot:
                    raise PermissionError("scan denied")
                return real_scan(path)
            with patch("common.sources.os.scandir", side_effect=denied):
                stats = code.build_index(self.csroot, self.csidx, enrich=False, prune=True)
            self.assertTrue(stats["prune_skipped"])
            stats = code.build_index(self.csroot, self.csidx, enrich=False, prune=True)
            self.assertTrue(stats["complete"])
        index = self.load(self.csidx, "code")
        self.assertEqual(len(index.index_struct.nodes_dict), 1)
        self.assertNotIn(code._stable_doc_id("Gone.cs"), index.docstore.docs)
        self.assertEqual(len(index.storage_context.vector_store.to_dict()["embedding_dict"]), 1)

    def test_legacy_corruption_and_root_guard_do_not_write(self):
        with patch.object(code, "build_embed_model", return_value=self.embed):
            code.build_index(self.csroot, self.csidx, enrich=False)
            before = self.snapshot(self.csidx)
            with self.assertRaises(SystemExit):
                code.build_index(self.root, self.csidx, enrich=False)
            self.assertEqual(before, self.snapshot(self.csidx))
            (self.csidx / "index_store.json").write_text('{"index_store/data": {}}', encoding="utf-8")
            before = self.snapshot(self.csidx)
            with self.assertRaises(ValueError):
                code.build_index(self.csroot, self.csidx, enrich=False)
            self.assertEqual(before, self.snapshot(self.csidx))

    def test_script_clis_legacy_and_sources_no_real_factories(self):
        def run(relative, argv):
            with patch.object(sys, "argv", [relative, *argv]):
                with self.assertRaises(SystemExit) as result:
                    runpy.run_path(str(ROOT / relative), run_name="__main__")
                return result.exception.code
        with patch("common.embedding.build_embed_model", return_value=self.embed):
            self.assertEqual(run("ast/scripts/build_index.py", ["--path", str(self.csroot), "--index-dir", str(self.csidx), "--no-enrich"]), 0)
            self.assertEqual(run("ast/scripts/build_index.py", ["--source", str(self.csroot), "--index-dir", str(self.tmp / "code-sources"), "--no-enrich"]), 0)
            self.write()
            self.assertEqual(run("docs/scripts/build_index.py", ["--source", str(self.root), "--index-dir", str(self.idx)]), 0)
        with patch("common.search.build_embed_model", return_value=self.embed):
            self.assertEqual(run("ast/scripts/query.py", ["--index-dir", str(self.csidx), "auth", "--no-llm"]), 0)
            self.assertEqual(run("query.py", ["--docs-index-dir", str(self.idx), "--code-index-dir", str(self.csidx), "auth"]), 0)
            chat = SimpleNamespace(chat=lambda messages: SimpleNamespace(message=SimpleNamespace(content="legacy answer [1]")))
            chat.model, chat.api_base = "stub", "offline"
            with patch("llm_provider.build_query_llm", return_value=chat):
                self.assertEqual(run("ast/scripts/query.py", ["--index-dir", str(self.csidx), "auth"]), 0)

    def test_query_cli_validation_and_config_exit_codes(self):
        for argv in (["auth"], ["--docs-index-dir", str(self.idx), "--code-index-dir", str(self.idx / "nested"), "auth"],
                     ["--docs-index-dir", str(self.idx), "--top-k", "0", "auth"]):
            with self.assertRaises(SystemExit) as exc:
                query.main(argv)
            self.assertEqual(exc.exception.code, 2)
        self.write()
        self.build()
        with patch.dict(os.environ, {"RAG_EMBED_MODEL": ""}):
            self.assertEqual(query.main(["--docs-index-dir", str(self.idx), "auth"]), 2)


class ConfigurationTests(OfflineCase):
    def test_lazy_groups_paths_json_and_empty_sources(self):
        self.assertEqual(config.embed().model, "test-counting")
        self.assertEqual(config.docs().batch_size, 2)
        # No new source or LLM keys are needed for legacy groups.
        self.assertEqual(config.chunking().max_files, None)
        with self.assertRaises(config.ConfigError):
            config.sources("docs")
        with patch.dict(os.environ, {"RAG_DOCS_SOURCES": '["relative/docs"]'}):
            self.assertEqual(config.sources("docs").roots, [config.WORKSPACE_ROOT / "relative/docs"])
        with patch.dict(os.environ, {"RAG_DOCS_SOURCES": "[]"}):
            with self.assertRaises(config.ConfigError):
                config.sources("docs")
        with patch.dict(os.environ, {"RAG_DOCS_EXCLUDE_NAMES": '{}'}):
            with self.assertRaises(config.ConfigError):
                config.sources("docs", [self.root])
        self.assertEqual(config.sources("docs", [Path("rel")]).roots, [Path("rel").absolute()])

    def test_windows_canonical_prefixes_and_component_boundary(self):
        if os.name == "nt":
            self.assertEqual(sources.canonical(r"\\?\C:\Mixed\A.md"), "c:/mixed/a.md")
            self.assertEqual(sources.canonical(r"\\?\UNC\Server\Share\A.md"), "//server/share/a.md")
        self.assertFalse(sources.in_scope("c:/root-other/a.md", "c:/root", []))
        self.assertFalse(sources.in_scope("c:/root/bin/a.md", "c:/root", ["bin"]))
        self.assertTrue(sources.in_scope("c:/root/a.md", "c:/root", ["root"]))
        if os.name == "nt":
            with patch.dict(os.environ, {"RAG_DOCS_SOURCES": '["C:/Docs","E:/Team Notes"]'}):
                self.assertEqual(config.sources("docs").roots, [Path("C:/Docs"), Path("E:/Team Notes")])


if __name__ == "__main__":
    unittest.main()
