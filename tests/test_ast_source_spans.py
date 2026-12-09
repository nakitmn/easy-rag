"""Offline C# source positions: real grammar, no model/network/index access."""
from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
TEMP_BASE = Path(tempfile.gettempdir())
sys.path[:0] = [str(ROOT), str(ROOT / "ast/scripts")]

from llama_index.core import SimpleDirectoryReader
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import CodeSplitter
from llama_index.core.schema import Document, NodeRelationship, TextNode, TransformComponent
import ast_llamaindex as code

spec = importlib.util.spec_from_file_location("span_code_build", ROOT / "ast/scripts/build_index.py")
build = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = build
spec.loader.exec_module(build)


REPEATED = "class C {\n void A() { int x = 1; }\n void A() { int x = 1; }\n}\n"


class NoEmbedding(TransformComponent):
    def __call__(self, nodes, **kwargs):
        return nodes


class SourceSpanTests(unittest.TestCase):
    def setUp(self):
        # Windows event loops create an internal socketpair; create that before
        # the network guards, then keep every splitter operation guarded.
        self.loop = asyncio.new_event_loop()
        self.addCleanup(self.loop.close)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        for target in ("socket.socket.connect", "socket.socket.connect_ex",
                       "httpx.Client.send", "httpx.AsyncClient.send",
                       "common.embedding.build_embed_model", "span_code_build.build_embed_model",
                       "span_code_build.build_enrichment_llm", "span_code_build._ensure_enrichment_llm_alive",
                       "ast_llamaindex.build_llm", "ast_llamaindex._build_extractors",
                       "span_code_build._build_extractors"):
            stack.enter_context(patch(target, side_effect=AssertionError("Real network/model/LLM forbidden")))
        stack.enter_context(patch.dict(os.environ, {}, clear=True))

    def splitter(self, budget=23):
        with patch.object(code.config, "chunking", return_value=SimpleNamespace(chunk_max_chars=budget)):
            splitter = code._build_splitter(".cs")
        splitter.id_func = lambda i, doc: f"{doc.id_}:{i}"
        return splitter

    def baseline(self, splitter):
        return CodeSplitter(language=splitter.language, max_chars=splitter.max_chars,
                            parser=code._build_parser("tree_sitter_c_sharp"), id_func=splitter.id_func)

    def assert_spans(self, text, nodes):
        end = 0
        for node in nodes:
            if not node.text:
                self.assertIsNone(node.start_char_idx)
                self.assertIsNone(node.end_char_idx)
                continue
            start, stop = node.start_char_idx, node.end_char_idx
            self.assertIsNotNone(start)
            self.assertGreaterEqual(start, end)
            self.assertEqual(text[start:stop], node.text)
            self.assertFalse(text[end:start].strip(), "source content skipped")
            end = stop
        self.assertFalse(text[end:].strip(), "source tail skipped")
        self.assertEqual("".join(text.split()), "".join("".join(n.text.split()) for n in nodes))

    def assert_unchanged(self, baseline, actual):
        # Compare *all* serialized fields, including IDs, metadata and SOURCE /
        # prev/next relationships; only the two source-position fields may differ.
        self.assertEqual(len(baseline), len(actual))
        for old, new in zip(baseline, actual):
            before, after = old.model_dump(), new.model_dump()
            for record in (before, after):
                record.pop("start_char_idx")
                record.pop("end_char_idx")
            self.assertEqual(before, after)

    def test_exact_repeated_methods_and_final_brace(self):
        doc = Document(text=REPEATED, id_="source", metadata={"file_path": "C.cs"})
        splitter = self.splitter()
        nodes = splitter([doc])
        # Hand-counted offsets in the 62-character literal above. The class's
        # closing brace is at 60, while the last method's closing brace is 58.
        self.assertEqual([(n.text, n.start_char_idx, n.end_char_idx) for n in nodes], [
            ("class C", 0, 7), ("{", 8, 9),
            ("void A() { int x = 1; }", 11, 34),
            ("void A() { int x = 1; }", 36, 59), ("}", 60, 61),
        ])
        self.assert_spans(REPEATED, nodes)
        self.assert_unchanged(self.baseline(splitter)([doc]), nodes)

    def test_unicode_crlf_lf_strip_and_budgets(self):
        for newline in ("\n", "\r\n"):
            for budget in (16, 23, 80, 8000):
                for padding in ("", " \t\r\n"):
                    with self.subTest(newline=repr(newline), budget=budget, padding=repr(padding)):
                        text = padding + ("// π🙂漢字\n" + REPEATED).replace("\n", newline) + padding
                        doc = Document(text=text, id_="unicode", metadata={"kind": "code"})
                        splitter = self.splitter(budget)
                        nodes = splitter([doc])
                        self.assert_spans(text, nodes)
                        self.assert_unchanged(self.baseline(splitter)([doc]), nodes)
                        self.assertEqual(nodes[-1].end_char_idx, text.rindex("}") + 1)

    def test_long_sections_repeated_fields_and_methods(self):
        # Small enough leaves; a long section forces recursive AST chunking.
        text = "namespace N {\nclass C {\n" + (
            " int repeated = 123;\n void A() { var value = \"π🙂\"; }\n" * 240
        ) + "}\n}\n"
        for budget in (80, 8000):
            with self.subTest(budget=budget):
                doc = Document(text=text, id_="long")
                splitter = self.splitter(budget)
                nodes = splitter([doc])
                self.assertGreater(len(nodes), 2)
                self.assert_spans(text, nodes)
                self.assert_unchanged(self.baseline(splitter)([doc]), nodes)
                self.assertEqual(nodes[-1].end_char_idx, len(text) - 1)
                self.assertEqual(splitter.max_chars, budget)

    def test_multiple_documents_source_reparenting_async_and_reuse(self):
        docs = [Document(text=REPEATED, id_=f"doc{i}", metadata={"file_name": f"{i}.cs"},
                         relationships={NodeRelationship.SOURCE: Document(id_="original").as_related_node_info()})
                for i in range(2)]
        splitter = self.splitter()
        baseline = self.baseline(splitter)(docs)
        nodes = splitter(docs)
        self.assert_unchanged(baseline, nodes)
        for part in (nodes[:5], nodes[5:]):
            self.assert_spans(REPEATED, part)
            self.assertTrue(all(n.ref_doc_id == "original" for n in part))
        self.assertEqual([n.model_dump() for n in nodes],
                         [n.model_dump() for n in self.loop.run_until_complete(splitter.acall(docs))])
        self.assert_spans(REPEATED, splitter([docs[0]]))

    def test_empty_and_whitespace_inputs_preserve_splitter_output(self):
        for text in ("", " \t\r\n", "\n\n// π🙂\n\t "):
            with self.subTest(text=repr(text)):
                doc = Document(text=text, id_="empty")
                splitter = self.splitter()
                actual = splitter([doc])
                self.assert_unchanged(self.baseline(splitter)([doc]), actual)
                self.assert_spans(text, actual)

    def test_nonalignable_or_missing_source_is_not_given_a_fake_offset(self):
        doc = Document(text="class C {}", id_="bad")
        for chunks, parents in ((["absent"], {doc.id_: doc}),
                                (["}"], {doc.id_: doc}),
                                (["class C"], {doc.id_: doc}),
                                (["class C {}"], {})):
            with self.subTest(chunks=chunks, parents=bool(parents)):
                splitter = self.splitter()
                with patch.object(type(splitter), "split_text", return_value=chunks):
                    nodes = splitter._parse_nodes([doc])
                with self.assertRaisesRegex(ValueError, "source span"):
                    splitter._postprocess_parsed_nodes(nodes, parents)

    def test_empty_stripped_node_has_no_arbitrary_zero_position(self):
        doc = Document(text=" \t\n", id_="empty-node")
        splitter = self.splitter()
        with patch.object(type(splitter), "split_text", return_value=[""]):
            nodes = splitter([doc])
        self.assertEqual([n.text for n in nodes], [""])
        self.assertIsNone(nodes[0].start_char_idx)
        self.assertIsNone(nodes[0].end_char_idx)

    def test_real_loader_text_and_header_roundtrip(self):
        with tempfile.TemporaryDirectory(dir=TEMP_BASE) as tmp:
            path = Path(tmp) / "C.cs"
            path.write_bytes((" \t\n// π🙂\n" + REPEATED + " \n").replace("\n", "\r\n").encode("utf-8"))
            doc = SimpleDirectoryReader(input_files=[str(path)], errors="strict",
                                        raise_on_error=True).load_data()[0]
            splitter = self.splitter()
            raw = splitter([doc])
            nodes = IngestionPipeline(transformations=[splitter, build.HeaderMetadataTransform()]).run(documents=[doc])
            self.assert_spans(doc.text, raw)
            self.assertEqual(len(nodes), len(raw))
            for before, after in zip(raw, nodes):
                restored = TextNode.model_validate_json(after.model_dump_json())
                self.assertEqual((restored.start_char_idx, restored.end_char_idx),
                                 (before.start_char_idx, before.end_char_idx))
                self.assertTrue(restored.text.endswith(before.text))
                self.assertTrue(restored.text.startswith("// File:"))
                self.assertEqual(doc.text[restored.start_char_idx:restored.end_char_idx], before.text)
                self.assertEqual(restored.source_node, before.source_node)

    def test_legacy_run_uses_factory(self):
        with tempfile.TemporaryDirectory(dir=TEMP_BASE) as tmp:
            (Path(tmp) / "C.cs").write_bytes(REPEATED.encode("utf-8"))
            cc = SimpleNamespace(chunk_max_chars=23, max_files=None)
            with patch.object(code.config, "chunking", return_value=cc), contextlib.redirect_stdout(io.StringIO()):
                nodes = code.run(Path(tmp), enrich=False)
            self.assertEqual((nodes[-1].start_char_idx, nodes[-1].end_char_idx), (60, 61))

    def test_sources_prepare_uses_factory_before_header(self):
        # Exercise the actual sources-mode prepare closure without creating an
        # index or invoking embeddings; its stub update consumes that closure.
        cc = SimpleNamespace(chunk_max_chars=23, max_files=None, batch_size=1)
        def update_stub(**kwargs):
            doc = Document(text=REPEATED, id_="prepared", metadata={"file_path": "C.cs"})
            nodes = kwargs["prepare"](doc, kwargs["embed_model"])
            self.assertEqual((nodes[-1].start_char_idx, nodes[-1].end_char_idx), (60, 61))
            self.assertTrue(nodes[-1].text.endswith("}"))
            return {"checked": True}
        with patch.object(build.config, "chunking", return_value=cc), \
             patch.object(build, "embedding_signature", return_value={}), \
             patch.object(build, "update_index", side_effect=update_stub):
            # A TransformComponent is enough: no actual embedding is needed.
            result = build.build_sources_index([Path("unused")], Path("unused-index"),
                                              exclusions=[], enrich=False,
                                              embed_model=NoEmbedding())
        self.assertEqual(result, {"checked": True})


if __name__ == "__main__":
    unittest.main()
