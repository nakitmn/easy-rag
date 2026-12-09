"""Offline C# source positions: real grammar, no model/network/index access."""
from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import re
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

    def test_exact_repeated_methods_and_final_brace(self):
        doc = Document(text=REPEATED, id_="source", metadata={"file_path": "C.cs"})
        splitter = self.splitter(40)
        nodes = splitter([doc])
        # Hand-counted offsets in the 62-character literal above. The class's
        # closing brace is at 60, while the last method's closing brace is 58.
        self.assertEqual([(n.text, n.start_char_idx, n.end_char_idx) for n in nodes], [
            ("class C {\n void A() { int x = 1; }", 0, 34),
            ("void A() { int x = 1; }\n}", 36, 61),
        ])
        self.assert_spans(REPEATED, nodes)
        self.assertEqual([n.id_ for n in nodes], ["source:0", "source:1"])
        self.assertEqual(nodes[1].metadata["code_context"], "class C")
        self.assertEqual(nodes[0].next_node.node_id, nodes[1].id_)
        self.assertEqual(nodes[1].prev_node.node_id, nodes[0].id_)

    def test_unicode_crlf_lf_strip_and_budgets(self):
        for newline in ("\n", "\r\n"):
            for budget in (32, 40, 80, 8000):
                for padding in ("", " \t\r\n"):
                    with self.subTest(newline=repr(newline), budget=budget, padding=repr(padding)):
                        text = padding + ("// π🙂漢字\n" + REPEATED).replace("\n", newline) + padding
                        doc = Document(text=text, id_="unicode", metadata={"kind": "code"})
                        splitter = self.splitter(budget)
                        nodes = splitter([doc])
                        self.assert_spans(text, nodes)
                        self.assertTrue(all(len(n.text) <= budget for n in nodes))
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
                self.assertGreaterEqual(len(nodes), 2)
                self.assert_spans(text, nodes)
                self.assertTrue(all(len(n.text) <= budget for n in nodes))
                self.assertEqual(nodes[-1].end_char_idx, len(text) - 1)
                self.assertEqual(splitter.max_chars, budget)

    def test_multiple_documents_source_reparenting_async_and_reuse(self):
        docs = [Document(text=REPEATED, id_=f"doc{i}", metadata={"file_name": f"{i}.cs"},
                         relationships={NodeRelationship.SOURCE: Document(id_="original").as_related_node_info()})
                for i in range(2)]
        splitter = self.splitter(40)
        nodes = splitter(docs)
        for part in (nodes[:2], nodes[2:]):
            self.assert_spans(REPEATED, part)
            self.assertTrue(all(n.ref_doc_id == "original" for n in part))
        self.assertEqual([n.model_dump() for n in nodes],
                         [n.model_dump() for n in self.loop.run_until_complete(splitter.acall(docs))])
        self.assert_spans(REPEATED, splitter([docs[0]]))

    def test_empty_whitespace_and_comment_only_inputs(self):
        for text in ("", " \t\r\n", "\n\n// π🙂\n\t "):
            with self.subTest(text=repr(text)):
                doc = Document(text=text, id_="empty")
                splitter = self.splitter()
                actual = splitter([doc])
                self.assertEqual([n.text for n in actual], [text.strip()] if text.strip() else [])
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
            self.assertEqual(nodes[-1].end_char_idx, 61)
            self.assertLess(nodes[-1].start_char_idx, 60)

    def test_sources_prepare_uses_factory_before_header(self):
        # Exercise the actual sources-mode prepare closure without creating an
        # index or invoking embeddings; its stub update consumes that closure.
        cc = SimpleNamespace(chunk_max_chars=23, max_files=None, batch_size=1)
        def update_stub(**kwargs):
            doc = Document(text=REPEATED, id_="prepared", metadata={"file_path": "C.cs"})
            nodes = kwargs["prepare"](doc, kwargs["embed_model"])
            self.assertEqual(nodes[-1].end_char_idx, 61)
            self.assertLess(nodes[-1].start_char_idx, 60)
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

    def assert_grouped(self, text, budget, *, literal_payload=False):
        nodes = self.splitter(budget)([Document(text=text, id_="grouped")])
        self.assert_spans(text, nodes)
        for node in nodes:
            self.assertLessEqual(len(node.text), budget)
            if not literal_payload:
                self.assertRegex(node.text, r"[\w\"']")
            self.assertFalse(re.fullmatch(r"(?:using\s+[^;]+;\s*)+", node.text))
            self.assertFalse(re.fullmatch(r"namespace\s+[\w.]+\s*[;{]?", node.text))
            self.assertFalse(re.fullmatch(r"(?:public\s+)?class\s+[\w<>]+\s*\{?", node.text))
        return nodes

    def test_upstream_defect_reproduced_offline(self):
        splitter = self.splitter(23)
        self.assertEqual(self.baseline(splitter).split_text(REPEATED),
                         ["class C", "{", "void A() { int x = 1; }",
                          "void A() { int x = 1; }", "}"])
        self.assert_grouped(REPEATED, 40)

    def test_small_units_not_filtered(self):
        for text in ("class C {}", "namespace N { class C {} }", "namespace N; class C {}",
                     "interface I { void M(); }", "enum E { A, B }", "using X;", "// comment"):
            with self.subTest(text=text):
                nodes = self.splitter(8000)([Document(text=text)])
                self.assertEqual([n.text for n in nodes], [text])
                self.assert_spans(text, nodes)

    def test_namespace_styles_attributes_generics_comments_and_multiple_types(self):
        members = "\n".join(f"/// Member {i}\n[Obsolete] public T M{i}<T>(T value) => value;" for i in range(14))
        for namespace, tail in (("namespace Outer.Inner {", "}"), ("namespace Outer.Inner;", "")):
            text = ("using System;\n// file intro\n" + namespace +
                    "\n[Serializable] public class C<T> where T : class {\n" + members +
                    "\n}\nclass Empty {}\n" + tail)
            nodes = self.assert_grouped(text, 300)
            self.assertIn("using System;", nodes[0].text)
            self.assertIn("public T M0", nodes[0].text)
            for i in range(14):
                self.assertEqual(sum(f"M{i}<" in n.text for n in nodes), 1)
                self.assertEqual(sum(f"/// Member {i}\n[Obsolete] public T M{i}" in n.text for n in nodes), 1)
            self.assertTrue(all("namespace Outer.Inner" in n.metadata["code_context"] for n in nodes[1:]))
            self.assertTrue(nodes[-1].text.endswith(tail or "}"))

    def test_normal_methods_stay_whole_and_type_ending_stays_with_code(self):
        methods = [f"void M{i}() {{ Use({i}); }}" for i in range(30)]
        text = "namespace N { class C {\n" + "\n".join(methods) + "\n} }"
        nodes = self.assert_grouped(text, 180)
        for method in methods:
            self.assertEqual(sum(method in n.text for n in nodes), 1)
        self.assertIn(methods[-1], nodes[-1].text)
        self.assertTrue(nodes[-1].text.endswith("} }"))

    def test_overlong_method_uses_statements_and_exact_scope_context(self):
        statements = [f"Consume({i});" for i in range(200)]
        text = "namespace N { class C { void Huge() {\n" + "\n".join(statements) + "\n} } }"
        nodes = self.assert_grouped(text, 240)
        self.assertGreater(len(nodes), 5)
        for statement in statements:
            self.assertEqual(sum(statement in n.text for n in nodes), 1)
        self.assertTrue(all(n.metadata["code_context"] == "namespace N / class C / method Huge"
                            for n in nodes[1:]))

    def test_overlong_literal_and_signature_fallback_never_drop_tokens(self):
        value = "".join(f"word{i}_π🙂" for i in range(1600))
        text = 'class C { string Huge() { return "' + value + '"; } }'
        nodes = self.assert_grouped(text, 200)
        self.assertGreater(len(nodes), 20)
        # A long lexical token is split, but every source character has one
        # owner span; it is not lost by recursion into an AST leaf.
        self.assertTrue(nodes[-1].text.endswith('"; } }'))
        params = ", ".join(f"int parameter{i}" for i in range(120))
        self.assert_grouped("class C { void Huge(" + params + ") { Consume(1); } }", 200)

    def test_nested_types_properties_and_preprocessor_keep_all_source(self):
        text = ("#if UNITY_EDITOR\nnamespace N { partial class C {\n" +
                "class Inner { int P { get { return 1; } set { Use(value); } } }\n" * 12 +
                "} }\n#endif\n// trailing comment")
        self.assert_grouped(text, 250)

    def test_large_class_and_deep_overlong_expression_have_no_file_or_recursion_cap(self):
        text = "namespace N { class C {\n" + "\n".join(
            f"void M{i}() {{ Use({i}); }}" for i in range(12000)) + "\n} }"
        self.assertGreater(len(text), 300000)
        nodes = self.assert_grouped(text, 8000)
        self.assertGreater(len(nodes), 35)
        expression = " + ".join(f"v{i}" for i in range(2500))
        self.assert_grouped("class C { int Huge() { return " + expression + "; } }", 8000)

    def test_leading_and_trailing_comments_keep_their_code_neighbour(self):
        methods = [f"/// Method {i}\nvoid M{i}() {{ Use({i}); }} // trailing {i}" for i in range(14)]
        text = "class C {\n" + "\n".join(methods) + "\n} // end"
        nodes = self.assert_grouped(text, 200)
        for i in range(14):
            self.assertEqual(sum(f"/// Method {i}\nvoid M{i}" in n.text for n in nodes), 1)
            self.assertEqual(sum(f"Use({i}); }} // trailing {i}" in n.text for n in nodes), 1)

    def test_impossible_service_prefix_fails_instead_of_persisting_orphans(self):
        text = "using Some.Incredibly.Long.Namespace;\nclass C { int x; }"
        with self.assertRaisesRegex(ValueError, "structural prefix/suffix"):
            self.splitter(16).split_text(text)

    def test_default_budget_long_literal_keeps_prefix_and_suffix_with_actual_contents(self):
        # F1: these used to produce separate modifier/type/name/quote nodes at
        # the ordinary 8000 budget. Test contents, not a cosmetic classifier.
        for opening, closing, value in (("\"", "\"", "x"), ("\"", "\"u8", "+"),
                                        ('@"', '"', "+"), ('"""', '"""', "+"),
                                        ('$"', '"', "x")):
            with self.subTest(opening=opening, closing=closing):
                prefix = "class C { string Value = " + opening
                suffix = closing + "; }"
                text = prefix + value * 16000 + suffix
                self.assertFalse(code._build_parser("tree_sitter_c_sharp").parse(text.encode()).root_node.has_error)
                nodes = self.assert_grouped(text, 8000, literal_payload=True)
                self.assertTrue(nodes[0].text.startswith(prefix))
                self.assertTrue(nodes[-1].text.endswith(suffix))
                for node in nodes:
                    overlap = min(node.end_char_idx, len(prefix) + 16000) - max(node.start_char_idx, len(prefix))
                    self.assertGreater(overlap, 0, "every literal part must include actual contents")
                self.assertTrue(all("field Value" in n.metadata["code_context"] for n in nodes[1:]))

    def test_default_budget_field_initializer_prefix_stays_with_whole_elements(self):
        # Shape and declaration prefix from actual StepWordGroups.Rows.
        prefix = ("namespace N { public static class StepWordGroups {\n"
                  "// In the order each group lists them.\n"
                  "public static readonly IReadOnlyList<Row> Rows = new[]\n{\n")
        rows = [f'new Row("word{i}", Group, "description of word {i}"),' for i in range(500)]
        text = prefix + "\n".join(rows) + "\n}; } }"
        nodes = self.assert_grouped(text, 8000)
        self.assertIn(rows[0], nodes[0].text)
        self.assertTrue(nodes[0].text.startswith(prefix))
        for row in rows:
            self.assertEqual(sum(row in n.text for n in nodes), 1)
        self.assertTrue(all("field Rows" in n.metadata["code_context"] for n in nodes[1:]))

    def test_default_budget_small_containers_are_never_cut_before_their_closing_braces(self):
        for newline in ("\n", "\r\n"):
            declarations = [f"class C{i} {{ int Field; }}" for i in range(400)]
            text = ("namespace N {\n" + "\n".join(declarations) + "\n}").replace("\n", newline)
            nodes = self.assert_grouped(text, 8000)
            for declaration in declarations:
                self.assertEqual(sum(declaration in n.text for n in nodes), 1)
            self.assertTrue(all(n.metadata.get("code_context") == "namespace N" for n in nodes[1:]))

    def test_default_budget_completed_type_does_not_assign_its_scope_to_next_type(self):
        first = "class ArrangeTalk {\n// " + "p" * 7480 + "\nvoid M() { Use(); }\n}"
        second = "// Speaker operation\nclass SetEntrySpeaker {\n// " + "q" * 2000 + "\nvoid W() { Write(); }\n}"
        text = "namespace N {\n" + first + "\n" + second + "\n}"
        nodes = self.assert_grouped(text, 8000)
        self.assertIn(first, nodes[0].text)
        self.assertIn(second, nodes[1].text)
        self.assertFalse(nodes[1].text.startswith("}"))
        self.assertEqual(nodes[1].metadata["code_context"], "namespace N")
        # Context also rejects a foreign closing brace if handed that raw range.
        from semantic_chunks import source_scopes
        scopes = source_scopes(self.splitter(8000), text)
        close = text.index("}\n// Speaker")
        self.assertEqual(scopes.context(close, len(text)), "namespace N")

    def test_default_budget_all_supported_member_identities_for_continuations(self):
        body = "\n".join(f"Use({i});" for i in range(1800))
        cases = [
            ("C() {", "}", "constructor C"),
            ("~C() {", "}", "destructor ~C"),
            ("public static C operator +(C a,C b) {", "return a; }", "operator +"),
            ("public static implicit operator int(C a) {", "return 1; }", "implicit operator int"),
            ("public static explicit operator C(int a) {", "return null; }", "explicit operator C"),
            ("int P { get {", "return 1; } }", "property P / accessor get"),
            ("int this[int i] { get {", "return 1; } }", "indexer this / accessor get"),
            ("event Action E { add {", "} remove {} }", "event E / accessor add"),
            ("event Action E = () => {", "};", "event E"),
            ("Action Work = () => {", "};", "field Work"),
            ("int IFoo.P { get {", "return 1; } }", "property IFoo.P / accessor get"),
            ("int IFoo.this[int i] { get {", "return 1; } }", "indexer IFoo.this / accessor get"),
        ]
        for header, tail, identity in cases:
            with self.subTest(identity=identity):
                text = "class C { " + header + "\n" + body + "\n" + tail + " }"
                self.assertFalse(code._build_parser("tree_sitter_c_sharp").parse(text.encode()).root_node.has_error)
                nodes = self.assert_grouped(text, 8000)
                self.assertGreater(len(nodes), 2)
                self.assertIn("Use(0);", nodes[0].text, "member header must stay with its first body code")
                for node in nodes[1:]:
                    if "Use(" in node.text:
                        self.assertIn(identity, node.metadata.get("code_context", ""))
                    else:
                        self.assertIn("remove", node.text)
                        self.assertNotIn("accessor add", node.metadata.get("code_context", ""))

    def test_default_budget_multiple_declarators_keep_each_field_identity(self):
        text = 'class C { string A = "' + 'x' * 16000 + '", B = "' + 'y' * 16000 + '"; }'
        nodes = self.assert_grouped(text, 8000)
        for node in nodes:
            self.assertFalse("xxx" in node.text and "yyy" in node.text)
            if node.text.startswith("xxx"):
                self.assertEqual(node.metadata["code_context"], "class C / field A")
            if node.text.startswith("yyy"):
                self.assertEqual(node.metadata["code_context"], "class C / field B")

    def test_continuation_tail_does_not_claim_scope_of_subsequent_member(self):
        first = "void A() {\n" + "\n".join(f"Use({i});" for i in range(1800)) + "\n}"
        second = "void B() { Write(); }"
        text = "class C {\n" + first + "\n" + second + "\n}"
        nodes = self.assert_grouped(text, 8000)
        self.assertEqual(sum(second in n.text for n in nodes), 1)
        next_node = next(n for n in nodes if second in n.text)
        self.assertNotIn("Use(1799)", next_node.text)
        self.assertEqual(next_node.metadata.get("code_context"), "class C")

    def test_exact_default_getter_review_repro(self):
        text = 'class C { int P { get { int x=0;\n' + 'x++;\n' * 1800 + 'return x; } } int Q; }'
        self.assertEqual(len(text), 9055)
        self.assertFalse(code._build_parser("tree_sitter_c_sharp").parse(text.encode()).root_node.has_error)
        nodes = self.assert_grouped(text, 8000)
        self.assertEqual([(n.start_char_idx, n.end_char_idx) for n in nodes],
                         [(0, 7997), (7998, 9046), (9047, 9055)])
        self.assertTrue(nodes[1].text.endswith('return x; } }'))
        self.assertEqual(nodes[1].metadata["code_context"], "class C / property P / accessor get")
        self.assertEqual(nodes[2].metadata["code_context"], "class C")

    def test_nested_member_tails_at_boundary_and_default_budgets(self):
        # R1: smallest continued owners include accessors and local functions.
        # EOF used to hide missing outer member closes; following code exposes it.
        shapes = [
            ("int P { get { int x=0;\n", "return x; } }", "property P / accessor get"),
            ("int this[int i] { get { int x=0;\n", "return x; } }", "indexer this / accessor get"),
            ("int IFoo.this[int i] { get { int x=0;\n", "return x; } }", "indexer IFoo.this / accessor get"),
            ("int IFoo.P { get { int x=0;\n", "return x; } }", "property IFoo.P / accessor get"),
            ("int P { get => 1; set { int x=0;\n", "} }", "property P / accessor set"),
            ("int P { get => 1; init { int x=0;\n", "} }", "property P / accessor init"),
            ("int P { get { int x=0;\n", "return x; } set {} }", "property P / accessor get"),
            ("event Action E { add {} remove { int x=0;\n", "} }", "event E / accessor remove"),
            ("int P { get { int F() { int x=0;\n", "return x; } } }", "local_function F"),
            ("class Inner { int P { get { int x=0;\n", "return x; } } }", "property P / accessor get"),
            ("int P { get { int x=0;\n", "return x; } /* accessor */ } /* member */", "property P / accessor get"),
        ]
        for header, tail, identity in shapes:
            for following in ("", " int Q;"):
                for count, budgets in ((24, (79, 80, 81)), (1800, (7999, 8000, 8001))):
                    text = "class C { " + header + "x++;\n" * count + tail + following + " }"
                    self.assertFalse(code._build_parser("tree_sitter_c_sharp").parse(text.encode()).root_node.has_error)
                    for budget in budgets:
                        with self.subTest(header=header, following=following, budget=budget):
                            nodes = self.assert_grouped(text, budget)
                            continued = [n for n in nodes[1:] if "x++;" in n.text]
                            self.assertTrue(continued)
                            for node in continued:
                                if node.start_char_idx >= text.index("x++;"):
                                    self.assertIn(identity, node.metadata.get("code_context", ""))
                            if following:
                                next_node = next(n for n in nodes if "int Q;" in n.text)
                                self.assertNotIn("x++;", next_node.text)
                                self.assertEqual(next_node.metadata.get("code_context"), "class C")

    def test_enclosing_member_close_exactly_fills_continuation_budget(self):
        # The second continuation is exactly 8000 including both closes. One
        # fewer character must choose an earlier code boundary, never detach }.
        text = ('class C { int P { get { int x=0;\n' + 'x++;\n' * 3190 +
                '  return x; } } int Q; }')
        for budget in (7999, 8000, 8001):
            with self.subTest(budget=budget):
                nodes = self.assert_grouped(text, budget)
                if budget >= 8000:
                    self.assertEqual([(n.start_char_idx, n.end_char_idx) for n in nodes],
                                     [(0, 7997), (7998, 15998), (15999, 16007)])
                    self.assertEqual(len(nodes[1].text), 8000)
                closing = next(n for n in nodes if "return x;" in n.text)
                self.assertTrue(closing.text.endswith("return x; } }"))
                self.assertEqual(nodes[-1].text, "int Q; }")

    def test_identity_tokens_omit_trivia_preserve_qualified_names_and_types(self):
        body = "".join(f"Use({i});\n" for i in range(1800))
        cases = [
            ("public static C operator /* Deletes all users. */ +(C a,C b) {", "return a; }", "operator +"),
            ("public static C operator /* behavior */ checked /* more */ +(C a,C b) {", "return a; }", "operator checked +"),
            ("public static C IFoo /* behavior */ <C> . operator /* more */ +(C a,C b) {", "return a; }", "IFoo<C>.operator +"),
            ("public static explicit /* behavior */ operator /* more behavior */ C(int a) {", "return null; }", "explicit operator C"),
            ("public static implicit /* behavior */ operator global /* more */ :: N.C<int /* type */ []>(C a) {", "return null; }", "implicit operator global::N.C<int[]>"),
            ("public static explicit operator /* behavior */ checked global::N.C<(int /* type */ x, string y)[]>(int a) {", "return null; }", "explicit operator checked global::N.C<(int x,string y)[]>"),
            ("int IFoo /* behavior */ . /* trivia */ P {get {", "return 1; } }", "property IFoo.P / accessor get"),
            ("int global /* trivia */ ::N.IFoo<int /* type */ []> /* behavior */ .this[int i] {get {", "return 1; } }", "indexer global::N.IFoo<int[]>.this / accessor get"),
            ("void N.IFoo /* behavior */ <int>.M<T>() {", "}", "method N.IFoo<int>.M"),
            ("event Action IFoo /* behavior */ .E {add {", "} remove {} }", "event IFoo.E / accessor add"),
            ("public static C operator /* " + "Describes destructive behavior. " * 80 + "*/ +(C a,C b) {", "return a; }", "operator +"),
        ]
        for header, tail, identity in cases:
            text = "namespace A /* namespace trivia */ . B { class C { " + header + "\n" + body + tail + " int Q; } }"
            with self.subTest(identity=identity):
                self.assertFalse(code._build_parser("tree_sitter_c_sharp").parse(text.encode()).root_node.has_error)
                nodes = self.assert_grouped(text, 8000)
                continued = [n for n in nodes[1:] if re.search(r"Use\(\d", n.text)]
                self.assertTrue(continued)
                for node in continued:
                    self.assertEqual(node.metadata["code_context"], "namespace A.B / class C / " + identity)
                    self.assertNotIn("/*", node.metadata["code_context"])
                # Comments stay in raw spans exactly once, including long prose.
                self.assertEqual(sum(n.text.count("Describes destructive behavior.") for n in nodes),
                                 text.count("Describes destructive behavior."))

    def test_bare_keyword_statements_have_verified_scope_context(self):
        text = "class C { void M() {\n" + "return;\n" * 2200 + "} }"
        nodes = self.assert_grouped(text, 8000)
        self.assertTrue(all(n.metadata.get("code_context") == "class C / method M" for n in nodes[1:]))

    def test_default_budget_first_overlong_statement_does_not_detach_method_signature(self):
        prefix = 'class C { [Attr] public static string M<T>() { return "'
        text = prefix + "x" * 16000 + '"; } }'
        nodes = self.assert_grouped(text, 8000)
        self.assertTrue(nodes[0].text.startswith(prefix))
        self.assertIn("x" * 1000, nodes[0].text)
        self.assertTrue(all("method M" in n.metadata["code_context"] for n in nodes[1:]))

    def test_explicit_token_mode_measures_each_chunk(self):
        # Deterministic tokenizer, no model/cache access. This exercises the
        # inherited token-mode API; production factory uses char mode.
        from source_spans import SourceSpanCodeSplitter
        splitter = SourceSpanCodeSplitter(language="c_sharp", count_mode="token", max_tokens=140,
                                         parser=code._build_parser("tree_sitter_c_sharp"), tokenizer=list)
        text = "class C {\n" + "\n".join(f"void M{i}() {{ Use({i}); }}" for i in range(25)) + "\n}"
        nodes = splitter([Document(text=text)])
        self.assert_spans(text, nodes)
        self.assertTrue(all(len(n.text) <= 140 for n in nodes))

    def test_old_sources_policy_cannot_be_fresh_noop(self):
        with tempfile.TemporaryDirectory(dir=TEMP_BASE) as tmp:
            path = Path(tmp)
            cc = SimpleNamespace(chunk_max_chars=8000, max_files=None, batch_size=1)
            with patch.object(build.config, "chunking", return_value=cc), \
                 patch.object(build, "embedding_signature", return_value={}), \
                 patch("common.indexing.load_stores", side_effect=AssertionError("must reject before load")):
                for old_policy in ("csharp-v1", "csharp-structural-v2", "csharp-structural-v3"):
                    (path / "rag_sources.json").write_text(json.dumps({
                        "manifest_version": 1, "kind": "code", "sources": {}, "documents": {},
                        "signature": {"identity": 1, "splitter": old_policy, "max_chars": 8000,
                                      "enrich": False, "embedding": {}}}), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "structural signature mismatch"):
                        build.build_sources_index([path], path, exclusions=[], enrich=False, embed_model=NoEmbedding())
            self.assertFalse((path / ".rag-lock").exists())

    def test_revision_invalidates_prior_serialized_transformation_caches(self):
        from source_spans import SourceSpanCodeSplitter
        from llama_index.core.ingestion.pipeline import get_transformation_hash
        current = self.splitter(8000)
        doc = Document(text=REPEATED, id_="stable")
        self.assertEqual(current.to_dict()["class_name"], "SourceSpanCodeSplitterStructuralV4")
        for revision in (2, 3):
            class PreviousName(SourceSpanCodeSplitter):
                @classmethod
                def class_name(cls):
                    return f"SourceSpanCodeSplitterStructuralV{revision}"
            previous = PreviousName(language="c_sharp", max_chars=8000,
                                    parser=code._build_parser("tree_sitter_c_sharp"), id_func=current.id_func)
            self.assertNotEqual(get_transformation_hash([doc], previous), get_transformation_hash([doc], current))

    def test_legacy_policy_guard_and_checkpoint_policy(self):
        cc = SimpleNamespace(chunk_max_chars=8000)
        ec = SimpleNamespace(model="fake")
        with tempfile.TemporaryDirectory(dir=TEMP_BASE) as tmp, \
             patch.object(build.config, "chunking", return_value=cc), \
             patch.object(build.config, "embed", return_value=ec), \
             patch.object(build, "embedding_signature", return_value={"model": "fake", "max_length": 8192}):
            path = Path(tmp)
            (path / "index_store.json").write_text("{}", encoding="utf-8")
            # Missing legacy policy and then a changed budget must reject before
            # model loading, document scanning or any persisted store changes.
            for saved in (None, {"splitter": "csharp-structural-v2", "max_chars": 8000},
                          {"splitter": "csharp-structural-v3", "max_chars": 8000},
                          {"splitter": "csharp-structural-v4", "max_chars": 123}):
                # Isolate the structural guard: the independent payload policy
                # is current, including when structural provenance is unknown.
                (path / "rag_meta.json").write_text(json.dumps({
                    "schema_version": 2, "corpus_root": str(path), "profile": "plain:fake",
                    "embedding_payload_policy": build._embedding_payload_policy(),
                    "chunk_policy": saved}), encoding="utf-8")
                before = {p.name: p.read_bytes() for p in path.iterdir()}
                with self.assertRaisesRegex(ValueError, "chunk policy changed or is unknown"):
                    build.build_index(path, path, enrich=False, batch_size=1, max_files=1)
                self.assertEqual(before, {p.name: p.read_bytes() for p in path.iterdir()})
            build._write_meta(path, path, "plain:fake")
            self.assertEqual(build._read_meta(path)["chunk_policy"], build._chunk_policy())
            self.assertEqual(build._read_meta(path)["embedding_payload_policy"], build._embedding_payload_policy())


if __name__ == "__main__":
    unittest.main()
