"""Deterministic Markdown semantic regressions; no model, index or source writes."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llama_index.core.schema import Document
from docs.scripts.markdown_splitter import MarkdownSplitter, frontmatter_end
from docs.scripts.embedding_budget import validate_embedding_payload


class MarkdownSemanticsTests(unittest.TestCase):
    def split(self, text, budget=160):
        return MarkdownSplitter(max_chars=budget)([Document(text=text, metadata={"file_path": "fixture.md"})])

    def assert_source(self, text, nodes, budget):
        cursor = frontmatter_end(text)
        for node in nodes:
            m = node.metadata
            self.assertEqual(m["char_start"], cursor)
            stop = len(node.text) - m["source_suffix_chars"]
            raw = node.text[m["source_prefix_chars"]:stop]
            self.assertEqual(raw, text[cursor:m["char_end"]])
            self.assertLessEqual(len(node.text) - m["context_prefix_chars"], budget)
            cursor = m["char_end"]
        self.assertEqual(cursor, len(text))

    def test_opening_frontmatter_archived_outside_body_sections(self):
        text = '---\nowner: "Olya"\nstatus: "Final"\n---\n\n# Setup\nInstall the editor.\n'
        nodes = self.split(text)
        self.assertEqual(len(nodes), 1)
        self.assertEqual(nodes[0].metadata["heading_path"], ["Setup"])
        self.assert_source(text, nodes, 160)

    def test_long_table_continuations_repeat_exact_column_schema(self):
        schema = "| What | owner | writes | reads |\n| --- | --- | --- | --- |\n"
        text = "# State\n" + schema + "".join(f"| Position{i} | Rigidbody | transform | input |\n" for i in range(12))
        nodes = self.split(text)
        continuations = [n for n in nodes if n.metadata["char_start"] >= text.index("| Position")]
        self.assertTrue(continuations)
        for node in continuations:
            self.assertIn(schema, node.text[:node.metadata["source_prefix_chars"]])
        self.assert_source(text, nodes, 160)

    def test_frontmatter_bom_line_endings_huge_yaml_and_empty_body(self):
        for newline in ("\n", "\r\n", "\r"):
            text = newline.join(["\ufeff---", 'title: "Title"', "notes: |", "  # not a heading",
                                 "  " + "yaml " * 1000, "...", "", "# Body", "Useful text.", ""])
            nodes = self.split(text, 80)
            self.assertTrue(nodes)
            self.assertEqual(nodes[0].metadata["heading_path"], ["Body"])
            self.assertNotIn("yaml", "".join(n.text for n in nodes))
            self.assert_source(text, nodes, 80)
        for text in ("---\n---", "---\nowner: a\n---\n\n", "\ufeff---\r\nowner: a\r\n...\r\n"):
            self.assertEqual(self.split(text, 1), [])

    def test_invalid_unclosed_nonopening_yaml_is_ordinary_markdown(self):
        cases = ["---\nowner: [bad\n---\n# Body\ntext", "---\nowner: x\n# Body\ntext",
                 "---\n- a\n- b\n---\n# Body\ntext", "intro\n---\nowner: x\n---\n# Body\ntext",
                 "\n---\nowner: x\n---\n# Body\ntext"]
        for text in cases:
            with self.subTest(text=text):
                self.assertEqual(frontmatter_end(text), 0)
                self.assert_source(text, self.split(text), 160)

    def test_real_setext_rules_and_fenced_yaml_or_tables(self):
        text = ("Title\n=====\nbody\n\n---\n\n***\n\nSubtitle\n---\nbody\n"
                "```yaml\n---\nstatus: Final\n---\n| H | V |\n|---|---|\n|a|b|\n```\n"
                "~~~md\n# protected\n| H | V |\n|---|---|\n|a|b|\n~~~\n# Last\nend")
        nodes = self.split(text, 90)
        self.assert_source(text, nodes, 90)
        self.assertEqual({tuple(n.metadata["heading_path"]) for n in nodes},
                         {("Title",), ("Title", "Subtitle"), ("Last",)})
        self.assertFalse(any(n.metadata["table_start"] is not None for n in nodes))

    def test_whole_tables_and_independent_sections(self):
        schema1 = "| Object | Owner |\n| :--- | ---: |\n"
        schema2 = "Name | Value\n--- | ---\n"
        text = "# A\ntext\n" + schema1 + "| p | physics |\n\n# B\n" + schema2 + "n | v\n"
        nodes = self.split(text, 100)
        self.assert_source(text, nodes, 100)
        tables = [n for n in nodes if schema1 in n.text or schema2 in n.text]
        self.assertEqual(len(tables), 2)
        self.assertEqual([n.metadata["heading_path"] for n in tables], [["A"], ["B"]])
        self.assertTrue(all(not n.metadata["table_continuation"] for n in tables))

    def test_escaped_pipes_and_non_table_text(self):
        schema = "| A\\|B | C |\n| --- | :---: |\n"
        text = schema + "".join("| x\\|y | <br>z |\n" for _ in range(20))
        nodes = self.split(text, 100)
        self.assert_source(text, nodes, 100)
        self.assertTrue(any(n.metadata["table_continuation"] for n in nodes))
        for text in ("a\\|b\n---\\|---\nbody", "a|b\n---|wrong\nx|y", "a|b\n---\nx|y",
                     "    a|b\n    ---|---\n    x|y", "a|b|c\n---|---\nx|y"):
            nodes = self.split(text, 100)
            self.assertFalse(any(n.metadata["table_start"] is not None for n in nodes))
            self.assert_source(text, nodes, 100)

    def test_table_sizes_row_fragments_and_no_schema_only_chunk(self):
        schema = "| A | B |\n|---|---|\n"
        text = schema + "| " + "x" * 450 + " | last |\n| next | value |\n"
        for budget in (100, 101, 120, len(text), len(text) + 1):
            nodes = self.split(text, budget)
            self.assert_source(text, nodes, budget)
            for n in nodes:
                m = n.metadata
                if m["table_continuation"]:
                    self.assertIn(schema, n.text[:m["source_prefix_chars"]])
                self.assertNotEqual(text[m["char_start"]:m["char_end"]], schema)
        fragments = self.split(text, 100)
        self.assertTrue(any(n.metadata["table_row_fragment"] for n in fragments))
        self.assertTrue(all("[Table row fragment;" in n.text for n in fragments
                            if n.metadata["table_row_fragment"]))
        self.assertTrue(any("[Table row fragment; column 1;" in n.text for n in fragments))
        with self.assertRaisesRegex(ValueError, r"table schema.*fixture.md source \[0:"):
            self.split(text, len(schema))

    def test_fence_wrappers_and_atomic_context_limits(self):
        for marker in ("```", "~~~~"):
            for closed in (True, False):
                text = marker + "python\n" + "x" * 400 + "\n" + (marker + "\n" if closed else "")
                nodes = self.split(text, 65)
                self.assert_source(text, nodes, 65)
                self.assertTrue(nodes[1].metadata["fence_continuation"])
                self.assertEqual(nodes[-1].metadata["fence_synthetic_close"], not closed)
        with self.assertRaisesRegex(ValueError, "fence.*budget"):
            self.split("```" + "long-language" * 20 + "\nbody\n```", 20)

    def test_large_table_keeps_leading_heading_and_trailing_blank_with_content(self):
        text = "# A\n\n| key | owner |\n| --- | --- |\n" + "| item | runtime |\n" * 40 + "\n# B\nbody\n"
        nodes = self.split(text, 160)
        self.assert_source(text, nodes, 160)
        self.assertTrue(all(text[n.metadata["char_start"]:n.metadata["char_end"]].strip()
                            for n in nodes))
        self.assertIn("| item | runtime |", nodes[0].text)
        self.assertTrue(all(n.metadata["heading_path"] == ["A"] for n in nodes[:-1]))
        self.assertEqual(nodes[-1].metadata["heading_path"], ["B"])

    def test_table_does_not_force_preceding_prose_into_fragment_context(self):
        text = "p" * 100 + "\n| key | owner |\n| --- | --- |\n" + ("| " + "v" * 95 + " | x |\n") * 6
        nodes = self.split(text, 160)
        self.assert_source(text, nodes, 160)
        self.assertFalse(any(n.metadata["table_row_fragment"] for n in nodes))

    def test_full_embedding_payload_counts_metadata_prompt_and_special_tokens(self):
        node = self.split("# Title\nbody")[0]
        tokenizer = SimpleNamespace(encode=Mock(side_effect=lambda text, **kw: list(text) + [1, 2]))
        model = SimpleNamespace(_model=SimpleNamespace(tokenizer=tokenizer, max_seq_length=10000,
                                                      prompts={"text": "instruction: "}), max_length=10)
        with self.assertRaisesRegex(ValueError, "tokens exceeds 10.*fixture.md source"):
            validate_embedding_payload([node], model)
        text = tokenizer.encode.call_args.args[0]
        self.assertTrue(text.startswith("instruction: "))
        self.assertIn("kind: docs", text)
        self.assertIn("File: fixture.md", text)
        self.assertEqual(tokenizer.encode.call_args.kwargs, {"add_special_tokens": True, "truncation": False})
        model.max_length = len(text) + 2
        validate_embedding_payload([node], model)


if __name__ == "__main__":
    unittest.main()
