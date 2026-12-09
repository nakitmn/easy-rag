"""Semantic assertions for review findings, beyond raw coverage and length checks."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llama_index.core.schema import Document
from docs.scripts.markdown_splitter import MarkdownSplitter, frontmatter_end


class StructuralPackingTests(unittest.TestCase):
    def split(self, text, budget):
        return MarkdownSplitter(max_chars=budget)([Document(text=text, metadata={"file_path": "fixture.md"})])

    def assert_contract(self, text, nodes, budget):
        cursor = frontmatter_end(text)
        for n in nodes:
            m = n.metadata
            self.assertEqual(m["char_start"], cursor)
            raw = n.text[m["source_prefix_chars"]:len(n.text) - m["source_suffix_chars"]]
            self.assertEqual(raw, text[cursor:m["char_end"]])
            self.assertLessEqual(len(n.text) - m["context_prefix_chars"], budget)
            cursor = m["char_end"]
        self.assertEqual(cursor, len(text))

    def test_exact_full_table_continuation_does_not_strand_blank_tail(self):
        for budget, rows in ((160, 28), (6000, 1196)):
            text = "| a | b |\n|---|---|\n" + "| x | y |\n" * rows + "\n"
            with self.subTest(budget=budget):
                nodes = self.split(text, budget)
                self.assert_contract(text, nodes, budget)
                self.assertTrue(all(text[n.metadata["char_start"]:n.metadata["char_end"]].strip()
                                    for n in nodes), "whitespace is archived once with table content, not embedded alone")

    def test_boundary_fence_has_code_in_every_retrieval_part(self):
        for budget, size in ((160, 145), (6000, 5985)):
            text = "```csharp\n" + "x" * size + "\n````\n"
            with self.subTest(budget=budget):
                nodes = self.split(text, budget)
                self.assert_contract(text, nodes, budget)
                for n in nodes:
                    raw = text[n.metadata["char_start"]:n.metadata["char_end"]]
                    self.assertIn("x", raw, "an opener/close alone is not a useful code retrieval part")

    def test_empty_parent_is_carried_with_child_body(self):
        text = "# Parent\n\n## Child\nActual answer.\n"
        nodes = self.split(text, 160)
        self.assert_contract(text, nodes, 160)
        self.assertEqual(len(nodes), 1)
        self.assertEqual(nodes[0].metadata["heading_path"], ["Parent", "Child"])
        self.assertIn("# Parent\n", nodes[0].text)
        self.assertIn("Actual answer.", nodes[0].text)

    def test_multiple_empty_levels_and_siblings_keep_true_hierarchy_and_provenance(self):
        text = "# A\n\n## B\n\n### C\nanswer C\n\n### D\nanswer D\n\n# E\nanswer E\n"
        nodes = self.split(text, 160)
        self.assert_contract(text, nodes, 160)
        self.assertEqual([n.metadata["heading_path"] for n in nodes], [["A", "B", "C"], ["A", "B", "D"], ["E"]])
        spans = nodes[0].metadata["leading_heading_spans"]
        self.assertEqual([s["heading_path"] for s in spans], [["A"], ["A", "B"]])
        self.assertEqual("".join(text[s["char_start"]:s["char_end"]] for s in spans), "# A\n\n## B\n\n")
        self.assertEqual(nodes[1].metadata["leading_heading_spans"], [])
        self.assertIn("leading_heading_spans", nodes[0].excluded_embed_metadata_keys)

    def test_setext_parents_frontmatter_and_protected_headings(self):
        text = "---\nstatus: Final\n---\nParent\n======\n\nChild\n-----\n```text\n# real code content\n```\n"
        nodes = self.split(text, 160)
        self.assert_contract(text, nodes, 160)
        self.assertEqual(len(nodes), 1)
        self.assertEqual(nodes[0].metadata["heading_path"], ["Parent", "Child"])
        self.assertNotIn("status: Final", nodes[0].text)
        self.assertIn("Parent\n======", nodes[0].text)
        self.assertIn("# real code content", nodes[0].text)

    def test_heading_only_documents_leaves_and_short_answers_are_retained(self):
        for text, paths in (("# Single leaf\n", [["Single leaf"]]),
                            ("# A\n## B\n### C\n", [["A", "B", "C"]]),
                            ("# Root\n## Empty leaf\n## Answer\nYes.\n", [["Root", "Empty leaf"], ["Root", "Answer"]]),
                            ("# Tests that pin it\nNone (rule 36 of the rulebook).\n## Child\nDetails.\n",
                             [["Tests that pin it"], ["Tests that pin it", "Child"]])):
            with self.subTest(text=text):
                nodes = self.split(text, 160)
                self.assert_contract(text, nodes, 160)
                self.assertEqual([n.metadata["heading_path"] for n in nodes], paths)
        self.assertEqual(self.split("---\nowner: a\n---\n\n", 1), [])

    def test_parent_prelude_shares_budget_with_long_prose_fence_and_table_body(self):
        for budget in (160, 6000):
            for body in ("body " * (budget // 4), "```csharp\n" + "x" * (budget - 15) + "\n````\n",
                         "| key | owner |\n|---|---|\n" + "| value | runtime |\n" * (budget // 10)):
                text = "# Parent\n\n## Child\n\n" + body
                with self.subTest(budget=budget, body=body[:20]):
                    nodes = self.split(text, budget)
                    self.assert_contract(text, nodes, budget)
                    self.assertTrue(all(n.metadata["heading_path"] == ["Parent", "Child"] for n in nodes))
                    self.assertTrue(any(word in nodes[0].text for word in ("body", "xxx", "runtime")))
                    self.assertEqual(nodes[0].metadata["leading_heading_spans"][0]["heading_path"], ["Parent"])

    def test_varied_fences_and_blank_tails_have_actual_body_in_each_part(self):
        for marker, closer in (("```", "````"), ("~~~~", "~~~~~~")):
            for tail in ("", "\n\n"):
                for closed in (True, False):
                    text = marker + "csharp\n" + "return cache.Get(id);\n" * 25 + (closer + "\n" if closed else "") + tail
                    nodes = self.split(text, 160)
                    self.assert_contract(text, nodes, 160)
                    self.assertTrue(all("cache.Get" in text[n.metadata["char_start"]:n.metadata["char_end"]]
                                        for n in nodes))
                    self.assertEqual(nodes[-1].metadata["fence_synthetic_close"], not closed)

    def test_table_blank_tails_and_following_section_keep_rows_in_every_part(self):
        for blanks in (1, 2, 9):
            for next_section in ("", "# Next\nUseful answer.\n"):
                text = "| a | b |\n|---|---|\n" + "| x | y |\n" * 28 + "\n" * blanks + next_section
                nodes = self.split(text, 160)
                self.assert_contract(text, nodes, 160)
                self.assertTrue(all(n.text[n.metadata["source_prefix_chars"]:len(n.text) - n.metadata["source_suffix_chars"]].strip()
                                    for n in nodes))
                table_nodes = nodes[:-1] if next_section else nodes
                self.assertTrue(all("| x | y |" in text[n.metadata["char_start"]:n.metadata["char_end"]] for n in table_nodes))

    def test_one_row_tail_rebalances_as_explicit_row_fragments(self):
        text = "| a | b |\n|---|---|\n| " + "v" * 79 + " | x |\n\n"
        nodes = self.split(text, 100)
        self.assert_contract(text, nodes, 100)
        self.assertTrue(all("v" in text[n.metadata["char_start"]:n.metadata["char_end"]] for n in nodes))
        self.assertTrue(all("[Table row fragment;" in n.text for n in nodes if n.metadata["table_row_fragment"]))

    def test_fence_boundary_sweep_preserves_body_and_source_in_each_part(self):
        for budget in (96, 159, 160, 161, 6000):
            for delta in range(-24, 25, 4):
                for closer in ("```", "````", "`````"):
                    text = "```csharp\n" + "x" * (budget + delta) + "\n" + closer + "\n\n"
                    with self.subTest(budget=budget, delta=delta, closer=closer):
                        nodes = self.split(text, budget)
                        self.assert_contract(text, nodes, budget)
                        self.assertTrue(all("x" in text[n.metadata["char_start"]:n.metadata["char_end"]] for n in nodes))

    def test_table_boundary_sweep_preserves_data_rows_and_trailing_source(self):
        for budget in (96, 159, 160, 161, 6000):
            rows_at_two_parts = (2 * budget - 40) // 10
            for rows in range(max(1, rows_at_two_parts - 3), rows_at_two_parts + 4):
                for blanks in (1, 2, 4):
                    text = "| a | b |\n|---|---|\n" + "| x | y |\n" * rows + "\n" * blanks
                    with self.subTest(budget=budget, rows=rows, blanks=blanks):
                        nodes = self.split(text, budget)
                        self.assert_contract(text, nodes, budget)
                        self.assertTrue(all("| x | y |" in text[n.metadata["char_start"]:n.metadata["char_end"]] for n in nodes))


if __name__ == "__main__":
    unittest.main()
