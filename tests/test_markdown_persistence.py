"""Markdown policy migration and zero-node documents in disposable offline stores."""
from types import SimpleNamespace
from unittest.mock import patch

from llama_index.core.bridge.pydantic import PrivateAttr
from llama_index.core.schema import Document, NodeRelationship

from test_markdown_rag import OfflineCase, CountingEmbedding


class TokenCountingEmbedding(CountingEmbedding):
    max_length: int = 100
    _model: object = PrivateAttr(default=None)


class MarkdownPersistenceTests(OfflineCase):
    def test_frontmatter_only_noop_owners_reload_and_body_transitions(self):
        text = "---\nowner: a\nnotes: " + "yaml " * 1000 + "\n---\n\n"
        path = self.write("nested/meta.md", text)
        stats = self.build()
        self.assertEqual(stats["frontmatter_only_processed"], 1)
        self.assertEqual(self.embed._calls, 0)
        self.assert_nodes([])
        manifest = self.manifest()
        did = next(iter(manifest["documents"]))
        self.assertEqual(manifest["documents"][did]["node_ids"], [])
        self.assertEqual(self.load().docstore.docs[did].text, text)
        stats = self.build(roots=[self.root, self.root / "nested"])
        self.assertEqual(stats["skipped"], 1)
        self.assertEqual(stats["frontmatter_only_processed"], 0)
        self.assertEqual(len(self.manifest()["documents"][did]["owners"]), 2)
        self.assertEqual(self.embed._calls, 0)
        self.assert_nodes([])
        path.write_text(text + "# Actual heading\nUseful body.", encoding="utf-8")
        self.build()
        index = self.load()
        nodes = [n for n in index.docstore.docs.values() if not isinstance(n, Document)]
        self.assertTrue(nodes)
        self.assertTrue(all(n.metadata["heading_path"] == ["Actual heading"] for n in nodes))
        self.assertTrue(all("yaml yaml" not in n.text for n in nodes))
        self.assertTrue(all(n.metadata["char_start"] >= len(text) - 1 for n in nodes))
        path.write_text(text, encoding="utf-8")
        self.build()
        self.assert_nodes([])
        self.assertEqual(self.load().docstore.docs[did].text, text)

    def test_old_policy_cannot_silently_noop(self):
        self.write(text="---\nstatus: Final\n---\n# Body\ntext\n")
        for policy in ("markdown-v1", "markdown-v2-frontmatter-tables"):
            with self.subTest(policy=policy):
                self.idx = self.tmp / policy
                with patch("docs.scripts.build_index.SPLITTER_POLICY", policy):
                    self.build()
                before, calls = self.snapshot(), self.embed._calls
                with self.assertRaisesRegex(ValueError, "structural signature mismatch"):
                    self.build()
                self.assertEqual(self.snapshot(), before)
                self.assertEqual(self.embed._calls, calls)

    def test_ids_metadata_and_source_relationship_survive_reload_and_rebuild(self):
        self.write(text="---\nstatus: Final\n---\n# Body\n|A|B|\n|-|-|\n" + "|data|value|\n" * 20)
        self.build()
        first = self.manifest()
        nodes = [n for n in self.load().docstore.docs.values() if not isinstance(n, Document)]
        did = next(iter(first["documents"]))
        self.assertTrue(nodes)
        for n in nodes:
            self.assertEqual(n.relationships[NodeRelationship.SOURCE].node_id, did)
            self.assertTrue({"body_start", "table_start", "table_header_end", "source_prefix_chars",
                             "table_row_fragment"} <= set(n.excluded_embed_metadata_keys))
        # Same source identity in a separate store gets the same deterministic IDs.
        from docs.scripts.build_index import build_index
        build_index([self.root], self.tmp / "second-index", exclusions=[], embed_model=self.embed)
        self.assertEqual(first["documents"], self.manifest(self.tmp / "second-index")["documents"])
        calls = self.embed._calls
        self.assertEqual(self.build()["skipped"], 1)
        self.assertEqual(calls, self.embed._calls)

    def test_token_overflow_is_reported_before_embedding_any_node(self):
        self.write(text="# Very long contextual heading " + "name " * 80 + "\nsmall body\n")
        self.embed = TokenCountingEmbedding(model_name="test-counting")
        self.embed._model = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda text, **kw: list(text)),
                                            max_seq_length=100, prompts={"text": ""})
        stats = self.build()
        self.assertFalse(stats["complete"])
        self.assertIn("embedding payload", stats["errors"][0])
        self.assertIn("no embedding attempted", stats["errors"][0])
        self.assertEqual(self.embed._calls, 0)
        self.assertEqual(self.manifest()["documents"], {})

    def test_carried_parent_source_and_provenance_reload_without_extra_vectors(self):
        text = "# Parent\n\n## Child\nActual short answer.\n"
        self.write(text=text)
        self.build()
        manifest = self.manifest()
        did = next(iter(manifest["documents"]))
        ids = manifest["documents"][did]["node_ids"]
        self.assertEqual(len(ids), 1)
        index = self.load()
        node = index.docstore.docs[ids[0]]
        self.assertEqual(index.docstore.docs[did].text, text)
        self.assertEqual(node.metadata["heading_path"], ["Parent", "Child"])
        self.assertEqual(node.metadata["leading_heading_spans"],
                         [{"char_start": 0, "char_end": 10, "heading_path": ["Parent"]}])
        self.assertEqual(text[node.metadata["char_start"]:node.metadata["char_end"]], text)
        self.assertIn("leading_heading_spans", node.excluded_embed_metadata_keys)
        self.assertEqual(node.relationships[NodeRelationship.SOURCE].node_id, did)
        calls = self.embed._calls
        self.assertEqual(self.build()["skipped"], 1)
        self.assertEqual(self.embed._calls, calls)
        self.assertEqual(self.manifest()["documents"][did]["node_ids"], ids)
