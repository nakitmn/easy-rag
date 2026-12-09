"""Offline input/response plumbing regressions; no model-quality assertions."""
import asyncio
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / 'ast/scripts'), str(REPO)]
from llama_index.core.llms import MockLLM
from llama_index.core.bridge.pydantic import PrivateAttr
from llama_index.core.schema import TextNode, MetadataMode
from code_extractors import CodeSummaryExtractor, CodeKeywordExtractor, render_code_context
from enrichment_prompts import CODE_SUMMARY_PROMPT, CODE_KEYWORDS_PROMPT
with patch('dotenv.load_dotenv', return_value=False):
    from ast_llamaindex import _build_extractors


class CaptureLLM(MockLLM):
    _calls: list = PrivateAttr(default_factory=list)
    _responses: list = PrivateAttr(default_factory=list)

    async def apredict(self, prompt, **kwargs):
        self._calls.append(prompt.format(**kwargs))
        return self._responses.pop(0)


class ContractTests(unittest.TestCase):
    def test_real_chain_excludes_generated_and_file_metadata_and_keeps_scope(self):
        async def run():
            llm = CaptureLLM()
            llm._responses = ['Controlled summary fixture.', 'Subjects, ReadCandidates']
            summary, keywords = _build_extractors(llm, 1, 6)
            summary.show_progress = keywords.show_progress = False
            node = TextNode(text='void ReadCandidates() { _candidates.Clear(); }', metadata={
                'file_path': 'InventedCameraTransitions.cs', 'file_name': 'Invented.cs',
                'kind': 'code', 'code_context': 'namespace N / class Subjects',
                'section_summary': 'StaleInventedBehavior',
                'excerpt_keywords': 'StaleInventedKeyword', 'arbitrary': 'MetadataPoison',
            })
            raw, before = node.text, dict(node.metadata)
            await summary.aprocess_nodes([node])
            # BaseExtractor really rewrites text_template before the next stage.
            self.assertIn('[Excerpt from document]', node.text_template)
            await keywords.aprocess_nodes([node])
            for prompt in llm._calls:
                for poison in ('InventedCameraTransitions', 'Invented.cs',
                               'StaleInvented', 'MetadataPoison', 'Controlled summary fixture.'):
                    self.assertNotIn(poison, prompt)
                self.assertIn(raw, prompt)
                self.assertIn('namespace N / class Subjects', prompt)
            self.assertEqual(node.text, raw)
            self.assertEqual(node.metadata['file_path'], before['file_path'])
            self.assertEqual(node.metadata['section_summary'], 'Controlled summary fixture.')
            # A source-backed enclosing type remains a valid keyword even when
            # its declaration is outside this raw continuation.
            self.assertEqual(node.metadata['excerpt_keywords'], 'Subjects, ReadCandidates')
            self.assertIn('Controlled summary fixture.', node.get_content(MetadataMode.EMBED))
            self.assertIsInstance(summary, CodeSummaryExtractor)
            self.assertIsInstance(keywords, CodeKeywordExtractor)
            self.assertNotEqual(summary.class_name(), 'SummaryExtractor')
            self.assertNotEqual(keywords.class_name(), 'KeywordExtractor')
        asyncio.run(run())

    def test_service_fragment_is_preserved_without_metadata_inference(self):
        for raw in ('}', 'namespace N', 'using UnityEngine;', '// comment only'):
            node = TextNode(text=raw, metadata={'file_name': 'FramingTracking.cs'})
            result = render_code_context(node)
            self.assertTrue(result.endswith('Source fragment:\n' + raw))
            self.assertNotIn('FramingTracking', result)
            self.assertIn('behavior cannot be determined', CODE_SUMMARY_PROMPT)

    def test_source_unicode_whitespace_and_metadata_like_comments_are_preserved(self):
        raw = '// section_summary: actual source comment\r\nvoid Прочитать() {\r\n}\n'
        node = TextNode(text=raw, text_template='POISON {metadata_str} {content}',
                        metadata={'file_name': 'Injected.cs'})
        self.assertTrue(render_code_context(node).endswith(raw))
        self.assertNotIn('POISON', render_code_context(node))

    def test_empty_summary_fails_with_node_diagnostic(self):
        async def run():
            llm = CaptureLLM()
            llm._responses = ['   ']
            summary = CodeSummaryExtractor(llm=llm, summaries=['self'],
                prompt_template=CODE_SUMMARY_PROMPT, show_progress=False)
            node = TextNode(id_='diagnostic-node', text='class Data { int Value; }')
            with self.assertRaisesRegex(ValueError, 'Empty code summary response.*diagnostic-node'):
                await summary.aprocess_nodes([node])
            self.assertNotIn('section_summary', node.metadata)
        asyncio.run(run())

    def test_empty_keyword_list_is_allowed_without_fabrication(self):
        async def run():
            llm = CaptureLLM()
            llm._responses = ['']
            keywords = CodeKeywordExtractor(llm=llm, keywords=6,
                prompt_template=CODE_KEYWORDS_PROMPT, show_progress=False)
            node = TextNode(text='}')
            self.assertEqual(await keywords.aextract([node]), [{'excerpt_keywords': ''}])
        asyncio.run(run())

    def test_opaque_member_families_and_nontext_nodes_keep_source_projection(self):
        from llama_index.core.schema import Node

        async def run():
            raw = '// section_summary: actual source\r\nvoid Прочитать() { /* café */ }\n'
            scope = ('namespace N / class Owner / field Rows / operator + / '
                     'conversion int / destructor C / indexer this / accessor get')
            node = TextNode(text=raw, metadata={
                'file_name': 'InventedBehavior.cs', 'code_context': scope,
                'section_summary': 'PriorGeneratedPoison'})
            llm = CaptureLLM()
            llm._responses = ['GeneratedPoison.', 'Owner, synonym']
            extractors = _build_extractors(llm, 1, 6)
            for extractor in extractors:
                extractor.show_progress = False
                await extractor.aprocess_nodes([node])
            for prompt in llm._calls:
                self.assertIn(raw, prompt)
                self.assertIn(scope, prompt)
                for poison in ('InventedBehavior', 'PriorGeneratedPoison', 'GeneratedPoison.'):
                    self.assertNotIn(poison, prompt)
            self.assertEqual(node.metadata['excerpt_keywords'], 'Owner, synonym')
            nontext = Node(text='resource text')
            count = len(llm._calls)
            self.assertEqual(await extractors[0]._agenerate_node_summary(nontext), '')
            self.assertEqual(await extractors[1]._aextract_keywords_from_node(nontext), {})
            self.assertEqual(len(llm._calls), count)

        asyncio.run(run())


if __name__ == '__main__':
    unittest.main(verbosity=2)
