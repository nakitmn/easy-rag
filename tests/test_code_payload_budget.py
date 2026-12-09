"""Offline contract tests using synthetic sources, models and tokenizer.

This tokenizer intentionally expands one Unicode character to exercise overflow;
its counts are not evidence about a real model. Optional cached BGE tests live in
test_code_payload_sdk.py. No downloads, weights or inference are used.
"""
from __future__ import annotations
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
from unittest.mock import patch

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['PYTHON_DOTENV_DISABLED'] = '1'
REPO = Path(__file__).resolve().parents[1]
OUT = Path(tempfile.gettempdir())
sys.path[:0] = [str(REPO/'ast/scripts'),str(REPO)]
from llama_index.core.bridge.pydantic import Field, PrivateAttr
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms import MockLLM
from llama_index.core.schema import TextNode, MetadataMode, Document
from llama_index.core.extractors.interface import DEFAULT_NODE_TEXT_TEMPLATE
from common.embedding import EmbeddingBudgetError
from embedding_budget import validate_embedding_payload, EMBEDDING_PAYLOAD_POLICY
import ast_llamaindex
spec=importlib.util.spec_from_file_location('budget_code_build',REPO/'ast/scripts/build_index.py')
code=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=code
spec.loader.exec_module(code)
class ContractTokenizer:
    def encode(self, text, *, add_special_tokens=True, truncation=False):
        assert truncation is False
        ids = [1 for char in text for _ in range(20 if char == '\ufdfa' else 1)]
        return [0, *ids, 2] if add_special_tokens else ids

TOK = ContractTokenizer()
OVERFLOW = 'class Budget { string Value = "' + '\ufdfa' * 2400 + '"; }'
ENV={
    'RAG_NUM_WORKERS':'1','RAG_MAX_FILES':'','RAG_CHUNK_MAX_CHARS':'8000','RAG_NUM_KEYWORDS':'6','RAG_BATCH_SIZE':'2',
    'RAG_EMBED_MODEL':'BAAI/bge-m3','RAG_EMBED_DEVICE':'cpu','RAG_EMBED_DTYPE':'float32','RAG_EMBED_MAX_LENGTH':'8192','RAG_EMBED_BATCH_SIZE':'1',
    'RAG_ENRICHMENT_MODEL':'offline','RAG_ENRICHMENT_API_KEY':'fake','RAG_ENRICHMENT_BASE_URL':'http://invalid.local/v1',
    'RAG_ENRICHMENT_TEMPERATURE':'0.1','RAG_ENRICHMENT_CONTEXT_WINDOW':'16384','RAG_ENRICHMENT_ADDITIONAL_KWARGS':'{}',
    'RAG_ENRICHMENT_PREFLIGHT_TIMEOUT':'2','RAG_ENRICHMENT_REQUEST_TIMEOUT':'120','PYTHON_DOTENV_DISABLED':'1','HF_HUB_OFFLINE':'1',
}
PROOFS=[]


class TokenizedDouble(MockEmbedding):
    max_length: int = Field(default=8192)
    _model: object = PrivateAttr()
    _inputs: list = PrivateAttr(default_factory=list)

    def __init__(self):
        super().__init__(embed_dim=3,model_name='offline-budget-double')
        self._model=SimpleNamespace(tokenizer=TOK,max_seq_length=8192,prompts={'text':''})

    def _get_text_embedding(self,text):
        self._inputs.append(text)
        return [0.25,0.5,0.75]

    async def _aget_text_embedding(self,text):
        return self._get_text_embedding(text)


class LLMDouble(MockLLM):
    _calls: list = PrivateAttr(default_factory=list)
    _huge: bool = PrivateAttr(default=False)

    async def apredict(self,prompt,**kwargs):
        self._calls.append(prompt.format(**kwargs))
        if self._huge:
            return '\ufdfa'*2500
        return 'Fixture response.' if 'keywords' not in kwargs else 'Value'


def files_bytes(directory):
    return {p.name:p.read_bytes() for p in directory.iterdir() if p.is_file()}


class PayloadTests(unittest.TestCase):
    def setUp(self):
        stack=contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ,ENV,clear=True))
        stack.enter_context(patch('httpx.Client.send',side_effect=AssertionError('network forbidden')))
        stack.enter_context(patch('httpx.AsyncClient.send',side_effect=AssertionError('network forbidden')))
        stack.enter_context(patch('requests.sessions.Session.request',side_effect=AssertionError('network forbidden')))
        self.tmp=tempfile.TemporaryDirectory(dir=OUT)
        self.path=Path(self.tmp.name).resolve()
        assert self.path.is_relative_to(OUT.resolve())
        self.addCleanup(self.tmp.cleanup)
        self.root=self.path/'source'
        self.root.mkdir()
        self.idx=self.path/'store'
        self.file=self.root/'Widget.cs'
        self.file.write_text('class Widget { int Value; }',encoding='utf-8')
        self.embed=TokenizedDouble()
        self.llm=LLMDouble()
        stack.enter_context(patch.object(code,'build_embed_model',return_value=self.embed))
        stack.enter_context(patch.object(code,'build_enrichment_llm',return_value=self.llm))
        stack.enter_context(patch.object(code,'_ensure_enrichment_llm_alive',return_value=None))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def build(self,kind,enrich=False,**kwargs):
        if kind=='legacy':
            return code.build_index(self.root,self.idx,enrich=enrich,**kwargs)
        return code.build_sources_index([self.root],self.idx,exclusions=[],enrich=enrich,embed_model=self.embed,**kwargs)

    def test_synthetic_valid_csharp_overflows_before_llm_or_embedding(self):
        parser=ast_llamaindex._build_parser('tree_sitter_c_sharp')
        self.assertFalse(parser.parse(OVERFLOW.encode()).root_node.has_error)
        self.assertLess(len(OVERFLOW),8000)
        self.assertGreater(len(TOK.encode(OVERFLOW,add_special_tokens=True,truncation=False)),8192)
        doc=Document(text=OVERFLOW,metadata={'file_path':'Budget.cs','file_name':'Budget.cs','kind':'code'})
        for enrich in (False,True):
            extractors=ast_llamaindex._build_extractors(self.llm,1,6) if enrich else ()
            with code.EnrichmentSession() as session:
                session.set_llm(self.llm if enrich else None)
                with self.assertRaisesRegex(EmbeddingBudgetError,r'before-enrichment.*file=.*Budget.cs.*source=\[0:\d+\).*tokens=\d+.*limit=8192'):
                    code._prepare_code_nodes([doc],ast_llamaindex._build_splitter('.cs'),extractors,self.embed,session)
        self.assertEqual(self.llm._calls,[])
        self.assertEqual(self.embed._inputs,[])

    def test_plain_and_enriched_production_modes_reject_raw_overflow_and_preserve_store_then_resume(self):
        for mode in ('legacy','sources'):
            for enrich in (False,True):
                with self.subTest(mode=mode,enrich=enrich):
                    self.idx=self.path/f'{mode}-{enrich}'
                    self.file.write_text('class Widget { int Value; }',encoding='utf-8')
                    first=self.build(mode,enrich)
                    self.assertTrue(first['complete'])
                    before=files_bytes(self.idx)
                    old_data=json.loads(before['docstore.json'])
                    old_vectors=json.loads(before['default__vector_store.json'])
                    self.embed._inputs.clear();self.llm._calls.clear()
                    self.file.write_text(OVERFLOW,encoding='utf-8')
                    with self.assertRaises(EmbeddingBudgetError):
                        self.build(mode,enrich)
                    self.assertEqual(files_bytes(self.idx),before)
                    self.assertEqual(self.embed._inputs,[])
                    self.assertEqual(self.llm._calls,[])
                    self.assertEqual(json.loads((self.idx/'docstore.json').read_text()),old_data)
                    self.assertEqual(json.loads((self.idx/'default__vector_store.json').read_text()),old_vectors)
                    self.file.write_text('class Widget { int Value; int Changed; }',encoding='utf-8')
                    resumed=self.build(mode,enrich)
                    self.assertTrue(resumed['complete'])
                    self.assertEqual(len(self.embed._inputs),1)
                    self.assertNotEqual(files_bytes(self.idx)['docstore.json'],before['docstore.json'])
                    self.embed._inputs.clear();self.llm._calls.clear()
                    no_op=self.build(mode,enrich)
                    self.assertTrue(no_op['complete'])
                    self.assertEqual(self.embed._inputs,[])
                    self.assertEqual(self.llm._calls,[])
                    PROOFS.append({'mode':mode,'enrich':enrich,'raw_overflow_preserved_all_store_bytes':True,
                        'doc_node_vector_ids_unchanged_on_failure':True,'resume':True,'no_op_no_calls':True})

    def test_response_overflow_rejected_after_llm_before_embedding_or_replacement(self):
        for mode in ('legacy','sources'):
            self.idx=self.path/f'{mode}-response'
            self.file.write_text('class Widget { int Value; }',encoding='utf-8')
            self.build(mode,True)
            before=files_bytes(self.idx)
            self.file.write_text('class Widget { int Value; int Changed; }',encoding='utf-8')
            self.llm._huge=True
            self.embed._inputs.clear();self.llm._calls.clear()
            with self.assertRaisesRegex(EmbeddingBudgetError,'before-embedding'):
                self.build(mode,True)
            self.assertEqual(len(self.llm._calls),2)
            self.assertEqual(self.embed._inputs,[])
            self.assertEqual(files_bytes(self.idx),before)
            self.llm._huge=False
            self.assertTrue(self.build(mode,True)['complete'])
            PROOFS.append({'mode':mode,'response_overflow_preserved_all_store_bytes':True,
                           'llm_fixture_calls_before_refusal':2,'embedding_calls_before_refusal':0,'resume':True})

    def test_actual_payload_metadata_scope_headers_prompt_and_special_tokens_at_limit(self):
        node=TextNode(text='class C { int Value; }',metadata={'file_path':'C.cs','kind':'code',
            'code_context':'namespace N / class C / field Rows / operator +(C a, C b)',
            'section_summary':'Controlled fixture.','excerpt_keywords':'C, Value'})
        node.text_template=DEFAULT_NODE_TEXT_TEMPLATE
        code.HeaderMetadataTransform()([node])
        self.embed._model.prompts['text']='passage: '
        payload='passage: '+node.get_content(MetadataMode.EMBED)
        count=len(TOK.encode(payload,add_special_tokens=True,truncation=False))
        self.assertIn('// Chunk Part: 1/1',payload)
        self.assertIn('operator +(C a, C b)',payload)
        self.assertIn('section_summary: Controlled fixture.',payload)
        self.assertIn('excerpt_keywords: C, Value',payload)
        self.assertEqual(count,len(TOK.encode(payload,add_special_tokens=False,truncation=False))+2)
        self.embed.max_length=self.embed._model.max_seq_length=count
        validate_embedding_payload([node],self.embed,phase='edge')
        self.embed._model.max_seq_length=count-1
        with self.assertRaisesRegex(EmbeddingBudgetError,f'tokens={count}, limit={count-1}'):
            validate_embedding_payload([node],self.embed,phase='edge')

    def test_prior_batch_commit_survives_later_overflow_and_resume(self):
        for mode in ('legacy','sources'):
            self.idx=self.path/f'{mode}-batch'
            self.file.write_text('class Widget { int Value; }',encoding='utf-8')
            other=self.root/'Z.cs'
            other.write_text('class Z { int Old; }',encoding='utf-8')
            self.build(mode,False,batch_size=1)
            self.file.write_text('class Widget { int Value; int Changed; }',encoding='utf-8')
            other.write_text(OVERFLOW,encoding='utf-8')
            self.embed._inputs.clear()
            with self.assertRaises(EmbeddingBudgetError):
                self.build(mode,False,batch_size=1)
            self.assertEqual(len(self.embed._inputs),1)
            data=(self.idx/'docstore.json').read_text(encoding='utf-8')
            self.assertIn('Changed',data)
            self.assertIn('int Old;',data)
            self.assertNotIn('\ufdfa',data)
            other.write_text('class Z { int New; }',encoding='utf-8')
            self.embed._inputs.clear()
            self.assertTrue(self.build(mode,False,batch_size=1)['complete'])
            self.assertEqual(len(self.embed._inputs),1)
            other.unlink()
            PROOFS.append({'mode':mode,'earlier_batch_committed':True,'overflow_doc_retained':True,'resume_only_changed_document':True})

    def test_unknown_legacy_policy_rejected_before_model_loading(self):
        self.build('legacy',False)
        meta=self.idx/'rag_meta.json'
        value=json.loads(meta.read_text(encoding='utf-8'))
        value.pop('embedding_payload_policy')
        meta.write_text(json.dumps(value),encoding='utf-8')
        before=files_bytes(self.idx)
        with patch.object(code,'build_embed_model',side_effect=AssertionError('model must not load')):
            with self.assertRaisesRegex(ValueError,'payload policy'):
                self.build('legacy',False)
        self.assertEqual(files_bytes(self.idx),before)

    def test_changed_legacy_max_length_is_not_an_unchanged_document_bypass(self):
        self.build('legacy',False)
        before=files_bytes(self.idx)
        with patch.dict(os.environ,{'RAG_EMBED_MAX_LENGTH':'4096'}):
            with patch.object(code,'build_embed_model',side_effect=AssertionError('model must not load')):
                with self.assertRaisesRegex(ValueError,'payload policy'):
                    self.build('legacy',False)
        self.assertEqual(files_bytes(self.idx),before)

    def test_broken_huggingface_adapter_fails_closed(self):
        broken=SimpleNamespace(_model=None,class_name=lambda:'HuggingFaceEmbedding')
        with self.assertRaisesRegex(EmbeddingBudgetError,'missing HuggingFace'):
            validate_embedding_payload([TextNode(text='code')],broken,phase='edge')

    def test_ordinary_file_failure_preserves_old_document_and_partial_success_prune_gate(self):
        for mode in ('legacy','sources'):
            self.idx=self.path/f'{mode}-ordinary-failure'
            self.file.write_text('class Widget { int Value; }',encoding='utf-8')
            other=self.root/'Z.cs'
            other.write_text('class Z { int Old; }',encoding='utf-8')
            obsolete=self.root/'Removed.cs'
            obsolete.write_text('class Removed { int KeepOnFailure; }',encoding='utf-8')
            self.build(mode,False)
            obsolete.unlink()
            self.file.write_text('class Widget { int Value; int Changed; }',encoding='utf-8')
            other.write_text('class Z { int Broken; }',encoding='utf-8')
            real=code._prepare_code_nodes
            def selective(documents,*args,**kwargs):
                if any('Broken' in doc.text for doc in documents):
                    raise ValueError('controlled ordinary preparation failure')
                return real(documents,*args,**kwargs)
            with patch.object(code,'_prepare_code_nodes',side_effect=selective):
                result=self.build(mode,False,**({'prune':True} if mode=='legacy' else {}))
            self.assertFalse(result['complete'])
            self.assertTrue(result['prune_skipped'])
            data=(self.idx/'docstore.json').read_text(encoding='utf-8')
            self.assertIn('int Old;',data)
            self.assertIn('Changed',data)
            self.assertIn('KeepOnFailure',data)
            self.assertNotIn('Broken',data)
            other.write_text('class Z { int New; }',encoding='utf-8')
            result=self.build(mode,False,**({'prune':True} if mode=='legacy' else {}))
            self.assertTrue(result['complete'])
            data=(self.idx/'docstore.json').read_text(encoding='utf-8')
            self.assertNotIn('KeepOnFailure',data)
            other.unlink()
            PROOFS.append({'mode':mode,'ordinary_failure_old_document_retained':True,
                           'successful_peer_committed':True,'prune_blocked_until_successful_resume':True})


if __name__ == '__main__':
    unittest.main(verbosity=2)
