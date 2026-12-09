"""Optional cached tokenizer and real SDK plumbing, without weights or inference.

An explicit RAG_TEST_TOKENIZER_JSON must point at an existing local tokenizer.json.
Otherwise discover only the local BGE cache. Absence/inaccessibility is a skip,
never a real-token pass. Ordinary deterministic contracts do not depend on cache.
"""
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import test_code_payload_budget as b
from llama_index.core.schema import TextNode, MetadataMode, Document
from llama_index.core.extractors.interface import DEFAULT_NODE_TEXT_TEMPLATE

EVIDENCE = {}

def cached_tokenizer_json():
    explicit = os.environ.get('RAG_TEST_TOKENIZER_JSON')
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise ValueError('RAG_TEST_TOKENIZER_JSON must name an existing tokenizer.json')
        return path
    local = os.environ.get('LOCALAPPDATA')
    if local:
        root = Path(local) / 'llama_index/llama_index/Cache/models--BAAI--bge-m3/snapshots'
        try:
            for path in sorted(root.glob('*/tokenizer.json')):
                if path.is_file():
                    with path.open('rb') as stream:
                        stream.read(1)
                    return path
        except (OSError, PermissionError):
            pass
    return None

class CachedTokenizerSDKTests(unittest.TestCase):
    # Repeat these contracts with real cached tokenization only when available.
    test_actual_cached_payload_limit = b.PayloadTests.test_actual_payload_metadata_scope_headers_prompt_and_special_tokens_at_limit
    test_actual_cached_unicode_refusal = b.PayloadTests.test_synthetic_valid_csharp_overflows_before_llm_or_embedding
    test_actual_cached_store_preservation_resume = b.PayloadTests.test_plain_and_enriched_production_modes_reject_raw_overflow_and_preserve_store_then_resume
    build = b.PayloadTests.build

    @classmethod
    def setUpClass(cls):
        path = cached_tokenizer_json()
        if path is None:
            raise unittest.SkipTest('No accessible cached BGE tokenizer; real-token checks not run')
        from transformers import AutoTokenizer
        global HuggingFaceEmbedding, Transformer, InputFormatter, torch
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        from sentence_transformers.base.modules.transformer import Transformer
        from sentence_transformers.base.modality import InputFormatter
        import torch
        # Local tokenizer plumbing only: no SentenceTransformer/HF model factory.
        cls.tokenizer = AutoTokenizer.from_pretrained(str(path.parent), local_files_only=True)

    def setUp(self):
        tokenizer_patch = patch.object(b, 'TOK', self.tokenizer)
        tokenizer_patch.start()
        self.addCleanup(tokenizer_patch.stop)
        b.PayloadTests.setUp(self)

    def test_guard_payload_matches_real_adapter_and_real_st_preprocess(self):
        # No model weights or forward/embedding: construct only processor plumbing.
        transformer=Transformer.__new__(Transformer);torch.nn.Module.__init__(transformer)
        transformer.model=torch.nn.Module();transformer.model.config=SimpleNamespace(model_type='xlm-roberta')
        transformer.processor=b.TOK;transformer.processing_kwargs={};transformer.can_flatten_inputs=False
        transformer.modality_config={'text':{'method':'forward','method_output_name':'last_hidden_state'}}
        transformer.input_formatter=InputFormatter('xlm-roberta',processor=b.TOK,supported_modalities=['text'])
        transformer.track_media_counts=False;transformer.transformer_task='feature-extraction'
        transformer.max_seq_length=8192;transformer.do_lower_case=False;transformer._prompt_length_mapping={}
        adapter=HuggingFaceEmbedding.model_construct(model_name='BAAI/bge-m3',max_length=8192,normalize=True,embed_batch_size=1)
        calls=[]
        class CaptureST:
            tokenizer=b.TOK;max_seq_length=8192;prompts={'text':'passage: '}
            def encode(self,inputs,**kwargs):
                calls.append((inputs,kwargs))
                raise StopIteration('stop before model execution')
        adapter._model=CaptureST();adapter._parallel_process=False
        node=TextNode(text='// Unicode комментарий\nclass C { string S = "\ufdfa"; }',metadata={'file_path':'C.cs','code_context':'field Rows / operator +(C a,C b)','section_summary':'Fixture response.','excerpt_keywords':'C, Rows'})
        node.text_template=DEFAULT_NODE_TEXT_TEMPLATE;b.code.HeaderMetadataTransform()([node])
        payload='passage: '+node.get_content(MetadataMode.EMBED)
        expected=b.TOK.encode(payload,add_special_tokens=True,truncation=False)
        b.validate_embedding_payload([node],adapter,phase='sdk-contract')
        with self.assertRaises(StopIteration):adapter._embed_with_retry.__wrapped__(adapter,[node.get_content(MetadataMode.EMBED)],prompt_name='text')
        self.assertEqual(calls[0][0],[node.get_content(MetadataMode.EMBED)]);self.assertEqual(calls[0][1]['prompt_name'],'text')
        features=transformer.preprocess(calls[0][0],prompt='passage: ')
        self.assertEqual(features['input_ids'][0].tolist(),expected)
        EVIDENCE['sdk_contract']={'checked_payload_sha256':hashlib.sha256(payload.encode()).hexdigest(),'tokens':len(expected),'token_ids_equal':True,'adapter_prompt_name':calls[0][1]['prompt_name'],'weights_loaded':False,'forward_or_real_embeddings':False}

    def test_prepare_final_payload_equals_actual_adapter_encode_input(self):
        class EncodingBoundary(BaseException):pass
        calls=[];checks=[]
        class CaptureST:
            tokenizer=r_tokenizer=b.TOK;max_seq_length=8192;prompts={'text':'passage: '}
            def encode(self,inputs,**kwargs):
                calls.append((inputs,kwargs));raise EncodingBoundary()
        adapter=HuggingFaceEmbedding.model_construct(model_name='BAAI/bge-m3',max_length=8192,normalize=True,embed_batch_size=1)
        adapter._model=CaptureST();adapter._parallel_process=False
        real=b.code.validate_embedding_payload
        def capture_guard(nodes,embed,*,phase):
            checks.append((phase,[n.get_content(MetadataMode.EMBED) for n in nodes]))
            return real(nodes,embed,phase=phase)
        for enriched in (False,True):
            calls.clear();checks.clear();self.llm._calls.clear()
            document=Document(text='class C { int Value; }',metadata={'file_path':'C.cs','file_name':'C.cs','kind':'code'})
            extractors=b.ast_llamaindex._build_extractors(self.llm,1,6) if enriched else ()
            with patch.object(b.code,'validate_embedding_payload',new=capture_guard):
                with b.code.EnrichmentSession() as session:
                    session.set_llm(self.llm if enriched else None)
                    with self.assertRaises(EncodingBoundary):
                        b.code._prepare_code_nodes([document],b.ast_llamaindex._build_splitter('.cs'),extractors,adapter,session)
            self.assertEqual([x[0] for x in checks],['before-enrichment','before-embedding'])
            self.assertEqual(calls[0][0],checks[1][1]);self.assertEqual(calls[0][1]['prompt_name'],'text')
            self.assertEqual(len(self.llm._calls),2 if enriched else 0)
            EVIDENCE[f'prepare_encode_equal_{enriched}']={'guard_checked_payloads_equal_encode_inputs':True,'prompt_name':'text','llm_fixture_calls':len(self.llm._calls),'weights_loaded':False,'forward_executed':False}

