"""Independent failure, cancellation, ownership and migration regressions."""
import asyncio
import json
import os
import subprocess
import sys
import unittest
from unittest.mock import patch
import test_code_payload_budget as b

_PROCESS_ENV = {key: value for key, value in os.environ.items()
                if key.upper() in {'SYSTEMROOT', 'WINDIR', 'PATH', 'APPDATA', 'LOCALAPPDATA', 'USERPROFILE', 'TEMP', 'TMP'}}

class IntegrationContracts(unittest.TestCase):
    setUp = b.PayloadTests.setUp
    build = b.PayloadTests.build

    def test_code_factory_and_guard_do_not_import_optional_markdown(self):
        probe = '''
import builtins, importlib.util, pathlib, sys
root = pathlib.Path.cwd()
sys.path[:0] = [str(root / 'ast/scripts'), str(root)]
original = builtins.__import__
def import_code_only(name, *args, **kwargs):
    if name == 'docs' or name.startswith('docs.'):
        raise AssertionError('Code path imported optional Markdown: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = import_code_only
spec = importlib.util.spec_from_file_location('standalone_code_build', root / 'ast/scripts/build_index.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
from llama_index.core.schema import Document
nodes = module._build_splitter('.cs')([Document(text='class C { int Value; }')])
assert len(nodes) == 1
'''
        result = subprocess.run([sys.executable, '-X', 'utf8', '-c', probe],
                                cwd=b.REPO, env=dict(_PROCESS_ENV, **os.environ), capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_empty_document_resume_preserves_identity(self):
        for mode in ('legacy','sources'):
            self.idx=self.path/f'{mode}-empty'
            self.build(mode,False)
            self.file.write_text('',encoding='utf-8');self.embed._inputs.clear()
            result=self.build(mode,False)
            self.assertTrue(result['complete']);self.assertEqual(self.embed._inputs,[])
            store=json.loads((self.idx/'default__vector_store.json').read_text())
            self.assertEqual(store['embedding_dict'],{})
            self.assertTrue(self.build(mode,False)['complete'])
            self.assertEqual(self.embed._inputs,[])
            self.file.write_text('class Widget { int Resumed; }',encoding='utf-8')
            self.assertTrue(self.build(mode,False)['complete']);self.assertEqual(len(self.embed._inputs),1)

    def test_cancel_during_prepare_retains_every_persisted_byte(self):
        for mode in ('legacy','sources'):
            self.file.write_text('class Widget { int Original; }',encoding='utf-8')
            self.idx=self.path/f'{mode}-cancel';self.build(mode,True)
            before=b.files_bytes(self.idx)
            self.file.write_text('class Widget { int Changed; }',encoding='utf-8')
            async def cancel_llm(_self,*args,**kwargs):
                asyncio.current_task().cancel()
                await asyncio.sleep(0)
            with patch.object(self.llm.__class__,'apredict',new=cancel_llm):
                with self.assertRaises(asyncio.CancelledError): self.build(mode,True)
            self.assertEqual(before,b.files_bytes(self.idx))
            self.assertTrue(self.build(mode,True)['complete'])

    def test_same_batch_overflow_does_not_replace_prepared_peer(self):
        for mode in ('legacy','sources'):
            self.idx=self.path/f'{mode}-samebatch'
            other=self.root/'Z.cs';other.write_text('class Z { int Old; }',encoding='utf-8')
            self.build(mode,False,batch_size=2);before=b.files_bytes(self.idx)
            self.file.write_text('class Widget { int Changed; }',encoding='utf-8');other.write_text(b.OVERFLOW,encoding='utf-8')
            with self.assertRaises(b.EmbeddingBudgetError):self.build(mode,False,batch_size=2)
            self.assertEqual(before,b.files_bytes(self.idx));other.unlink()

    def test_sources_owner_union_and_failed_prepare_does_not_prune(self):
        nested=self.root/'nested';nested.mkdir();f=nested/'Owned.cs';f.write_text('class Owned { int Old; }')
        self.idx=self.path/'owners'
        def build(roots):return b.code.build_sources_index(roots,self.idx,exclusions=[],enrich=False,embed_model=self.embed)
        self.assertTrue(build([self.root,nested])['complete'])
        manifest=json.loads((self.idx/'rag_sources.json').read_text());record=next(d for d in manifest['documents'].values() if d['display'].endswith('Owned.cs'))
        self.assertEqual(len(record['owners']),2)
        before=b.files_bytes(self.idx);f.write_text(b.OVERFLOW,encoding='utf-8')
        with self.assertRaises(b.EmbeddingBudgetError):build([nested])
        self.assertEqual(before,b.files_bytes(self.idx))
        f.write_text('class Owned { int New; }');self.assertTrue(build([nested])['complete'])
        manifest=json.loads((self.idx/'rag_sources.json').read_text());record=next(d for d in manifest['documents'].values() if d['display'].endswith('Owned.cs'))
        self.assertEqual(len(record['owners']),2)

    def test_sources_old_policy_cannot_bypass_via_noop(self):
        self.build('sources',False);path=self.idx/'rag_sources.json';data=json.loads(path.read_text());data['signature'].pop('embedding_payload_policy');path.write_text(json.dumps(data))
        before=b.files_bytes(self.idx);self.embed._inputs.clear()
        with self.assertRaisesRegex(ValueError,'signature mismatch'):self.build('sources',False)
        self.assertEqual(before,b.files_bytes(self.idx));self.assertEqual(self.embed._inputs,[])

    def test_plain_cancel_preserves_all_store_bytes_and_resume(self):
        for mode in ('legacy', 'sources'):
            self.idx = self.path / f'{mode}-plain-cancel'
            self.file.write_text('class Widget { int Original; }', encoding='utf-8')
            self.build(mode, False)
            before = b.files_bytes(self.idx)
            self.file.write_text('class Widget { int Changed; }', encoding='utf-8')
            with patch.object(b.code, '_prepare_code_nodes', side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    self.build(mode, False)
            self.assertEqual(before, b.files_bytes(self.idx))
            self.assertTrue(self.build(mode, False)['complete'])

    def test_structural_policy_migration_never_noops(self):
        for mode in ('legacy', 'sources'):
            self.idx = self.path / f'{mode}-migration'
            self.build(mode, False)
            filename = 'rag_meta.json' if mode == 'legacy' else 'rag_sources.json'
            path = self.idx / filename
            original = json.loads(path.read_text(encoding='utf-8'))
            for old in ('csharp-v1', 'csharp-structural-v2', 'csharp-structural-v3', None):
                data = json.loads(json.dumps(original))
                if mode == 'legacy':
                    if old is None:
                        data.pop('chunk_policy')
                    else:
                        data['chunk_policy']['splitter'] = old
                else:
                    data['signature']['splitter'] = old
                path.write_text(json.dumps(data), encoding='utf-8')
                before = b.files_bytes(self.idx)
                self.embed._inputs.clear()
                with self.assertRaisesRegex(ValueError, 'policy|signature mismatch'):
                    self.build(mode, False)
                self.assertEqual(before, b.files_bytes(self.idx))
                self.assertEqual(self.embed._inputs, [])
