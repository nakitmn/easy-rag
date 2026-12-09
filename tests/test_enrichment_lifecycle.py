"""Offline SDK/HTTPX integration against an ephemeral HTTP/1.1 keep-alive server."""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import gc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import traceback
import unittest
import warnings
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
TEMP_BASE = Path(tempfile.gettempdir())
sys.path[:0] = [str(ROOT / "ast/scripts"), str(ROOT)]
# Never read an owner's dotenv, even if a worktree later acquires one.
with patch("dotenv.load_dotenv", return_value=False):
    import ast_llamaindex as ast_code
    from llm_provider import build_llm
    from common import indexing, search

from llama_index.core.embeddings import MockEmbedding
from openai import AsyncOpenAI
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.schema import Document, TransformComponent

spec = importlib.util.spec_from_file_location("lifecycle_code_build", ROOT / "ast/scripts/build_index.py")
code = importlib.util.module_from_spec(spec)
spec.loader.exec_module(code)

ENV = {
    "RAG_ENRICHMENT_MODEL": "synthetic-local", "RAG_ENRICHMENT_API_KEY": "fake-key",
    "RAG_ENRICHMENT_TEMPERATURE": "0.1", "RAG_ENRICHMENT_CONTEXT_WINDOW": "16384",
    "RAG_ENRICHMENT_PREFLIGHT_TIMEOUT": "2", "RAG_ENRICHMENT_REQUEST_TIMEOUT": "120",
    "RAG_ENRICHMENT_ADDITIONAL_KWARGS": "{}", "RAG_NUM_WORKERS": "1",
    "RAG_MAX_FILES": "", "RAG_CHUNK_MAX_CHARS": "8000", "RAG_NUM_KEYWORDS": "6",
    "RAG_BATCH_SIZE": "1", "RAG_EMBED_MODEL": "offline", "RAG_EMBED_DEVICE": "cpu",
    "RAG_EMBED_DTYPE": "float32", "RAG_EMBED_MAX_LENGTH": "1000", "RAG_EMBED_BATCH_SIZE": "2",
    "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1",
    "PYTHON_DOTENV_DISABLED": "1",
}


class KeepAliveServer(ThreadingHTTPServer):
    daemon_threads = True


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply(self, body, status=200):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        self.wfile.flush()

    def do_GET(self):
        assert self.path == "/v1/models"
        self.reply({"object": "list", "data": [{"id": "synthetic-local"}]})

    def do_POST(self):
        assert self.path == "/v1/chat/completions"
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["model"] == "synthetic-local"
        self.server.requests.append((self.client_address[1], body))
        if self.server.fail_at == len(self.server.requests):
            self.reply({"error": {"message": "offline controlled failure", "type": "test"}}, 400)
            return
        self.reply({"id": "offline", "object": "chat.completion", "created": 1,
                    "model": "synthetic-local", "choices": [{"index": 0,
                    "message": {"role": "assistant", "content": "Widget, Value"},
                    "finish_reason": "stop"}]})


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.server = KeepAliveServer(("127.0.0.1", 0), Handler)
        self.server.requests, self.server.fail_at = [], None
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        def stop():
            self.server.shutdown()
            self.server.server_close()
            thread.join(3)
        self.addCleanup(stop)
        env = dict(ENV, RAG_ENRICHMENT_BASE_URL=f"http://127.0.0.1:{self.server.server_port}/v1")
        self.stack.enter_context(patch.dict(os.environ, env, clear=True))
        import httpx
        original_send, original_asend = httpx.Client.send, httpx.AsyncClient.send
        def check_url(request):
            if (request.url.host != "127.0.0.1" or request.url.port != self.server.server_port or
                    request.url.path not in ("/v1/models", "/v1/chat/completions")):
                raise AssertionError("HTTP outside the owned stub forbidden")
        def send(client, request, *args, **kwargs):
            check_url(request)
            return original_send(client, request, *args, **kwargs)
        async def asend(client, request, *args, **kwargs):
            check_url(request)
            return await original_asend(client, request, *args, **kwargs)
        self.stack.enter_context(patch.object(httpx.Client, "send", send))
        self.stack.enter_context(patch.object(httpx.AsyncClient, "send", asend))
        original_connect = socket.socket.connect
        original_pair = socket.socketpair
        pairing = threading.local()
        def socketpair(*args, **kwargs):
            pairing.active = True
            try:
                return original_pair(*args, **kwargs)
            finally:
                pairing.active = False
        def connect(sock, address):
            # Windows asyncio's private wakeup socketpair, never HTTP traffic.
            if getattr(pairing, "active", False) and address[0] == "127.0.0.1":
                return original_connect(sock, address)
            if address != ("127.0.0.1", self.server.server_port):
                raise AssertionError(f"External socket forbidden: {address}")
            return original_connect(sock, address)
        self.stack.enter_context(patch("socket.socket.connect", connect))
        self.stack.enter_context(patch("socket.socketpair", socketpair))
        self.stack.enter_context(patch("socket.socket.connect_ex", side_effect=AssertionError("connect_ex forbidden")))
        if sys.platform == "win32":
            from asyncio.proactor_events import BaseProactorEventLoop
            original_sock_connect = BaseProactorEventLoop.sock_connect
            async def sock_connect(loop, sock, address):
                if address != ("127.0.0.1", self.server.server_port):
                    raise AssertionError(f"External async socket forbidden: {address}")
                return await original_sock_connect(loop, sock, address)
            self.stack.enter_context(patch.object(BaseProactorEventLoop, "sock_connect", sock_connect))
        for target in ("common.embedding.build_embed_model", "common.search.build_embed_model",
                       "docs.scripts.build_index.build_embed_model"):
            self.stack.enter_context(patch(target, side_effect=AssertionError("Real model forbidden")))
        self.embed = MockEmbedding(embed_dim=3, model_name="offline")
        self.stack.enter_context(patch.object(code, "build_embed_model", return_value=self.embed))
        self.tmp = Path(self.stack.enter_context(tempfile.TemporaryDirectory(dir=TEMP_BASE)))
        self.root, self.idx = self.tmp / "src", self.tmp / "idx"
        self.root.mkdir()
        for i in range(2):
            (self.root / f"Widget{i}.cs").write_text(f"public class Widget{i} {{ public int Value; }}", encoding="utf-8")
        self.llms, self.loops, self.closes, self.request_loops = [], [], [], []
        original_get = AsyncOpenAI.__init__
        original_close = AsyncOpenAI.close
        original_request = AsyncOpenAI.request
        def init(client, *args, **kwargs):
            original_get(client, *args, **kwargs)
            self.loops.append(asyncio.get_running_loop())
        async def close(client):
            loop = asyncio.get_running_loop()
            self.assertFalse(loop.is_closed())
            self.closes.append((client, loop))
            await original_close(client)
        async def request(client, *args, **kwargs):
            self.request_loops.append(asyncio.get_running_loop())
            return await original_request(client, *args, **kwargs)
        self.stack.enter_context(patch.object(AsyncOpenAI, "__init__", init))
        self.stack.enter_context(patch.object(AsyncOpenAI, "close", close))
        self.stack.enter_context(patch.object(AsyncOpenAI, "request", request))
        def factory():
            llm = build_llm(max_retries=0, max_tokens=64)
            self.llms.append(llm)
            return llm
        self.stack.enter_context(patch.object(code, "build_enrichment_llm", side_effect=factory))
        self.stack.enter_context(patch.object(ast_code, "build_llm", side_effect=factory))
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        asyncio.set_event_loop(None)

    def build(self):
        return code.build_sources_index([self.root], self.idx, exclusions=[], embed_model=self.embed)

    def assert_lifecycle(self, requests=4):
        self.assertEqual(len(self.server.requests), requests)
        self.assertEqual(len({port for port, _ in self.server.requests}), 1, "keep-alive reused across stages/files")
        self.assertEqual(len(self.loops), 1)
        self.assertEqual(set(self.request_loops), {self.loops[0]})
        self.assertEqual(len(self.request_loops), requests, "no SDK retries used")
        self.assertEqual(len(self.closes), 1)
        self.assertIs(self.closes[0][1], self.loops[0])
        self.assertTrue(self.closes[0][0].is_closed())
        self.assertTrue(self.loops[0].is_closed())
        self.assertIsNone(self.llms[0]._aclient)
        with self.assertRaises(RuntimeError):
            asyncio.get_event_loop()

    def test_sources_two_files_keepalive_and_lazy_noop(self):
        result = self.build()
        self.assertTrue(result["complete"], result["errors"])
        self.assertEqual(result["processed"], 2)
        self.assert_lifecycle()
        index = search.load_index(self.idx, self.embed, expected_kind="code")
        nodes = [n for n in index.docstore.docs.values() if n.metadata.get("section_summary")]
        self.assertEqual(len(nodes), 2)
        self.assertTrue(all(n.metadata.get("excerpt_keywords") for n in nodes))
        with patch.object(code, "build_enrichment_llm", side_effect=AssertionError("No-op LLM")), \
                patch("asyncio.new_event_loop", side_effect=AssertionError("No-op loop")):
            self.assertEqual(self.build()["skipped"], 2)

    def test_legacy_batches_and_jsonl(self):
        result = code.build_index(self.root, self.idx, batch_size=1)
        self.assertTrue(result["complete"])
        self.assertEqual(result["files_processed"], 2)
        self.assert_lifecycle()
        with patch.object(code, "build_enrichment_llm", side_effect=AssertionError("No-op LLM")), \
                patch("asyncio.new_event_loop", side_effect=AssertionError("No-op loop")):
            self.assertEqual(code.build_index(self.root, self.idx)["files_skipped"], 2)

    def test_standalone_ast(self):
        nodes = ast_code.run(self.root)
        self.assertEqual(len(nodes), 2)
        ast_code.save_chunks(nodes, self.tmp / "chunks.jsonl")
        self.assertTrue(all(json.loads(line)["metadata"]["excerpt_keywords"]
                            for line in (self.tmp / "chunks.jsonl").read_text().splitlines()))
        self.assert_lifecycle()

    def test_error_cleanup_preserves_old_sources_document_and_disables_prune(self):
        self.build()
        old = indexing.read_manifest(self.idx)
        before = search.load_index(self.idx, self.embed, expected_kind="code")
        old_texts = {k: n.text for k, n in before.docstore.docs.items()}
        (self.root / "Widget0.cs").write_text("public class Changed { public int Other; }", encoding="utf-8")
        (self.root / "Widget1.cs").unlink()
        self.server.requests.clear()
        self.llms.clear()
        self.loops.clear()
        self.closes.clear()
        self.request_loops.clear()
        self.server.fail_at = 2  # Real HTTP error from keywords after successful summary.
        result = self.build()
        self.assertFalse(result["complete"])
        self.assertTrue(result["prune_skipped"])
        self.assertEqual(result["processed"], 0)
        self.assertEqual(result["deleted"], 0)
        self.assertEqual(indexing.read_manifest(self.idx)["documents"], old["documents"])
        after = search.load_index(self.idx, self.embed, expected_kind="code")
        self.assertEqual({k: n.text for k, n in after.docstore.docs.items()}, old_texts)
        self.assert_lifecycle(requests=2)

    def test_cancel_cleanup_drains_extractor_jobs_before_closing_pool(self):
        from enrichment_lifecycle import EnrichmentSession
        llm = build_llm(max_retries=0, max_tokens=64)
        self.llms.append(llm)
        extractors = ast_code._build_extractors(llm, 1, 6)
        pending = []
        class Cancel(TransformComponent):
            def __call__(self, nodes, **kwargs):
                raise AssertionError("Async transform required")

            async def acall(self, nodes, **kwargs):
                pending.append(asyncio.create_task(asyncio.sleep(100)))
                # Cancellation enters through real task cancellation, after both
                # extractors have used the real SDK/HTTPX connection pool.
                asyncio.current_task().cancel()
                await asyncio.sleep(0)

        pipeline = IngestionPipeline(transformations=[ast_code._build_splitter(".cs"), *extractors, Cancel()])
        with self.assertRaises(asyncio.CancelledError):
            with EnrichmentSession() as session:
                session.set_llm(llm)
                session.run(pipeline, documents=[Document(text="class Widget { int Value; }")])
        self.assertTrue(pending[0].cancelled())
        self.assert_lifecycle(requests=2)

    def test_supplied_client_and_idle_caller_loop_remain_owned_by_caller(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        llm = build_llm(max_retries=0, max_tokens=64)
        async def seed():
            await llm.acomplete("offline seed")
        try:
            loop.run_until_complete(seed())
            sdk = llm._aclient
            nodes = ast_code.run(self.root, llm=llm)
            self.assertEqual(len(nodes), 2)
            self.assertIs(llm._aclient, sdk)
            self.assertFalse(sdk.is_closed())
            self.assertFalse(loop.is_closed())
            self.assertIs(asyncio.get_event_loop(), loop)
            self.assertEqual(self.closes, [])
            self.assertEqual(set(self.request_loops), {loop})
            self.assertEqual(len({port for port, _ in self.server.requests}), 1)
            # The caller can still reuse the client after the operation.
            loop.run_until_complete(seed())
        finally:
            loop.run_until_complete(llm._aclient.close())
            loop.close()
            asyncio.set_event_loop(None)

    def test_supplied_transport_stays_open(self):
        import httpx
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        transport = httpx.AsyncClient(trust_env=False)
        llm = build_llm(max_retries=0, max_tokens=64, async_http_client=transport)
        try:
            self.assertEqual(len(ast_code.run(self.root, llm=llm)), 2)
            self.assertFalse(transport.is_closed)
            self.assertEqual(self.closes, [])
            self.assertIs(asyncio.get_event_loop(), loop)
        finally:
            loop.run_until_complete(llm._aclient.close())
            loop.close()
            asyncio.set_event_loop(None)

    def test_supplied_resource_without_caller_loop_has_clear_error(self):
        import httpx
        transport = httpx.AsyncClient(trust_env=False)
        llm = build_llm(max_retries=0, async_http_client=transport)
        try:
            with self.assertRaisesRegex(RuntimeError, "caller.*open, idle"):
                ast_code.run(self.root, llm=llm)
            self.assertFalse(transport.is_closed)
            self.assertEqual(self.loops, [])
            self.assertEqual(self.server.requests, [])
        finally:
            asyncio.run(transport.aclose())

    def test_standalone_http_error_closes_sdk_before_owned_loop(self):
        self.server.fail_at = 3  # summary for both files, then first keyword.
        with self.assertRaises(Exception) as caught:
            ast_code.run(self.root)
        self.assertIn("offline controlled failure", str(caught.exception))
        self.assertEqual(len(self.closes), 1)
        self.assertIs(self.closes[0][1], self.loops[0])
        self.assertTrue(self.closes[0][0].is_closed())
        self.assertTrue(self.loops[0].is_closed())
        self.assertEqual(asyncio.all_tasks(self.loops[0]), set())

    def test_timeout_and_kwargs_override_and_query_isolation(self):
        # Verify factory behavior rather than duplicate payload constants in code.
        import llm_provider
        with patch.dict(os.environ, {"RAG_ENRICHMENT_ADDITIONAL_KWARGS":
                                    '{"seed": 7, "extra_body": {"synthetic": true}}'}):
            inherited = build_llm()
            overridden = build_llm(timeout=3, additional_kwargs={"seed": 9})
        self.assertEqual(inherited.timeout, 120)
        self.assertEqual(overridden.timeout, 3)
        self.assertEqual(overridden.additional_kwargs, {"seed": 9, "extra_body": {"synthetic": True}})
        query_env = {"RAG_QUERY_MODEL": "fake-query", "RAG_QUERY_API_KEY": "fake",
                     "RAG_QUERY_BASE_URL": ENV.get("RAG_ENRICHMENT_BASE_URL", "http://127.0.0.1:1/v1"),
                     "RAG_QUERY_TEMPERATURE": "0", "RAG_QUERY_CONTEXT_WINDOW": "1000"}
        with patch.dict(os.environ, query_env, clear=True), \
                patch("asyncio.new_event_loop", side_effect=AssertionError("Query factory loop")):
            llm = llm_provider.build_query_llm()
        self.assertEqual(llm.model, "fake-query")
        self.assertEqual(self.loops, [])
        self.assertEqual(self.server.requests, [])

    def test_owned_operation_restores_idle_caller_loop(self):
        caller = asyncio.new_event_loop()
        asyncio.set_event_loop(caller)
        try:
            self.assertTrue(self.build()["complete"])
            self.assertIs(asyncio.get_event_loop(), caller)
            self.assertFalse(caller.is_closed())
            self.assertIsNot(self.loops[0], caller)
            self.assertTrue(self.loops[0].is_closed())
            self.assertTrue(self.closes[0][0].is_closed())
        finally:
            caller.close()
            asyncio.set_event_loop(None)

    def test_nested_running_loop_rejected_without_touching_it(self):
        async def nested():
            caller = asyncio.get_running_loop()
            with self.assertRaisesRegex(RuntimeError, "worker thread"):
                ast_code.run(self.root)
            self.assertIs(asyncio.get_running_loop(), caller)
            self.assertFalse(caller.is_closed())
            self.assertEqual(self.server.requests, [])
            self.assertEqual(self.loops, [])
        asyncio.run(nested())

    def test_review_borrowed_caller_descendants_survive_success_error_cancel(self):
        from enrichment_lifecycle import EnrichmentSession
        for outcome in ("success", "error", "cancel"):
            with self.subTest(outcome=outcome):
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                marker = contextvars.ContextVar("caller-marker", default=None)
                token = marker.set("caller-context")
                created, caller_children, owned_children = [], [], []
                def caller_factory(loop, coro, **kwargs):
                    created.append(kwargs.copy())
                    return asyncio.Task(coro, loop=loop, **kwargs)
                loop.set_task_factory(caller_factory)
                llm = build_llm(max_retries=0, max_tokens=64)
                gate = asyncio.Event()
                async def background():
                    await gate.wait()
                    caller_children.append(asyncio.create_task(asyncio.sleep(600), name="caller-child"))
                    self.assertEqual(marker.get(), "caller-context")
                    await asyncio.sleep(600)
                async def owned_job():
                    try:
                        await asyncio.sleep(600)
                    finally:
                        # Work created while draining must also be owned/drained.
                        owned_children.append(asyncio.create_task(asyncio.sleep(600), name="operation-grandchild"))
                class Track(TransformComponent):
                    def __call__(self, nodes, **kwargs):
                        raise AssertionError("Async transform required")

                    async def acall(self, nodes, **kwargs):
                        owned_children.append(asyncio.create_task(owned_job(), name="operation-child"))
                        # Explicitly cleared context still has an operation parent.
                        owned_children.append(asyncio.create_task(asyncio.sleep(600), name="operation-isolated-child",
                                                                  context=contextvars.Context()))
                        return nodes
                class Finish(TransformComponent):
                    def __call__(self, nodes, **kwargs):
                        raise AssertionError("Async transform required")

                    async def acall(self, nodes, **kwargs):
                        if outcome == "cancel":
                            asyncio.current_task().cancel()
                            await asyncio.sleep(0)
                        return nodes
                def pipeline(**kwargs):
                    return IngestionPipeline(transformations=[Track(), *kwargs["transformations"], Finish()])
                async def seed():
                    await llm.acomplete("offline seed")
                parent = None
                try:
                    loop.run_until_complete(seed())
                    sdk = llm._aclient
                    parent = loop.create_task(background(), name="caller-parent")
                    loop.call_soon(gate.set)
                    if outcome == "error":
                        self.server.fail_at = len(self.server.requests) + 3
                    with patch.object(ast_code, "IngestionPipeline", side_effect=pipeline):
                        if outcome == "success":
                            self.assertEqual(len(ast_code.run(self.root, llm=llm)), 2)
                        elif outcome == "error":
                            with self.assertRaisesRegex(Exception, "offline controlled failure"):
                                ast_code.run(self.root, llm=llm)
                        else:
                            with self.assertRaises(asyncio.CancelledError):
                                ast_code.run(self.root, llm=llm)
                    self.assertEqual(len(caller_children), 1)
                    self.assertFalse(parent.done(), "caller producer must survive")
                    self.assertFalse(caller_children[0].done(), "caller descendant must survive")
                    self.assertGreaterEqual(len(owned_children), 3)
                    self.assertTrue(all(task.cancelled() for task in owned_children))
                    self.assertIs(loop.get_task_factory(), caller_factory)
                    self.assertEqual(marker.get(), "caller-context")
                    self.assertFalse(loop.is_closed())
                    self.assertIs(asyncio.get_event_loop(), loop)
                    self.assertIs(llm._aclient, sdk)
                    self.assertFalse(sdk.is_closed())
                    self.assertTrue(created)
                    self.server.fail_at = None
                    loop.run_until_complete(seed())  # Caller resource still usable.
                finally:
                    self.server.fail_at = None
                    async def cleanup():
                        tasks = ([parent] if parent is not None else []) + caller_children + owned_children
                        for task in tasks:
                            task.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)
                        if llm._aclient is not None:
                            await llm._aclient.close()
                    loop.run_until_complete(cleanup())
                    loop.close()
                    asyncio.set_event_loop(None)
                    marker.reset(token)

    def test_eager_cleared_context_descendants_and_caller_tasks(self):
        for outcome in ("success", "error", "cancel"):
            with self.subTest(outcome=outcome), warnings.catch_warnings(record=True) as recorded:
                warnings.simplefilter("always", RuntimeWarning)
                warnings.simplefilter("always", ResourceWarning)
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                loop.set_task_factory(asyncio.eager_task_factory)
                marker = contextvars.ContextVar("eager-caller-marker", default="unset")
                context = contextvars.Context()
                context.run(marker.set, "explicit caller context")
                caller_children, owned_children, observed, loop_errors = [], [], [], []
                loop.set_exception_handler(lambda loop, event: loop_errors.append(event))
                gate = asyncio.Event()
                llm = build_llm(max_retries=0, max_tokens=64)
                async def caller_background():
                    await gate.wait()
                    caller_children.append(asyncio.create_task(asyncio.sleep(600), name="eager-caller-child"))
                    await asyncio.sleep(600)
                class Track(TransformComponent):
                    def __call__(self, nodes, **kwargs):
                        raise AssertionError("Async transform required")

                    async def acall(self, nodes, **kwargs):
                        async def eager_child():
                            observed.append(marker.get())
                            marker.set("changed inside child")
                            owned_children.append(asyncio.create_task(asyncio.sleep(600), name="eager-owned-grandchild"))
                            await asyncio.sleep(600)
                        child = asyncio.create_task(eager_child(), context=context, name="eager-owned-cleared-child")
                        owned_children.append(child)
                        # The caller's actual Context is used, not copied; eager
                        # execution before create_task returns is preserved.
                        observed.append(context.get(marker))
                        return nodes
                class Finish(TransformComponent):
                    def __call__(self, nodes, **kwargs):
                        raise AssertionError("Async transform required")

                    async def acall(self, nodes, **kwargs):
                        if outcome == "cancel":
                            asyncio.current_task().cancel()
                            await asyncio.sleep(0)
                        return nodes
                def pipeline(**kwargs):
                    return IngestionPipeline(transformations=[Track(), *kwargs["transformations"], Finish()])
                async def seed():
                    await llm.acomplete("offline seed")
                parent = None
                try:
                    loop.run_until_complete(seed())
                    sdk = llm._aclient
                    parent = loop.create_task(caller_background(), name="eager-caller-parent")
                    loop.call_soon(gate.set)
                    if outcome == "error":
                        self.server.fail_at = len(self.server.requests) + 3
                    with patch.object(ast_code, "IngestionPipeline", side_effect=pipeline):
                        if outcome == "success":
                            self.assertEqual(len(ast_code.run(self.root, llm=llm)), 2)
                        elif outcome == "error":
                            with self.assertRaisesRegex(Exception, "offline controlled failure"):
                                ast_code.run(self.root, llm=llm)
                        else:
                            with self.assertRaises(asyncio.CancelledError):
                                ast_code.run(self.root, llm=llm)
                    self.assertEqual(observed, ["explicit caller context", "changed inside child"])
                    self.assertEqual(len(owned_children), 2)
                    self.assertTrue(all(task.cancelled() for task in owned_children),
                                    [(task.get_name(), task.done()) for task in owned_children])
                    self.assertEqual(len(caller_children), 1)
                    self.assertFalse(parent.done())
                    self.assertFalse(caller_children[0].done())
                    self.assertEqual(asyncio.all_tasks(loop), {parent, caller_children[0]})
                    self.assertIs(loop.get_task_factory(), asyncio.eager_task_factory)
                    self.assertEqual(marker.get(), "unset")
                    self.assertEqual(context.get(marker), "changed inside child")
                    self.assertIs(llm._aclient, sdk)
                    self.assertFalse(sdk.is_closed())
                    self.assertIs(asyncio.get_event_loop(), loop)
                    self.server.fail_at = None
                    loop.run_until_complete(seed())
                finally:
                    self.server.fail_at = None
                    async def cleanup():
                        tasks = ([parent] if parent is not None else []) + caller_children + owned_children
                        for task in tasks:
                            task.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)
                        if llm._aclient is not None:
                            await llm._aclient.close()
                    loop.run_until_complete(cleanup())
                    self.assertEqual(asyncio.all_tasks(loop), set())
                    loop.close()
                    asyncio.set_event_loop(None)
                    gc.collect()
                self.assertEqual(loop_errors, [])
                self.assertEqual([w for w in recorded if issubclass(w.category, (RuntimeWarning, ResourceWarning))], [])

    def test_review_nested_sources_refuse_before_setup_and_storage(self):
        self.assertTrue(self.build()["complete"])
        before = {p.name: p.read_bytes() for p in self.idx.iterdir()}
        (self.root / "Widget0.cs").write_text("class Changed {}", encoding="utf-8")
        for directory in (self.tmp / "new-sources", self.idx):
            with self.subTest(existing=directory == self.idx):
                async def nested():
                    with patch.object(code, "build_enrichment_llm", wraps=code.build_enrichment_llm) as factory, \
                            patch.object(code, "_ensure_enrichment_llm_alive", wraps=code._ensure_enrichment_llm_alive) as preflight:
                        with self.assertRaisesRegex(RuntimeError, "worker thread"):
                            code.build_sources_index([self.root], directory, exclusions=[], embed_model=self.embed)
                        factory.assert_not_called()
                        preflight.assert_not_called()
                asyncio.run(nested())
                if directory == self.idx:
                    self.assertEqual({p.name: p.read_bytes() for p in directory.iterdir()}, before)
                else:
                    self.assertFalse(directory.exists())

    def test_eager_factory_rejection_closes_unstarted_coroutines(self):
        from enrichment_lifecycle import EnrichmentSession
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always", RuntimeWarning)
            warnings.simplefilter("always", ResourceWarning)
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            llm = build_llm(max_retries=0, max_tokens=64)
            failure = RuntimeError("controlled task factory rejection")
            entered = []
            class Complete:
                async def arun(self):
                    entered.append(True)
            def reject(loop, coroutine, **kwargs):
                raise failure
            async def seed():
                await llm.acomplete("offline seed")
            try:
                loop.run_until_complete(seed())
                sdk = llm._aclient
                loop.set_task_factory(reject)
                with self.assertRaises(RuntimeError) as caught:
                    with EnrichmentSession() as session:
                        session.set_llm(llm)
                        session.run(Complete())
                self.assertIs(caught.exception, failure)
                self.assertIs(loop.get_task_factory(), reject)
                self.assertEqual(entered, [])
                self.assertFalse(sdk.is_closed())
                self.assertEqual(asyncio.all_tasks(loop), set())
            finally:
                loop.set_task_factory(None)
                loop.run_until_complete(llm._aclient.close())
                loop.close()
                asyncio.set_event_loop(None)
                gc.collect()
            self.assertEqual([w for w in recorded if issubclass(w.category, (RuntimeWarning, ResourceWarning))], [])

    def test_eager_wrapper_cancelled_before_first_step_has_no_coroutine_warning(self):
        from enrichment_lifecycle import EnrichmentSession
        for eager in (False, True):
            with self.subTest(eager=eager), warnings.catch_warnings(record=True) as recorded:
                warnings.simplefilter("always", RuntimeWarning)
                warnings.simplefilter("always", ResourceWarning)
                entered, children = [], []
                # Borrowed loop keeps the scoped factory active; change its
                # initial factory before the operation, never from user arun.
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                llm = build_llm(max_retries=0, max_tokens=64)
                async def seed():
                    await llm.acomplete("offline seed")
                try:
                    loop.run_until_complete(seed())
                    if eager:
                        loop.set_task_factory(asyncio.eager_task_factory)
                    # Preserve the factory through this normal Task scheduling test.
                    class Pipeline:
                        async def arun(self):
                            async def never_entered():
                                entered.append(True)
                            task = asyncio.create_task(never_entered(), eager_start=False)
                            children.append(task)
                            task.cancel()
                            await asyncio.gather(task, return_exceptions=True)
                    with EnrichmentSession() as session:
                        session.set_llm(llm)
                        session.run(Pipeline())
                    self.assertEqual(entered, [])
                    self.assertTrue(children[0].cancelled())
                    self.assertEqual(asyncio.all_tasks(loop), set())
                finally:
                    loop.run_until_complete(llm._aclient.close())
                    loop.close()
                    asyncio.set_event_loop(None)
                    gc.collect()
                self.assertEqual([str(w.message) for w in recorded
                                  if issubclass(w.category, (RuntimeWarning, ResourceWarning))], [])

    def test_review_nested_legacy_refuse_before_reset_or_new_storage(self):
        legacy = self.tmp / "legacy"
        self.assertTrue(legacy.resolve().is_relative_to(self.tmp.resolve()))
        self.assertTrue(code.build_index(self.root, legacy)["complete"])
        before = {p.name: p.read_bytes() for p in legacy.iterdir()}
        (self.root / "Widget0.cs").write_text("class Changed {}", encoding="utf-8")
        for directory, reset in ((self.tmp / "new-legacy", False), (legacy, False), (legacy, True)):
            with self.subTest(reset=reset, existing=directory == legacy):
                async def nested():
                    with patch.object(code, "build_enrichment_llm", wraps=code.build_enrichment_llm) as factory, \
                            patch.object(code, "_ensure_enrichment_llm_alive", wraps=code._ensure_enrichment_llm_alive) as preflight:
                        with self.assertRaisesRegex(RuntimeError, "worker thread"):
                            code.build_index(self.root, directory, reset=reset)
                        factory.assert_not_called()
                        preflight.assert_not_called()
                asyncio.run(nested())
                if directory == legacy:
                    self.assertEqual({p.name: p.read_bytes() for p in directory.iterdir()}, before)
                else:
                    self.assertFalse(directory.exists())

    def test_review_nested_ast_refuses_before_factory_and_plain_remains_supported(self):
        async def nested():
            with patch.object(ast_code, "build_llm", wraps=ast_code.build_llm) as factory:
                with self.assertRaisesRegex(RuntimeError, "worker thread"):
                    ast_code.run(self.root)
                factory.assert_not_called()
            with patch("asyncio.new_event_loop", side_effect=AssertionError("Plain created a loop")):
                self.assertEqual(len(ast_code.run(self.root, enrich=False)), 2)
                self.assertTrue(code.build_sources_index([self.root], self.idx, exclusions=[],
                                                        enrich=False, embed_model=self.embed)["complete"])
                self.assertTrue(code.build_index(self.root, self.tmp / "legacy", enrich=False)["complete"])
        asyncio.run(nested())

    def test_review_failing_close_preserves_primary_error_and_cancellation(self):
        from enrichment_lifecycle import EnrichmentSession
        for primary in (OSError("primary operation failure"), asyncio.CancelledError("primary cancellation")):
            with self.subTest(primary=type(primary).__name__):
                llm = build_llm(max_retries=0, max_tokens=64)
                close = AsyncOpenAI.close
                sdk = []
                class Fail:
                    async def arun(self):
                        await llm.acomplete("offline controlled close injection")
                        sdk.append(llm._aclient)
                        raise primary
                async def failing_close(client):
                    await close(client)
                    raise OSError("fake sensitive cleanup payload")
                caught = None
                with patch.object(AsyncOpenAI, "close", failing_close):
                    try:
                        with EnrichmentSession() as session:
                            session.set_llm(llm)
                            session.run(Fail())
                    except BaseException as exc:
                        caught = exc
                self.assertIs(caught, primary)
                notes = " ".join(primary.__notes__)
                self.assertIn("OSError", notes)
                self.assertNotIn("fake sensitive cleanup payload", notes)
                self.assertNotIn("fake sensitive cleanup payload", "".join(traceback.format_exception(primary)))
                self.assertTrue(sdk[0].is_closed())
                self.assertIsNone(llm._aclient)
                self.assertTrue(session.loop.is_closed())

    def test_review_close_failure_without_primary_is_visible(self):
        from enrichment_lifecycle import EnrichmentSession
        llm = build_llm(max_retries=0, max_tokens=64)
        close = AsyncOpenAI.close
        failure = OSError("controlled close failure")
        class Complete:
            async def arun(self):
                await llm.acomplete("offline controlled close injection")
        async def failing_close(client):
            await close(client)
            raise failure
        with patch.object(AsyncOpenAI, "close", failing_close):
            with self.assertRaises(OSError) as caught:
                with EnrichmentSession() as session:
                    session.set_llm(llm)
                    session.run(Complete())
        self.assertIs(caught.exception, failure)
        self.assertIsNone(llm._aclient)
        self.assertTrue(session.loop.is_closed())

    def test_review_runner_teardown_failure_keeps_primary_and_closes_loop(self):
        from enrichment_lifecycle import EnrichmentSession
        for primary in (None, OSError("primary"), asyncio.CancelledError("primary")):
            with self.subTest(primary=type(primary).__name__):
                failure = OSError("controlled shutdown failure")
                class Complete:
                    async def arun(self):
                        return 1
                caught = None
                with contextlib.ExitStack() as patches:
                    try:
                        with EnrichmentSession() as session:
                            session.run(Complete())
                            patches.enter_context(patch.object(session.loop, "shutdown_asyncgens", side_effect=failure))
                            if primary is not None:
                                raise primary
                    except BaseException as exc:
                        caught = exc
                self.assertIs(caught, primary if primary is not None else failure)
                self.assertTrue(session.loop.is_closed())
                if primary is not None:
                    self.assertIn("OSError", " ".join(primary.__notes__))

    def test_plain_code_needs_neither_llm_settings_nor_loop(self):
        with patch.dict(os.environ, {k: v for k, v in ENV.items() if not k.startswith("RAG_ENRICHMENT")}, clear=True), \
                patch("asyncio.new_event_loop", side_effect=AssertionError("Plain loop")):
            self.assertEqual(len(ast_code.run(self.root, enrich=False)), 2)
            self.assertTrue(code.build_sources_index([self.root], self.idx, exclusions=[],
                                                   enrich=False, embed_model=self.embed)["complete"])
            self.assertTrue(code.build_index(self.root, self.tmp / "legacy", enrich=False)["complete"])
        self.assertEqual(self.llms, [])
        self.assertEqual(self.server.requests, [])


if __name__ == "__main__":
    unittest.main()
