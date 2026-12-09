"""Operation-scoped async execution for the synchronous C# entry points.

LlamaIndex's sync extractors may create/close a loop per stage. An OpenAI SDK
pool must instead live on one loop across every stage, file and batch.
Nothing is installed at import, and an unused session allocates no loop/client.
"""
from __future__ import annotations

import asyncio
import contextvars
import inspect


_task_owner = contextvars.ContextVar("rag_enrichment_task_owner", default=None)


def require_sync_enrichment_context():
    """Reject unsupported calls before setup, preflight or storage mutation."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError(
        "Synchronous C# enrichment cannot run inside a running event loop; "
        "call the sync build/run API from a worker thread instead."
    )


def _note_cleanup_failure(primary, phase, failure):
    # Exception messages may contain request payloads/credentials. Secondary
    # diagnostics expose only the cleanup phase and exception type.
    primary.add_note(f"Enrichment cleanup failed during {phase} ({type(failure).__name__})")


class EnrichmentSession:
    def __init__(self):
        self.llm = None
        self.runner = None
        self.loop = None
        self.borrowed = False
        self.tasks = set()

    def __enter__(self):
        return self

    def set_llm(self, llm):
        self.llm = llm

    def _start(self):
        require_sync_enrichment_context()
        # A supplied SDK client/transport belongs to its caller and its loop.
        self.borrowed = (getattr(self.llm, "_aclient", None) is not None or
                         getattr(self.llm, "_async_http_client", None) is not None)
        if self.borrowed:
            try:
                loop = asyncio.get_event_loop()
            except RuntimeError as exc:
                raise RuntimeError(
                    "A supplied async LLM client/transport requires its caller's "
                    "open, idle current event loop. Its cleanup remains caller-owned."
                ) from exc
            if loop.is_closed() or loop.is_running():
                raise RuntimeError("The supplied LLM client's event loop must be open and idle")
            self.loop = loop
        else:
            # An explicit factory keeps Runner from installing/resetting a global
            # current loop, including when a caller already has an idle loop.
            self.runner = asyncio.Runner(loop_factory=asyncio.new_event_loop)
            self.loop = self.runner.get_loop()

    async def _run_owned(self, coroutine):
        # Register from inside the task before entering user code: an eager
        # factory can execute that code before returning its Task to our factory.
        # No copying/mutation of the caller's explicit Context is needed.
        self.tasks.add(asyncio.current_task())
        return await coroutine

    def _drive(self, coro):
        previous_factory = self.loop.get_task_factory()
        token = _task_owner.set(self)

        def factory(loop, coroutine, **kwargs):
            context = kwargs.get("context")
            owner = context.get(_task_owner) if context is not None else _task_owner.get()
            parent = asyncio.current_task(loop=loop)
            owned = owner is self or parent in self.tasks
            original = coroutine
            if owned:
                coroutine = self._run_owned(original)
            try:
                task = (previous_factory(loop, coroutine, **kwargs) if previous_factory is not None
                        else asyncio.Task(coroutine, loop=loop, **kwargs))
            except BaseException:
                # A rejecting caller factory never starts/owns either coroutine.
                if owned and inspect.getcoroutinestate(coroutine) == inspect.CORO_CREATED:
                    coroutine.close()
                    original.close()
                raise
            if owned:
                self.tasks.add(task)
                def completed(task):
                    # Cancellation before the wrapper's first step never awaits
                    # original. Keep it alive until here and close it explicitly.
                    original.close()
                    self.tasks.discard(task)
                task.add_done_callback(completed, context=contextvars.Context())
            return task

        try:
            # Scoped to this loop drive, never installed at import or left on a
            # borrowed loop. Caller producers keep their original task contexts;
            # their children are delegated to the caller factory but not owned.
            self.loop.set_task_factory(factory)
            if self.runner is not None:
                return self.runner.run(coro, context=contextvars.copy_context())
            return self.loop.run_until_complete(coro)
        finally:
            self.loop.set_task_factory(previous_factory)
            _task_owner.reset(token)

    async def _cancel_pending(self):
        # A cancelled job's finally block can spawn another operation task.
        # Drain those descendants too, without touching unrelated loop tasks.
        while tasks := self.tasks - {asyncio.current_task()}:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self.tasks.difference_update(tasks)

    def run(self, pipeline, **kwargs):
        if self.loop is None:
            self._start()
        try:
            return self._drive(pipeline.arun(**kwargs))
        except BaseException as primary:
            # Extractors use gather/as_completed; siblings can survive a failed
            # stage. Drain them before another file or before closing the pool.
            try:
                self._drive(self._cancel_pending())
            except BaseException as failure:
                _note_cleanup_failure(primary, "failed stage drain", failure)
            raise

    async def _cleanup(self):
        failures = []
        try:
            await self._cancel_pending()
        except BaseException as failure:
            failures.append(("task drain", failure))
        if not self.borrowed:
            # Do not call _get_aclient(): cleanup must never create a client.
            client = getattr(self.llm, "_aclient", None)
            if client is not None:
                try:
                    await client.close()
                except BaseException as failure:
                    failures.append(("SDK close", failure))
                finally:
                    self.llm._aclient = None
        return failures

    def __exit__(self, exc_type, primary, traceback):
        failures = []
        if self.loop is not None:
            try:
                failures.extend(self._drive(self._cleanup()))
            except BaseException as failure:
                failures.append(("async teardown", failure))
            finally:
                if self.runner is not None:
                    try:
                        self.runner.close()
                    except BaseException as failure:
                        failures.append(("runner shutdown", failure))
        if primary is not None:
            for phase, failure in failures:
                _note_cleanup_failure(primary, phase, failure)
        elif failures:
            phase, failure = failures[0]
            for next_phase, next_failure in failures[1:]:
                _note_cleanup_failure(failure, next_phase, next_failure)
            raise failure
        return False
