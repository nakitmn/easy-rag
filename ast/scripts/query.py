"""Шаг 2 (query): вопрос → top-k чанков из векторного индекса → ответ LLM.

Retrieval — SimpleVectorStore через ``load_index_from_storage``; эмбеддинг
запроса — та же модель, что индексировала (``RAG_EMBED_*`` в корневом .env).
Синтез — LLM домена ``query`` (``RAG_QUERY_*``; см. ``config.py`` /
``llm_provider``). ``--no-llm`` — retrieval-дебаг без LLM (query-переменные
не требуются). Гард профиля: embed-модель индекса (``rag_meta.json``; у legacy
индексов — из docstore) сверяется с ``RAG_EMBED_MODEL`` до загрузки модели.

Примеры:
    python query.py --index-dir ~/.rag/myproject "Где настраивается внедрение зависимостей?"
    python query.py --index-dir ~/.rag/myproject "как отправить сообщение" --no-llm --top-k 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

from llama_index.core import VectorStoreIndex
from llama_index.core.schema import MetadataMode, NodeWithScore

import config
from common.search import (load_index as _load_shared, retrieve,
                           _find_rag_profile, _read_index_profile, synthesize as _synthesize)
from llm_provider import build_query_llm

ANSWER_SYSTEM_PROMPT = (
    "Ты — ассистент по кодовой базе C#.\n"
    "Отвечай на вопрос, опираясь ТОЛЬКО на приведённые фрагменты кода.\n"
    "Правила:\n"
    "1. Отвечай по-русски, кратко и по делу.\n"
    "2. Ссылайся на использованные фрагменты в тексте ответа как [1], [2] и т.д.\n"
    "3. Называй конкретные классы, методы и файлы из фрагментов.\n"
    "4. Если во фрагментах нет ответа — напиши «В индексе нет релевантного "
    "кода для этого вопроса» и не выдумывай."
)


def load_index(index_dir: Path) -> VectorStoreIndex:
    return _load_shared(index_dir, expected_kind="code")


def build_context(chunks: List[NodeWithScore]) -> str:
    """Блоки [i] Файл / Описание / Ключевые слова / код — для user-сообщения."""
    limit = config.retrieval().source_max_chars
    blocks = []
    for i, c in enumerate(chunks, 1):
        m = c.metadata
        code = c.get_content(metadata_mode=MetadataMode.NONE)
        if len(code) > limit:
            code = code[:limit] + "\n… (обрезано)"
        blocks.append(
            f"[{i}] Файл: {m.get('file_path', '?')}\n"
            f"Описание: {m.get('section_summary', '(без enrichment)')}\n"
            f"Ключевые слова: {m.get('excerpt_keywords', '-')}\n"
            f"```csharp\n{code}\n```"
        )
    return "\n\n".join(blocks)


def synthesize(llm, question: str, chunks: List[NodeWithScore]) -> str:
    return _synthesize(llm, question, chunks, system_prompt=ANSWER_SYSTEM_PROMPT,
                       context_builder=build_context, material_label="Фрагменты кода")


def print_sources(chunks: List[NodeWithScore]) -> None:
    print("\n📚 Источники:")
    for i, c in enumerate(chunks, 1):
        m = c.metadata
        score = f"{c.score:.3f}" if c.score is not None else "-"
        print(f"  [{i}] {m.get('file_path', '?')}  (score={score})")
        summary = (m.get("section_summary") or "")[:110]
        if summary:
            print(f"      {summary}")


def print_debug(chunks: List[NodeWithScore]) -> None:
    for i, c in enumerate(chunks, 1):
        m = c.metadata
        score = f"{c.score:.3f}" if c.score is not None else "-"
        print(f"\n[{i}] {m.get('file_path', '?')}  (score={score})")
        print(f"    summary: {(m.get('section_summary') or '(без enrichment)')[:200]}")
        code = c.get_content(metadata_mode=MetadataMode.NONE)
        tail = code[:400].replace("\n", "\n    ")
        print(f"    {tail}{'…' if len(code) > 400 else ''}")


def main() -> int:
    try:
        rc = config.retrieval()

        parser = argparse.ArgumentParser(
            prog="query.py",
            description="Вопрос по кодовой базе → ответ LLM с цитатами на чанки индекса.",
        )
        parser.add_argument("question", nargs="?", help="вопрос")
        parser.add_argument("-q", "--question-opt", dest="question_opt",
                            help="вопрос (альтернатива позиционному аргументу)")
        parser.add_argument("--top-k", type=int, default=rc.top_k,
                            help=f"сколько чанков доставать (default {rc.top_k})")
        parser.add_argument("--index-dir", type=Path, required=True,
                            help="каталог индекса (обязательный)")
        parser.add_argument("--no-llm", action="store_true",
                            help="только retrieval-дебаг: чанки + score, без LLM")
        args = parser.parse_args()

        question = args.question or args.question_opt
        if not question:
            parser.error("укажи вопрос позиционно или через -q")

        index = load_index(args.index_dir)
        print(f"🔍 Поиск: top-{args.top_k} …")
        chunks = retrieve(index, question, args.top_k)
        if not chunks:
            print("⚠️ Ничего не найдено (индекс пуст?). Запусти build_index.py.")
            return 1

        if args.no_llm:
            print_debug(chunks)
            return 0

        llm = build_query_llm()
        print(f"🤖 Ответ ({llm.model} @ {llm.api_base}):\n")
        print(synthesize(llm, question, chunks))
        print_sources(chunks)
        return 0
    except (config.ConfigError, ValueError, OSError, RuntimeError) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    sys.exit(main())
