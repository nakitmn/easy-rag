"""Единственная точка конфигурации RAG-тула: чтение и валидация env-переменных.

Все tunable-параметры задаются корневым ``.env`` репозитория (или переменными
процесса — они приоритетнее). Дефолтов в коде нет: отсутствующая или пустая
переменная — ошибка конфигурации. Единственное исключение — ``RAG_MAX_FILES``,
где пустое значение легально и означает «без лимита».

Валидация контекстная: акцессор группы (``chunking()`` /
``embed()`` / ``retrieval()`` / ``enrichment_llm()`` / ``query_llm()``) читает
env в момент вызова и падает одним ``ConfigError`` со списком всех проблем
группы. Оффлайн-режимы (``--no-enrich``, ``--no-llm``) просто не вызывают
LLM-акцессоры и не требуют ключей.

Самопроверка без сети::

    python config.py

Index directories and legacy paths are CLI/API arguments. New independent
code/docs source lists, exclusions and docs budgets are lazy env groups.
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv


class ConfigError(RuntimeError):
    """Конфигурация неполна или некорректна (нет переменной / мусорное значение)."""


# Корень репо = первый каталог вверх от config.py, содержащий .git.
WORKSPACE_ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / ".git").exists()),
    None,
)
if WORKSPACE_ROOT is None:
    raise ConfigError(
        "Не найден корень репо (каталог с .git) вверх от config.py — "
        "config.py должен лежать внутри git-репозитория RAG, где лежит .env."
    )
ENV_FILE = WORKSPACE_ROOT / ".env"

load_dotenv(ENV_FILE, override=False)


# --- Группы конфигурации --------------------------------------------------------

@dataclass(frozen=True)
class LLMConfig:
    model: str
    api_key: str
    base_url: str
    temperature: float
    context_window: int
    preflight_timeout_s: Optional[float] = None  # только enrichment-домен
    additional_kwargs: Optional[dict] = None  # только enrichment-домен
    request_timeout_s: Optional[float] = None  # только enrichment-домен


@dataclass(frozen=True)
class ChunkingConfig:
    num_workers: int
    max_files: Optional[int]  # None = без лимита
    chunk_max_chars: int
    num_keywords: int
    batch_size: int  # файлов на батч ингеста (персист после каждого батча)


@dataclass(frozen=True)
class EmbedConfig:
    model: str
    device: str  # "auto" = авторедетект cuda/mps/cpu в build_index
    dtype: str
    max_length: int
    batch_size: int


@dataclass(frozen=True)
class RetrievalConfig:
    top_k: int
    source_max_chars: int


# --- Парсеры значений (накапливают проблемы, а не падают на первой) ---------------

_MISSING = "не задано (нет в окружении и пусто в .env)"


def _raw(name: str) -> Optional[str]:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return None
    return value.strip()


def _str(name: str, problems: List[str]) -> Optional[str]:
    raw = _raw(name)
    if raw is None:
        problems.append(f"{name}: {_MISSING}")
    return raw


def _int(name: str, problems: List[str], minimum: int = 1) -> Optional[int]:
    raw = _raw(name)
    if raw is None:
        problems.append(f"{name}: {_MISSING}")
        return None
    try:
        value = int(raw)
    except ValueError:
        value = None
    if value is None or value < minimum:
        problems.append(f"{name}: {raw!r} — ожидается целое число ≥ {minimum}")
        return None
    return value


def _json_object(name: str, problems: List[str]) -> Optional[dict]:
    raw = _str(name, problems)
    if raw is None:
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        problems.append(f"{name}: ожидается корректный JSON-объект")
        return None
    if not isinstance(value, dict):
        problems.append(f"{name}: ожидается JSON-объект")
        return None
    return value


def _float(
    name: str, problems: List[str], minimum: float, allow_equal: bool
) -> Optional[float]:
    raw = _raw(name)
    if raw is None:
        problems.append(f"{name}: {_MISSING}")
        return None
    op = "≥" if allow_equal else ">"
    try:
        value = float(raw)
    except ValueError:
        value = None
    ok = value is not None and math.isfinite(value) and (
        value >= minimum if allow_equal else value > minimum
    )
    if not ok:
        problems.append(f"{name}: {raw!r} — ожидается конечное число {op} {minimum}")
        return None
    return value


def _raise(title: str, problems: List[str]) -> None:
    if not ENV_FILE.exists():
        header = (
            f"❌ .env не найден: {ENV_FILE} — скопируй .env.example в .env "
            f"и заполни. Проблемы ({title}):"
        )
    else:
        header = f"❌ RAG config ({title}) неполна:"
    lines = "\n".join(f"   • {p}" for p in problems)
    raise ConfigError(
        f"{header}\n{lines}\n"
        f"   Заполни: {ENV_FILE}\n"
        "   (переменные процесса имеют приоритет над .env; шаблон: .env.example)"
    )


# --- Утилиты ----------------------------------------------------------------------

def mask(secret: Optional[str]) -> str:
    return "****" + secret[-4:] if secret else "****"


# --- Акцессоры групп ----------------------------------------------------------------

def enrichment_llm() -> LLMConfig:
    problems: List[str] = []
    cfg = LLMConfig(
        model=_str("RAG_ENRICHMENT_MODEL", problems),
        api_key=_str("RAG_ENRICHMENT_API_KEY", problems),
        base_url=_str("RAG_ENRICHMENT_BASE_URL", problems),
        temperature=_float("RAG_ENRICHMENT_TEMPERATURE", problems, 0.0, allow_equal=True),
        context_window=_int("RAG_ENRICHMENT_CONTEXT_WINDOW", problems),
        preflight_timeout_s=_float(
            "RAG_ENRICHMENT_PREFLIGHT_TIMEOUT", problems, 0.0, allow_equal=False
        ),
        additional_kwargs=_json_object("RAG_ENRICHMENT_ADDITIONAL_KWARGS", problems),
        request_timeout_s=_float(
            "RAG_ENRICHMENT_REQUEST_TIMEOUT", problems, 0.0, allow_equal=False
        ),
    )
    if problems:
        _raise("LLM «enrichment»", problems)
    return cfg


def query_llm() -> LLMConfig:
    problems: List[str] = []
    cfg = LLMConfig(
        model=_str("RAG_QUERY_MODEL", problems),
        api_key=_str("RAG_QUERY_API_KEY", problems),
        base_url=_str("RAG_QUERY_BASE_URL", problems),
        temperature=_float("RAG_QUERY_TEMPERATURE", problems, 0.0, allow_equal=True),
        context_window=_int("RAG_QUERY_CONTEXT_WINDOW", problems),
    )
    if problems:
        _raise("LLM «query»", problems)
    return cfg


def chunking() -> ChunkingConfig:
    problems: List[str] = []
    num_workers = _int("RAG_NUM_WORKERS", problems)
    # Единственная переменная, где пусто легально: пусто/отсутствие = без лимита.
    max_files = _int("RAG_MAX_FILES", problems) if _raw("RAG_MAX_FILES") else None
    chunk_max_chars = _int("RAG_CHUNK_MAX_CHARS", problems)
    num_keywords = _int("RAG_NUM_KEYWORDS", problems)
    batch_size = _int("RAG_BATCH_SIZE", problems)
    if problems:
        _raise("чанкинг", problems)
    return ChunkingConfig(
        num_workers, max_files, chunk_max_chars, num_keywords, batch_size=batch_size
    )


def embed() -> EmbedConfig:
    problems: List[str] = []
    cfg = EmbedConfig(
        model=_str("RAG_EMBED_MODEL", problems),
        device=_str("RAG_EMBED_DEVICE", problems),
        dtype=_str("RAG_EMBED_DTYPE", problems),
        max_length=_int("RAG_EMBED_MAX_LENGTH", problems),
        batch_size=_int("RAG_EMBED_BATCH_SIZE", problems),
    )
    if cfg.dtype is not None and cfg.dtype not in {"float32", "float16", "bfloat16"}:
        problems.append(
            "RAG_EMBED_DTYPE: ожидается float32, float16 или bfloat16"
        )
    if problems:
        _raise("embedding", problems)
    return cfg


def retrieval() -> RetrievalConfig:
    problems: List[str] = []
    cfg = RetrievalConfig(
        top_k=_int("RAG_TOP_K", problems),
        source_max_chars=_int("RAG_SOURCE_MAX_CHARS", problems),
    )
    if problems:
        _raise("retrieval", problems)
    return cfg


@dataclass(frozen=True)
class SourcesConfig:
    roots: list[Path]
    exclude_names: list[str]


@dataclass(frozen=True)
class DocsConfig:
    chunk_max_chars: int
    batch_size: int


def _strings(name: str, problems: list[str]) -> list[str]:
    raw = _str(name, problems)
    if raw is None:
        return []
    try:
        value = json.loads(raw)
        if not isinstance(value, list) or any(
            not isinstance(s, str) or not s.strip() for s in value
        ):
            raise ValueError()
        return value
    except (ValueError, TypeError):
        problems.append(f"{name}: ожидается JSON-массив непустых строк")
        return []


def sources(kind: str, overrides: Optional[list[Path]] = None) -> SourcesConfig:
    if kind not in {"code", "docs"}:
        raise ValueError(f"Unknown source kind: {kind}")
    problems: list[str] = []
    prefix = f"RAG_{kind.upper()}"
    if overrides is None:
        roots = [WORKSPACE_ROOT / p for p in _strings(prefix + "_SOURCES", problems)]
    else:
        roots = [Path(p).absolute() for p in overrides]
    exclusions = _strings(prefix + "_EXCLUDE_NAMES", problems)
    if not roots:
        problems.append(prefix + "_SOURCES: пустой список не является командой очистки")
    if problems:
        _raise(kind + " sources", problems)
    return SourcesConfig(roots, exclusions)


def docs() -> DocsConfig:
    problems: list[str] = []
    cfg = DocsConfig(_int("RAG_DOCS_CHUNK_MAX_CHARS", problems),
                     _int("RAG_DOCS_BATCH_SIZE", problems))
    if problems:
        _raise("Markdown", problems)
    return cfg


def self_check() -> int:
    groups = [
        ("LLM enrichment", enrichment_llm),
        ("LLM query", query_llm),
        ("Чанкинг", chunking),
        ("Embedding", embed),
        ("Retrieval", retrieval),
    ]
    print(f"Файл конфигурации: {ENV_FILE} "
          f"({'найден' if ENV_FILE.exists() else 'НЕ НАЙДЕН'})")

    legacy_paths = [
        n for n in ("RAG_CODE_PATH", "RAG_OUTPUT_PATH", "RAG_INDEX_DIR")
        if _raw(n) is not None
    ]
    if legacy_paths:
        print(
            "⚠️ Устаревшие переменные путей в env (больше не используются): "
            + ", ".join(legacy_paths)
            + "\n   Пути кода и индекса передаются аргументами CLI "
              "(--path/--output/--index-dir)."
        )

    failed = False
    for title, accessor in groups:
        try:
            cfg = accessor()
        except ConfigError as e:
            failed = True
            print(f"\n[FAIL] {title}\n{e}")
            continue
        fields = []
        for key, value in asdict(cfg).items():
            if "api_key" in key:
                value = mask(value)
            fields.append(f"{key}={value}")
        print(f"[OK] {title}: " + ", ".join(fields))

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(self_check())
