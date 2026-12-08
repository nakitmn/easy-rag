"""Query independent Markdown and C# indexes; raw material is the default."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
from common import config
from common.search import build_context, combined_retrieve, synthesize


def build_query_llm():
    # Composition root: raw retrieval never imports the LLM provider/config.
    sys.path.insert(0, str(Path(__file__).resolve().parent / "ast" / "scripts"))
    from llm_provider import build_query_llm as factory
    return factory()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?")
    parser.add_argument("-q", "--question-opt")
    parser.add_argument("--docs-index-dir", type=Path)
    parser.add_argument("--code-index-dir", type=Path)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--analyze", action="store_true")
    args = parser.parse_args(argv)
    question = args.question or args.question_opt
    if not question or not (args.docs_index_dir or args.code_index_dir):
        parser.error("question and at least one index directory are required")
    if args.top_k is not None and args.top_k < 1:
        parser.error("--top-k must be positive")
    if args.docs_index_dir and args.code_index_dir:
        docs, code = args.docs_index_dir.resolve(), args.code_index_dir.resolve()
        if docs == code or docs in code.parents or code in docs.parents:
            parser.error("index directories must be distinct and non-nested")
    try:
        rc = config.retrieval()
        chunks, errors = combined_retrieve(question,
            {"docs": args.docs_index_dir, "code": args.code_index_dir},
            rc.top_k if args.top_k is None else args.top_k)
        for error in errors:
            print(f"Unavailable: {error}")
        if not chunks:
            print("No material found." if not errors else "No available material; see index errors above.")
            return 1
        print(build_context(chunks))
        if args.analyze:
            print("\nАнализ:\n" + synthesize(build_query_llm(), question, chunks))
        return 0
    except config.ConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
