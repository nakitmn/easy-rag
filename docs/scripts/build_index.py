"""Build/update the independent Markdown index. No LLM/enrichment path."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from llama_index.core.ingestion import IngestionPipeline
from common import config
from common.embedding import build_embed_model, signature
from common.indexing import update_index
from docs.scripts.markdown_splitter import MarkdownSplitter, SPLITTER_POLICY, frontmatter_end
from docs.scripts.embedding_budget import validate_embedding_payload


def build_index(sources: list[Path], index_dir: Path, *, exclusions: list[str],
                max_files: int | None = None, batch_size: int | None = None, embed_model=None):
    dc = config.docs()
    model = embed_model if embed_model is not None else build_embed_model()
    splitter = MarkdownSplitter(max_chars=dc.chunk_max_chars)
    metadata_only_processed = 0

    def prepare(doc, embed):
        nonlocal metadata_only_processed
        nodes = splitter([doc])
        if not nodes:
            if frontmatter_end(doc.text):
                metadata_only_processed += 1
            return []
        validate_embedding_payload(nodes, embed)
        return IngestionPipeline(transformations=[embed]).run(nodes=nodes)

    stats = update_index(kind="docs", roots=sources, exclusions=exclusions, index_dir=index_dir,
                        signature={"identity": 1, "splitter": SPLITTER_POLICY, "max_chars": dc.chunk_max_chars,
                                   "embedding": signature()}, embed_model=model, prepare=prepare,
                        batch_size=dc.batch_size if batch_size is None else batch_size, max_files=max_files)
    stats["frontmatter_only_processed"] = metadata_only_processed
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, action="append")
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--max-files", type=int)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args(argv)
    if args.max_files is not None and args.max_files < 1:
        parser.error("--max-files must be positive")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    try:
        sc = config.sources("docs", args.source)
        stats = build_index(sc.roots, args.index_dir, exclusions=sc.exclude_names,
                            max_files=args.max_files, batch_size=args.batch_size)
        print(stats)
        return 0 if stats["complete"] else 1
    except (config.ConfigError, ValueError, OSError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2 if isinstance(exc, config.ConfigError) else 1


if __name__ == "__main__":
    sys.exit(main())
