# RAG — Semantic Code Search for C# Codebases

Local Python tool for semantic search over any C# codebase.
Ask questions like "how does X work?" and get answers grounded in the actual code:
retrieval over AST-based chunks enriched with LLM-generated summaries and keywords,
followed by LLM synthesis of the answer.

Standalone developer tooling, kept in its own repository — it indexes the target
project, never itself.

## How it works

```
SimpleDirectoryReader (.cs files)
        │
IngestionPipeline
  ├── CodeSplitter (tree-sitter)      AST chunking (8,000-character budget)
  ├── SummaryExtractor (LLM)          section_summary metadata
  ├── KeywordExtractor (LLM)          excerpt_keywords metadata
        │
build_index.py → persistent vector index (BAAI/bge-m3 embeddings, JSON storage)
        │
query.py → top-k retrieval → LLM-synthesized answer + sources
```

- Incremental indexing: unchanged files are skipped via doc-hash dedup; documents are
  processed in batches with a persist after every batch, so interrupted runs resume for free.
- Embedding: local BAAI/bge-m3 (multilingual — Russian queries match English summaries).
- LLMs: any OpenAI-compatible endpoint, with separate configuration domains for
  enrichment and query (the template uses z.ai GLM-4.5-Flash via the standard API
  for enrichment and GLM via the coding endpoint for query).

## Repository layout

```
ast/scripts/            AST chunking + indexing + query domain
  config.py             single point of configuration (reads/validates the root .env)
  ast_llamaindex.py     step 1: AST chunking + enrichment
  enrichment_prompts.py editable summary and keyword prompt templates
  build_index.py        step 2: ingest → persistent vector index (incremental)
  query.py              step 2: question → top-k chunks → LLM answer
  llm_provider.py       per-domain LLM factory (enrichment / query)
requirements.txt
```

Edit enrichment prompts in `ast/scripts/enrichment_prompts.py`. Preserve
`{context_str}` in both templates and `{keywords}` in the keyword template.

Vector indexes are **owned by the client project**: you pass `--index-dir` on every
call, and the RAG repository hosts no indexes itself. Each index directory carries a
`rag_meta.json` with its corpus root (stored relative to the index directory, so the
file is identical on every machine) and profile (`enrich|plain:<embed_model>`).

## Installation

### Prerequisites

- **Python 3.13**
- **Git**
- The C# codebase you want to index — its sources folder is passed via `--path` on
  every invocation, and the index location via `--index-dir` (a `.rag/` folder inside
  the client project is a convenient default).

### 1. Clone and set up a virtual environment

macOS / Linux:

```bash
git clone https://github.com/nakitmn/RAG.git
cd RAG
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Windows:

```bat
git clone https://github.com/nakitmn/RAG.git
cd RAG
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Throughout this README, substitute `.venv\Scripts\python` for `.venv/bin/python` on Windows.

### 2. Configure

Copy the template into the root `.env` and fill in your API keys:

```bash
cp .env.example .env
```

The root `.env` is the single configuration point — it is read and validated exclusively
by `ast/scripts/config.py`; there are no tunable defaults in the code. Set
`RAG_ENRICHMENT_API_KEY` for the standard z.ai API and `RAG_QUERY_API_KEY` for the
configured query endpoint. The template uses GLM-4.5-Flash for enrichment, a
16,384-token client context, one worker, and batches of 25 files. See `.env.example`
for the full list of variables and their meaning.

Notes:

- `RAG_ENRICHMENT_ADDITIONAL_KWARGS` is a required JSON object of extra OpenAI
  request arguments. The template sets
  `{"extra_body":{"thinking":{"type":"disabled"}}}` for GLM-4.5-Flash;
  use `{}` for a provider that does not support this option. Start with
  `RAG_NUM_WORKERS=1` to limit concurrent enrichment requests.
  Code chunks plus prompt and metadata must fit in the server context; the character
  limit `RAG_CHUNK_MAX_CHARS` is not a token limit. The template uses 8,000 characters
  per AST chunk, with prompt, metadata, and context headers added separately.
  Files smaller than the budget generally remain whole; larger files are split along
  AST boundaries. Token lengths still depend on the source text and model tokenizer.
  To regenerate enrichment after
  changing the LLM, prompts, or AST chunk size, use a new `--index-dir` or deliberately rebuild with
  `--reset`: the current index profile does not track those changes.
- For local Ollama enrichment, set its `/v1` base URL, model name and a nonempty
  placeholder key. Use provider-supported additional request arguments (for example,
  `{"reasoning_effort":"none"}` on compatible Ollama models). Configure Ollama's
  actual context separately: `RAG_ENRICHMENT_CONTEXT_WINDOW` is client metadata.
- Paths are never configured in `.env`: `--path`, `--output` and `--index-dir` are
  required CLI arguments (relative paths resolve against the current working directory;
  absolute paths are recommended).
- `RAG_EMBED_DEVICE=auto` selects CUDA first, then Apple MPS, then CPU.
  For an NVIDIA GPU on Windows, install the CUDA build into the same virtual environment
  after installing `requirements.txt` (requires a compatible NVIDIA driver):

  ```powershell
  .venv\Scripts\python.exe -m pip install "torch==2.14.1+cu130" --index-url https://download.pytorch.org/whl/cu130
  ```

  Set `RAG_EMBED_DEVICE=cuda` in `.env` to require GPU embedding explicitly.
  `RAG_EMBED_DTYPE` is required: `float32`, `float16`, or `bfloat16`.
  The template uses `float32`; for an RTX 3070 with 8 GB VRAM, use
  `RAG_EMBED_DTYPE=float16`, `RAG_EMBED_BATCH_SIZE=1`, and
  `RAG_EMBED_MAX_LENGTH=8192`. Half precision is applied when loading model weights,
  before moving them to the GPU, and reduces their memory footprint. It can introduce
  small numerical differences in embeddings. Increase the batch only if memory permits.
  GPU embedding accelerates both indexing and query embedding. Summary and keyword
  extraction still use the configured LLM endpoint.

### 3. Verify

```bash
# config self-check (offline; keys are masked)
.venv/bin/python ast/scripts/config.py

# LLM smoke test (real ping to the configured endpoint)
.venv/bin/python ast/scripts/llm_provider.py --domain enrichment
.venv/bin/python ast/scripts/llm_provider.py --domain query
```

## Building the index

```bash
# full corpus, enriched (production build; the index lives in the client project)
.venv/bin/python ast/scripts/build_index.py \
  --path /path/to/your/csharp/project --index-dir /path/to/your/project/.rag

# quick offline chunking test, no LLM required
.venv/bin/python ast/scripts/build_index.py \
  --path /path/to/your/csharp/project --index-dir <scratch> --no-enrich
```

- Runs are **incremental**: unchanged files are skipped (no LLM, no embeddings).
  After code changes, just rerun the same command. After deleting/renaming files, add `--prune`.
- An interrupted run resumes from where it stopped — rerun the same command.
- ⚠️ Do not run `--no-enrich` against a production index — the build warns about the
  profile flip (`enrich` → `plain`). Use a separate `--index-dir` for offline experiments,
  or `--reset` for a deliberate full rebuild.
- **Root guard**: rebuilding a directory with a different `--path` fails; pass
  `--switch-root` for a deliberate corpus-root change (follow up with `--prune`).
- The first run downloads BAAI/bge-m3 (~2.3 GB) from Hugging Face.
- Rough speed with enrichment: a corpus of ~1,750 files takes about 2–3 hours
  (measured on an Apple M1 Max).

### Sharing an index via git

The index is portable and can be committed to the client project's repository:

- All stored paths are relative — chunk `file_path`, stable doc ids, and the corpus
  root in `rag_meta.json` — so the index is identical on every machine.
- Teammates clone the project and rerun the same build command: the root guard
  passes without `--switch-root`, and unchanged files are skipped via dedup.
- Indexes built by older versions (`schema_version: 1` with an absolute corpus root)
  migrate automatically: the first successful rebuild rewrites `rag_meta.json` into
  the relative format. To upgrade an existing index, run one incremental build —
  unchanged files are skipped, so it takes minutes:

```bash
.venv/bin/python ast/scripts/build_index.py \
  --path /path/to/your/csharp/project --index-dir /path/to/your/project/.rag
```

## Querying

```bash
.venv/bin/python ast/scripts/query.py \
  --index-dir /path/to/your/project/.rag "Where is dependency injection configured?"

# retrieval-only debug mode (no LLM, no query keys required)
.venv/bin/python ast/scripts/query.py --index-dir /path/to/your/project/.rag "how does X work" --no-llm --top-k 5
```

If the current `RAG_EMBED_MODEL` differs from the index profile, the query exits with an
error before the embedding model loads — follow the hint in the message (override the
variable or rebuild the index).

## Language support

C# (`.cs`) only at the moment. The `SUPPORTED_LANGUAGES` registry in `ast_llamaindex.py`
is designed for extension: install a tree-sitter grammar package (e.g. `tree-sitter-kotlin`)
and add a single registry entry.
