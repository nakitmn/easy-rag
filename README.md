# RAG — Semantic Search for C# and Markdown

Local Python tool for semantic search over C# codebases and Markdown documentation.
Documentation lives in its own `docs/` module and index; C# stays in `ast/`.
The root `query.py` prints documentation before code, with optional LLM analysis.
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
  config.py             compatibility shim for common/config.py
  ast_llamaindex.py     step 1: AST chunking + enrichment
  enrichment_prompts.py editable summary and keyword prompt templates
  build_index.py        step 2: ingest → persistent vector index (incremental)
  query.py              step 2: question → top-k chunks → LLM answer
  llm_provider.py       per-domain LLM factory (enrichment / query)
docs/scripts/           independent Markdown domain (no enrichment)
  markdown_splitter.py  heading/fence context and exact source spans
  build_index.py        independent incremental Markdown index
common/                 config, sources, embedding, indexing, search
query.py                docs + code retrieval, raw by default; optional --analyze
tests/                  offline unittest fixtures and deterministic model stubs
requirements.txt
```

Edit enrichment prompts in `ast/scripts/enrichment_prompts.py`. Preserve
`{context_str}` in both templates and `{keywords}` in the keyword template.

Vector indexes are **owned by the client project**: you pass `--index-dir` on every
call, and the RAG repository hosts no indexes itself. Each legacy index directory carries a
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
by `common/config.py` (`ast/scripts/config.py` remains a compatibility entry point);
there are no tunable defaults in the code. Groups are lazy: raw queries and docs
builds do not validate LLM settings; legacy `--path` needs no new sources/docs keys. Set
`RAG_ENRICHMENT_API_KEY` for the standard z.ai API and `RAG_QUERY_API_KEY` for the
configured query endpoint. The template uses GLM-4.5-Flash for enrichment, a
16,384-token client context, one worker, and batches of 25 files. See `.env.example`
for the full list of variables and their meaning.

Notes:

- `RAG_ENRICHMENT_REQUEST_TIMEOUT=120.0` sets the client timeout in seconds for
  actual enrichment LLM requests in both sync and async HTTP SDK clients.
  It must be a positive finite number; missing, blank or invalid values raise
  `ConfigError` only when enrichment settings are used. Add this required line
  to an existing `.env` manually; 120 seconds is the template's initial value,
  with no fallback in code. Query, docs builds, raw search and C# `--no-enrich`
  do not require it. An explicit factory `timeout=` overrides this value after
  config validation. This is separate from `RAG_ENRICHMENT_PREFLIGHT_TIMEOUT`
  (10 seconds in the template), which limits the preflight `GET /models`.
  Increasing the request timeout allows the client to wait longer; it does not
  speed up the backend or guarantee a successful response. Query timeouts and
  existing retries are unchanged.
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
  C# `start_char_idx`/`end_char_idx` are ordered, non-overlapping Python character
  offsets into the loaded `Document.text`. They cover the stripped source chunk,
  excluding later `// File` / `// Chunk Part` headers. Repeated fragments are
  matched after the previous chunk's end; an unalignable chunk raises an error.
  This source-position correction does not update existing persisted indexes.
  To regenerate enrichment after
  changing the LLM, prompts, or AST chunk size, use a new `--index-dir` or deliberately rebuild with
  `--reset`: the current index profile does not track those changes.
- For local Ollama enrichment, set its `/v1` base URL, model name and a nonempty
  placeholder key. Use provider-supported additional request arguments (for example,
  `{"reasoning_effort":"none"}` on compatible Ollama models). Configure Ollama's
  actual context separately: `RAG_ENRICHMENT_CONTEXT_WINDOW` is client metadata.
- New sources mode reads independent `RAG_CODE_SOURCES` / `RAG_DOCS_SOURCES` JSON
  arrays from `.env`. Legacy `--path`, JSONL `--output` and every `--index-dir`
  remain CLI arguments. CLI paths resolve against CWD; env paths against RAG's root.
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

## Building a legacy C# index

```bash
# full corpus, enriched (production build; the index lives in the client project)
.venv/bin/python ast/scripts/build_index.py \
  --path /path/to/your/csharp/project --index-dir /path/to/your/project/.rag

# no enrichment LLM; still loads/runs the embedding model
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

### Sharing a legacy index via git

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

## Legacy C# querying

```bash
.venv/bin/python ast/scripts/query.py \
  --index-dir /path/to/your/project/.rag "Where is dependency injection configured?"

# retrieval-only debug mode (no LLM, no query keys required)
.venv/bin/python ast/scripts/query.py --index-dir /path/to/your/project/.rag "how does X work" --no-llm --top-k 5
```

If the current `RAG_EMBED_MODEL` differs from the index profile, the query exits with an
error before the embedding model loads — follow the hint in the message (override the
variable or rebuild the index).

## Independent Markdown and code sources

Configure the two independent lists in the root `.env`; the shipped `[]` values
are placeholders and an empty effective list is an error, never a request to clear:

```dotenv
RAG_CODE_SOURCES=["D:/Project/Assets/Game","D:/Shared/CSharp"]
RAG_DOCS_SOURCES=["D:/Project/Documentation","E:/Team Notes"]
RAG_CODE_EXCLUDE_NAMES=[".*","bin","obj","node_modules","__pycache__","build"]
RAG_DOCS_EXCLUDE_NAMES=[".*","bin","obj","node_modules","__pycache__","build"]
RAG_DOCS_CHUNK_MAX_CHARS=6000
RAG_DOCS_BATCH_SIZE=25
```

`--source` is repeatable and replaces only its domain's env list. Exclusions are
fnmatch patterns on individual component names below each root (not gitignore).
A matching directory excludes its subtree; a matching file excludes that file.
Windows matching ignores case. The explicitly selected root itself is not excluded.
`[]` disables exclusions; an empty string or wrong JSON type is invalid.

```powershell
# Run from this repository; use your own separate index directories.
.venv/Scripts/python.exe -X utf8 docs/scripts/build_index.py --index-dir D:/Indexes/Project/docs
.venv/Scripts/python.exe -X utf8 ast/scripts/build_index.py --index-dir D:/Indexes/Project/code --no-enrich

# README.md and all other .md files, recursively, including external folders.
.venv/Scripts/python.exe -X utf8 docs/scripts/build_index.py --source D:/Project/Docs --source D:/Project/Docs/Guides --source 'E:/Team Notes' --index-dir D:/Indexes/Project/docs
```

C# sources mode retains the existing AST/extractors/header pipeline and defaults to
enrichment; `--no-enrich` disables its LLM. Markdown has no enrichment and no
enrichment switch. `--path` and `--source` cannot be combined. Legacy
`--reset`/`--switch-root`/`--prune` apply only with `--path`; sources mode prunes
automatically under the safety rules below. Both domains accept `--max-files N`
and `--batch-size N`; any max-files limit disables prune, even if not reached,
and reports an incomplete update with exit 1.

Windows canonical absolute file paths define new document IDs, regardless of
which root discovers them. Repeated roots and overlap (including nested roots)
produce one file and one node set, with saved owners. Distinct files with identical
text remain distinct. Root junctions are resolved; nested links/junctions are
skipped with an error that disables prune. Configure their targets as explicit
roots. Hardlinks and unresolved drive mappings are not merged. Case-sensitive
Windows path collisions are rejected when observed together.
An ambiguous canonical file or root identity aborts the entire scan before any
document updates, including previously collected candidates; resolve it and retry.

New indexes use ordinary LlamaIndex JSON stores plus `rag_sources.json` (kind,
structural/embedding signature, sources, canonical paths, owners, text hashes,
node IDs). There are no generations or snapshots. Sources mode refuses legacy
storage; `--path` refuses sources storage even with `--reset`. Docs and code kinds
cannot be mixed. Use distinct, non-nested index directories. Legacy C# IDs/root
guards and schema v1/v2 indexes remain supported without automatic ID migration.
New absolute identities are machine/location specific; moving roots requires a
new sources index. The earlier git-portability instructions apply to legacy only.

Unchanged normalized text skips splitting, enrichment and embedding. Changing
owners, source order or mtime does not cause re-embedding. Changed documents are
fully prepared in an isolated pipeline before their old nodes are removed through
`delete_ref_doc`, including docstore, vector store and index structure. Shortened
and empty files remove old tails. A read/split/enrichment/embedding failure preserves
the old version and disables prune for this entire index update; available positive
changes can still be saved. It does not update the other index.
The C# sources pipeline initializes enrichment only for the first changed file.
A common setup failure is cached for that update, preventing repeated endpoint
preflights for each remaining file; a subsequent update can retry setup.

C# enrichment uses one operation-scoped async loop and SDK connection pool across
summary, keywords and all files/batches. The public build APIs and CLI stay
synchronous; sources, legacy `--path`, and AST JSONL all use `pipeline.arun()`
through this bridge. Pending extraction jobs are cancelled and awaited on failure
or cancellation, then the SDK pool is closed in its loop before that loop closes.
No-op updates and `--no-enrich` do not create an enrichment loop or client.
Query and Markdown do not use this lifecycle.

An existing idle caller loop is preserved. Calling a synchronous enrichment API
inside a running loop raises a clear operation error before model setup, preflight,
scanning or storage changes (including legacy reset). This check applies to all
enriched calls, including a potential no-op; call the sync API from a worker
thread instead. Plain `--no-enrich` calls can still run in that context.
For `ast_llamaindex.run(llm=...)`, a fresh LLM's operation-created SDK client is
closed and cleared after the run. A supplied existing async SDK client or HTTPX
transport instead requires its caller's open, idle current loop; those resources
and that loop remain caller-owned and must be closed by the caller.
While driving a loop, a temporary task factory delegates to its original factory
and tracks only operation tasks and their descendants using their async context
and parent task. It is restored after every drive, including failures. Background
caller tasks and children they create during enrichment are not cancelled.
Owned coroutines register their current task before entering user code, so even
an eager caller factory and an explicitly cleared Context retain descendant
ownership. The caller's actual Context and factory arguments are preserved.
If teardown also fails during an existing error or cancellation, the original
exception remains primary and receives notes containing only cleanup phase/type.
A cleanup failure with no primary exception propagates normally.

Prune requires a complete walk and successful reads/preparation for all active
roots. Missing/inaccessible roots, nested walk/stat/read/decode failures, skipped
links and limits are explicit errors, never empty-root observations. A stored
document disappears only if absent from the complete union, every saved owner is
still active and fully scanned, and its path is still in each owner's current
included scope. Removing a source or adding an exclusion does **not** prove deletion:
old hidden records remain searchable with a retention count in the update output.
Use a new empty index directory for a corpus containing only a changed selection.
Legacy `--prune` also refuses limited/incomplete walks or failed processing, and
now deletes through the full index API. Its existing ingestion upsert still has
the earlier delete-before-preparation limitation; the stronger replacement rule
belongs to the new sources paths.

An exclusive `.rag-lock` protects new writers and consistent reader loads. A failed
persist or process crash may leave this marker: the index is unavailable until
explicit recovery from a user backup or rebuilding in a new directory. No timer
removes it, and there is no automatic crash rollback/recovery. Writes still persist
multiple JSON files sequentially. Legacy writers do not use this lock: stop them
before querying their indexes. Updates return 0 when complete, 1 for incomplete/
failed work; invalid configuration/CLI is an error. Never treat a partial update as
a successful cleanup.

Markdown splitting preserves ATX H1–H6 and simple Setext heading paths, body
section/part ordinals and exact line/character spans in normalized UTF-8 source
(BOM removed, CRLF/CR normalized by the reader). Valid opening YAML frontmatter
stays in the archived Document and is omitted from retrieval; YAML-only documents
have zero retrieval nodes. Short tables/fences stay whole; long pipe tables repeat
their column schema, overlong rows carry explicit fragment context, and long/EOF
fences receive synthetic wrappers. Raw body source overlap is zero. Table/fence
wrappers count toward the character budget; File/Section context remains separate.
Empty parent headings travel with their first child's content, while real short
answers and leaf headings are retained. Table blanks and fence delimiters stay
with body content instead of producing empty standalone vectors.
The actual HF tokenizer validates full embedding inputs before embedding, including
metadata, instructions and special tokens. See [the source, coverage, budget and
migration contracts](docs/splitting.md). Complex nesting/extensions are unsupported
and URLs are never fetched.

C# splitting uses policy `csharp-structural-v4`. It prefers shallow AST declaration
and statement boundaries. Container headers, using directives and opening/closing
braces stay with adjacent substantive code in source order. Large classes split
between members; overlong members descend to statements and initializer/collection
elements, and overlong lexical tokens/signatures use character cuts. Modifier,
type, variable-name, `new[]` and quote prefixes are not split points. The first
statement/accessor stays with its signature, and closing delimiters stay with the
unit they close. A continued member finishes before the next member. Small types
remain whole when they and their required outer prefix fit the budget.

Continuations carry verified enclosing identities in the string `code_context`:
namespace/type, method/constructor/destructor, field/event variable, property,
indexer, operator symbol/conversion target, accessor, delegate/enum member and local
function. Context scopes must contain all real code tokens in the fragment;
leading comments/foreign close delimiters cannot assign an unrelated owner.
Identity names are assembled from AST tokens without comment trivia; checked
operators, conversion target types and qualified interfaces retain their names.
Continued nested members keep their enclosing lexical closing tail with code,
including accessors in properties/indexers before another member.
Identities come from the AST/source, supply no behavior, and never repeat bodies
or parameter lists. As with method names, overloads share their member-family name.
These fragments need not be independently compilable. A literal consisting only
of punctuation is still source data; its continuation is identified by its member
context, not discarded by a blanket punctuation filter.

Each raw C# chunk is one contiguous slice of the actual `SimpleDirectoryReader`
Document text, with only `str.strip()` at chunk edges. Internal whitespace, CRLF,
BOM and Unicode are not normalized by the splitter. Whitespace-only gaps are
allowed; every nonwhitespace source character appears exactly once, in order.
Spans are half-open Python character offsets before context headers are added.
There is no source-file size cap. If a structural prefix/suffix itself cannot fit
beside any substantive code within the configured chunk budget, preparation fails
explicitly instead of persisting an orphan. Files containing only comments or
directives are intrinsically service units and are preserved.

The production C# budget remains `RAG_CHUNK_MAX_CHARS` on raw source text.
Metadata, headers and extractor prompts are outside this budget; it is not a
proof of the complete model token envelope. No model/tokenizer limit was raised.
Explicit `CodeSplitter` token mode also measures each emitted range, but the
factory remains in character mode. Arbitrarily long tokens/signatures may require
cuts inside a token and depend on `code_context` to identify their owner.

The C# sources manifest now fingerprints the structural policy and character
budget; old `csharp-v1`, `csharp-structural-v2` and `csharp-structural-v3` manifests are refused before
unchanged-file skipping.
Legacy C# writers also require the policy/budget in `rag_meta.json`, saved with
each checkpoint; old or unknown policies require a new directory. Existing stores
remain readable. Document/source identities and node-ID formulas are unchanged:
node ordinals can denote different source ranges after rechunking, so rebuild
into a separate directory and never combine old/new node sets. The splitter's
serialized class name also invalidates old transformation caches.

Changing the configured embedding model/max_length, identity/splitter version,
docs budget or C# sources mode/chunk budget requires a new index directory.
Sources/exclusions may change without that refusal, subject to conservative
retention above. Automatic invalidation for enrichment prompts/model/kwargs is
outside this implementation; rebuild in a new directory after such changes.

## Query both indexes

```powershell
# Raw material by default; an existing legacy C# index also works here.
.venv/Scripts/python.exe -X utf8 query.py --docs-index-dir D:/Indexes/Project/docs --code-index-dir D:/Indexes/Project/code --top-k 5 'Как устроена авторизация?'

# The same numbered material, followed by the existing optional chat synthesis.
.venv/Scripts/python.exe -X utf8 query.py --docs-index-dir D:/Indexes/Project/docs --code-index-dir D:/Indexes/Project/code --analyze 'Как устроена авторизация?'
```

At least one index directory is required. `--top-k K` means up to K from **each**
index; scores order hits inside each group and are not compared across domains.
Docs print first, code second, with one numbering sequence. The output includes
file/heading/line spans for docs, summary/keywords for code and available text up to
`RAG_SOURCE_MAX_CHARS` per chunk, with explicit truncation. Raw needs no LLM config,
preflight or calls. `--analyze` uses the existing chat synthesis with the same
numbers and a combined-material prompt; raw material is printed before analysis,
so an analysis failure does not hide it. Legacy code-only query retains its
LLM default, C# prompt and `--no-llm` mode.

Missing, corrupt, locked, inaccessible, wrong-kind or embedding-incompatible
indexes report independent errors while the other side continues. Empty results
are reported separately from opening errors. A single configured embedding factory
is shared; a common model-load failure can prevent both sides, with an explicit
diagnostic. No second incompatible model is downloaded automatically. Exit codes:
0 if material is available, 1 if none is available or analysis fails, 2 for invalid
CLI/config. Actual indexing/search still runs embeddings (and may need model files
or hardware); only the offline stub suite guarantees no model/network/GPU work.

## Offline verification

No additional dependencies are needed. Tests use temporary external corpora,
deterministic counting embeddings and chat stubs, with network connections and
real model factories forbidden:

```powershell
.venv/Scripts/python.exe -X utf8 -m unittest discover -s tests -v
```

They cover spans/fences, overlap/aliases/exclusions, no-op/changed/empty/deleted
files, failure gates and old-version preservation, persist markers, index
independence, legacy compatibility and docs-first auth retrieval/optional analysis.
Stub results verify mechanics, not real semantic retrieval quality.

## Language support

C# (`.cs`) only at the moment. The `SUPPORTED_LANGUAGES` registry in `ast_llamaindex.py`
is designed for extension: install a tree-sitter grammar package (e.g. `tree-sitter-kotlin`)
and add a single registry entry.

Offline code regressions run with `python -m unittest discover -s tests -v`.
The enrichment tests check source projection and response plumbing, not model
quality. Budget/store tests use a deterministic tokenizer and synthetic models;
they do not claim real BGE token counts. Set `RAG_TEST_TOKENIZER_JSON` to an
existing BGE tokenizer.json (or use an existing local llama-index cache) for the
optional real tokenizer/SDK boundary cases. Missing cache is reported as skipped;
tests never download tokenizers or model weights. All stores are temporary.

Code inputs are validated with the attached HF tokenizer on the complete embedding
payload, including headers, metadata, model text prompt and special tokens: once
before enrichment for known input and again after responses before embedding.
Preparation is private; only successful documents replace stored documents.
Legacy checkpoints record both the structural policy/budget and embedding payload
policy/model/max_length. Sources signatures carry the same policies. Old or
unknown policies cannot become fresh through unchanged-file skipping.
