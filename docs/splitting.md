# Markdown splitting and source contract

Policy: `markdown-v3-structural-packing`. Markdown uses no LLM enrichment.

The source `Document.text` is the authoritative archive, including frontmatter.
The sources reader decodes strict UTF-8 with an optional BOM and universal newline
conversion (CRLF/CR to LF). Offsets are Python character offsets into that loaded
string, not byte offsets into the original file. The splitter itself does not
normalize or rewrite its input; direct callers keep their input's BOM/newlines.

## Frontmatter and body coverage

Only a YAML mapping (or empty YAML) delimited at the beginning of the document is
frontmatter: an optional BOM, an exact `---` opening line, and an exact `---` or
`...` closing line. YAML is syntax-checked with PyYAML's BaseLoader without type
conversion or object construction. A block after ordinary text, a scalar/list,
invalid YAML, or an unclosed candidate remains ordinary Markdown. Setext headings
and horizontal rules therefore keep their normal meaning outside valid metadata.
Headings and table syntax inside backtick/tilde fences are not interpreted.

Valid opening frontmatter is intentionally omitted from retrieval text. It never
becomes a heading or a retrieval node, irrespective of its size. Each body node's
`body_start` gives the first character after the closing delimiter/newline. Ordered
`char_start:char_end` spans cover `[body_start:len(Document.text)]` exactly, including
body whitespace. Reconstruct the document by concatenating its archived
`Document.text[:body_start]` and the raw node slices. Without frontmatter,
`body_start` is zero and raw node slices reconstruct the entire source.

A frontmatter-only document (including trailing whitespace) has zero retrieval
nodes; its complete text, hash, ownership and empty node list remain in the
docstore/manifest. It can be reloaded, skipped on no-op updates, gain additional
source owners, or later gain/lose a body. Build statistics report
`frontmatter_only_processed` for documents prepared in that run; skipped files are
reported by the existing `skipped` counter.

## Empty parent headings

A heading with only whitespace before its first descendant is structural context,
so its exact source is carried forward into that descendant's first content node.
Multiple empty levels can be carried together. The destination `heading_path`
describes the child's body; `leading_heading_spans` records the original absolute
spans and paths of carried parents, without duplicating their raw text. Those
service records are excluded from embedding/LLM metadata. Line/character spans
still refer to the full contiguous raw source, including the carried headings.

Only ancestry and absence of an own body trigger this rule. Short answers such as
`None (rule 36 of the rulebook)` remain content. Empty leaves, sibling sections,
short real documents and documents containing only headings are retained. The
character budget still includes carried raw headings; the first body unit can be
split to share that budget, rather than leave a separate parent-only vector.

## Tables, fences and synthetic context

Top-level pipe tables require a header and delimiter with matching column counts.
Optional outer pipes, alignment colons and escaped pipes are recognized. A
complete table is an atomic block when it fits and can share a node with nearby
prose or a closed fence. Larger tables split at row boundaries, repeating their
exact original header and delimiter in continuation prefixes. Leading section
text and trailing whitespace stay with meaningful content. If trailing blanks
would otherwise form a standalone node, the final data row is moved into that
part (or an overlong row is split with explicit fragment context). No raw blank
lines are dropped or exempted from the budget. Distinct content sections never
share nodes; empty ancestors may be carried into their first child as above.
Pipe-containing prose without a valid
delimiter remains ordinary text.

An overlong data row splits by characters and carries an explicit synthetic
`[Table row fragment; column N; offset K]` label. The column and character offset
refer to the original row; fragments are not represented as complete table rows.
The original row characters are retained once, in source order. The first part
contains the original schema; continuation parts repeat that schema synthetically.
If the schema plus necessary fragment context cannot fit with any data, splitting
fails with the file, source span and budget reason. There is no file-size or
frontmatter-size cap, schema truncation, or dropped row fallback.

Short fenced blocks remain whole. Long fences repeat their opener/info string on
continuations and receive synthetic closes where necessary, including at EOF.
The split points reserve actual code for both the opener and the closer, moving
the last code line or dividing a single overlong line when necessary. Wrapper
budgeting must not create standalone delimiter-only parts of a nonempty fence.
Raw trailing blanks after a closed fence are packed with that block's body.
An atomic opener/context that cannot fit fails with a source diagnostic.

For every emitted node:

- Raw source is `node.text[source_prefix_chars:len(node.text)-source_suffix_chars]`
  (use the full end when suffix length is zero). It equals the archived source
  slice `Document.text[char_start:char_end]` exactly.
- `context_prefix_chars` identifies the historical `File`/`Section` prefix.
  Additional prefix characters and all suffix characters are synthetic structural
  wrappers, outside the raw source span. Never concatenate them for reconstruction.
- `table_start`/`table_header_end` identify the original schema of a split table;
  `table_continuation` identifies a repeated schema and `table_row_fragment`
  identifies partial rows. Complete unsplit tables need no schema metadata.
  Fence flags distinguish repeated openers and synthetic closes.
- Span/ordinal/wrapper metadata is excluded from embedding and LLM metadata.
  File, kind and heading metadata retain their existing retrieval visibility.

`RAG_DOCS_CHUNK_MAX_CHARS` includes raw source plus table/fence wrappers. The
historical File/Section prefix and visible metadata remain outside this character
budget. Character counts are not token estimates: before embedding any nodes of a
prepared document, the HF embedding adapter's actual tokenizer counts the full
`MetadataMode.EMBED` payload, text instruction and special tokens, with truncation
disabled. An overflow fails preparation before that document's embedding calls;
no silent truncation occurs. Explicitly injected alternative embedding providers
without the HF adapter own their token-limit contract.

This remains a top-level splitter, not a CommonMark renderer. Nested/list/HTML
tables and non-GFM multiline table extensions are unsupported; ordinary GFM cells
containing `<br>` stay part of their original row. Links are never fetched.

## Existing indexes

The docs structural signature includes this policy string. An existing
`markdown-v1` or `markdown-v2-frontmatter-tables` index fails the signature check
even if every source hash is unchanged;
its erroneous headings/context cannot survive a successful no-op. No active index
is migrated or edited automatically. Review the patch, then build the docs domain
in a **new directory**, validate its manifest/chunks and retrieval results, and
explicitly switch the query's docs index path. Keep the old directory for rollback.
Node IDs retain the shared deterministic document/section/ordinal identity scheme;
their contents must always be interpreted within the index's structural signature.
