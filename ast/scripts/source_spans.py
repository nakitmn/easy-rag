"""Source positions for non-overlapping CodeSplitter output, before headers."""
from __future__ import annotations

from llama_index.core.node_parser import CodeSplitter
from llama_index.core.callbacks.schema import CBEventType, EventPayload
from llama_index.core.schema import BaseNode, Document, MetadataMode
from semantic_chunks import SourceScopes, source_scopes, structural_chunks


class SourceSpanCodeSplitter(CodeSplitter):
    """Group contiguous code units and align stripped text in source order.

    NodeParser's generic postprocessing searches from the previous *start* + 1
    to support overlapping splitters. A small repeated AST chunk (e.g. ``}``)
    can consequently match inside the preceding chunk. CodeSplitter has no
    overlap: consume each chunk once, allowing only stripped whitespace gaps.
    All positions are Python character indices in the actual Document.text;
    tree-sitter byte offsets are deliberately not used for alignment here.
    """

    @classmethod
    def class_name(cls) -> str:
        # Also invalidates serialized transformation/pipeline caches.
        return "SourceSpanCodeSplitterStructuralV4"

    def split_text(self, text: str) -> list[str]:
        with self.callback_manager.event(
            CBEventType.CHUNKING, payload={EventPayload.CHUNKS: [text]}
        ) as event:
            chunks = structural_chunks(self, text)
            event.on_end(payload={EventPayload.CHUNKS: chunks})
            return chunks

    def _postprocess_parsed_nodes(
        self, nodes: list[BaseNode], parent_doc_map: dict[str, Document]
    ) -> list[BaseNode]:
        positions: dict[str, int] = {}
        contexts: dict[str, SourceScopes] = {}
        spans: list[tuple[int, int] | tuple[None, None]] = []
        for node in nodes:
            # Resolve before super() can reparent SOURCE to an ancestor.
            doc_id = node.ref_doc_id or ""
            parent = parent_doc_map.get(doc_id)
            if parent is None:
                raise ValueError(f"Cannot align AST source span: missing document {doc_id!r}")
            content = node.get_content(metadata_mode=MetadataMode.NONE)
            end = positions.get(doc_id, 0)
            if not content:
                # Upstream strip() can produce an empty node. Preserve it,
                # without claiming an arbitrary occurrence of the empty string.
                spans.append((None, None))
                positions[doc_id] = end
                continue
            start = end
            while start < len(parent.text) and parent.text[start].isspace():
                start += 1
            if not parent.text.startswith(content, start):
                raise ValueError(
                    f"Cannot align AST source span for document {doc_id!r} "
                    f"after character {end}: chunk differs or source content was skipped"
                )
            end = start + len(content)
            if doc_id not in contexts:
                contexts[doc_id] = source_scopes(self, parent.text)
            context = contexts[doc_id].context(start, end)
            if context:
                node.metadata["code_context"] = context
            spans.append((start, end))
            positions[doc_id] = end

        for doc_id, end in positions.items():
            if parent_doc_map[doc_id].text[end:].strip():
                raise ValueError(f"Cannot align AST source span: unconsumed source tail in {doc_id!r}")

        # Retain upstream metadata merging, SOURCE, prev/next and ID behavior.
        # Only replace its overlap-aware source positions; headers run later.
        nodes = super()._postprocess_parsed_nodes(nodes, parent_doc_map)
        for node, (start, end) in zip(nodes, spans):
            node.start_char_idx = start
            node.end_char_idx = end
        return nodes
