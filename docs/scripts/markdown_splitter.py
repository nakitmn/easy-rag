"""Small Markdown splitter with exact, nonoverlapping source character spans.

Supports top-level ATX/Setext headings and backtick/tilde fences, not a full
CommonMark renderer. Context and synthetic fence wrappers are outside the budget.
"""
from __future__ import annotations

import bisect
import re
from typing import Sequence
from llama_index.core.schema import BaseNode, NodeRelationship, TextNode, TransformComponent

_OPEN = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*?)(?:\r?\n)?$")
_ATX = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?)|[ \t]*)(?:\r?\n)?$")
_SETEXT = re.compile(r"^ {0,3}(=+|-+)[ \t]*(?:\r?\n)?$")


def opening(line: str):
    match = _OPEN.match(line)
    if match and not (match[1][0] == "`" and "`" in match[2]):
        return match[1], line.rstrip("\r\n")
    return None


def closes(line: str, fence: tuple[str, str]) -> bool:
    return bool(re.match(r"^ {0,3}" + re.escape(fence[0][0]) +
                         "{" + str(len(fence[0])) + r",}[ \t]*(?:\r?\n)?$", line))


class MarkdownSplitter(TransformComponent):
    max_chars: int

    def __call__(self, nodes: Sequence[BaseNode], **kwargs) -> list[TextNode]:
        if self.max_chars < 1:
            raise ValueError("Markdown budget must be positive")
        output = []
        for doc in nodes:
            text = doc.get_content()
            if not text:
                continue
            lines = text.splitlines(keepends=True)
            offsets = [0]
            for line in lines:
                offsets.append(offsets[-1] + len(line))
            sections = []
            stack: list[tuple[int, str]] = []
            start = 0
            heading_path: list[str] = []
            fence = None
            i = 0
            while i < len(lines):
                line = lines[i]
                if fence:
                    if closes(line, fence):
                        fence = None
                    i += 1
                    continue
                fence = opening(line)
                if fence:
                    i += 1
                    continue
                atx = _ATX.match(line)
                setext = (i + 1 < len(lines) and line.strip() and
                          _SETEXT.match(lines[i + 1]))
                if atx or setext:
                    level = len(atx[1]) if atx else (1 if setext[1][0] == "=" else 2)
                    title = re.sub(r"[ \t]+#+[ \t]*$", "", atx[2] or "").strip() if atx else line.strip()
                    if offsets[i] > start:
                        sections.append((start, offsets[i], heading_path))
                    stack = [h for h in stack if h[0] < level] + [(level, title)]
                    heading_path = [h[1] for h in stack]
                    start = offsets[i]
                    if not atx:
                        i += 1
                i += 1
            sections.append((start, len(text), heading_path))

            for ordinal, (section_start, section_end, headings) in enumerate(sections, 1):
                # Atomic blocks: paragraphs/lines and whole short fenced blocks.
                blocks = []
                p = section_start
                while p < section_end:
                    li = bisect.bisect_right(offsets, p) - 1
                    f = opening(lines[li])
                    end = offsets[li + 1]
                    closed = False
                    if f:
                        j = li + 1
                        while end < section_end and j < len(lines):
                            end = offsets[j + 1]
                            if closes(lines[j], f):
                                closed = True
                                break
                            j += 1
                    blocks.append((p, min(end, section_end), f, closed))
                    p = end
                pieces = []
                for a, b, f, closed in blocks:
                    if b - a <= self.max_chars:
                        if pieces and pieces[-1][2] is None and pieces[-1][1] == a and b - pieces[-1][0] <= self.max_chars:
                            # Merge source spans, retaining a closure for an unclosed fence.
                            old = pieces.pop()
                            pieces.append((old[0], b, None, f[0] if f and not closed else ""))
                        else:
                            pieces.append((a, b, None, f[0] if f and not closed else ""))
                        continue
                    p = a
                    while p < b:
                        end = min(p + self.max_chars, b)
                        boundary = text.rfind("\n", p, end)
                        if end < b and boundary >= p:
                            end = boundary + 1
                        prefix = (f[1] + "\n") if f and p > a else ""
                        suffix = f[0] if f and (end < b or not closed) else ""
                        pieces.append((p, end, prefix, suffix))
                        p = end
                for part, (a, b, fence_prefix, fence_suffix) in enumerate(pieces, 1):
                    prefix = f"File: {doc.metadata.get('file_path', '')}\nSection: {' > '.join(headings)}\n\n" + (fence_prefix or "")
                    suffix = ("\n" + fence_suffix + "\n") if fence_suffix else ""
                    metadata = dict(doc.metadata, kind="docs", heading_path=headings,
                                    section_ordinal=ordinal, part_ordinal=part,
                                    char_start=a, char_end=b,
                                    line_start=bisect.bisect_right(offsets, a),
                                    line_end=bisect.bisect_right(offsets, b - 1),
                                    source_prefix_chars=len(prefix), source_suffix_chars=len(suffix),
                                    fence_continuation=bool(fence_prefix),
                                    fence_synthetic_close=bool(fence_suffix))
                    service = [k for k in metadata if k not in {"kind", "file_path", "heading_path", "file_name"}]
                    output.append(TextNode(text=prefix + text[a:b] + suffix, metadata=metadata,
                                           excluded_embed_metadata_keys=service,
                                           excluded_llm_metadata_keys=service,
                                           relationships={NodeRelationship.SOURCE: doc.as_related_node_info()}))
        return output
