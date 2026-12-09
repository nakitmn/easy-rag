"""Markdown body spans with explicit synthetic context (see docs/splitting.md).

Opening YAML mapping frontmatter is archived in Document.text, not retrieval.
Body spans are exact, ordered and nonoverlapping. The character budget includes
table/fence wrappers; the historical File/Section context is counted separately.
This is a top-level Markdown splitter, not a CommonMark renderer.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass
import re
from typing import Sequence

import yaml
from llama_index.core.schema import BaseNode, NodeRelationship, TextNode, TransformComponent

SPLITTER_POLICY = "markdown-v3-structural-packing"
_OPEN = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*?)(?:\r?\n)?$")
_ATX = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?)|[ \t]*)(?:\r?\n)?$")
_SETEXT = re.compile(r"^ {0,3}(=+|-+)[ \t]*(?:\r?\n)?$")
_RULE = re.compile(r"^ {0,3}(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,})(?:\r?\n)?$")


def opening(line: str):
    match = _OPEN.match(line)
    if match and not (match[1][0] == "`" and "`" in match[2]):
        return match[1], line.rstrip("\r\n")
    return None


def closes(line: str, fence: tuple[str, str]) -> bool:
    return bool(re.match(r"^ {0,3}" + re.escape(fence[0][0]) +
                         "{" + str(len(fence[0])) + r",}[ \t]*(?:\r?\n)?$", line))


def frontmatter_end(text: str) -> int:
    """Only a closed, valid opening YAML mapping (or empty YAML) is metadata.

    Accept an optional BOM and ---/ ... closing markers on their own lines.
    Invalid/unclosed/scalar/sequence candidates remain ordinary Markdown. BaseLoader
    validates syntax without constructing arbitrary objects or interpreting types.
    No values are serialized into node metadata and no size limit is imposed.
    """
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].removeprefix("\ufeff").rstrip("\r\n") != "---":
        return 0
    end = len(lines[0])
    for i, line in enumerate(lines[1:], 1):
        end += len(line)
        if line.rstrip("\r\n") not in {"---", "..."}:
            continue
        try:
            value = yaml.compose("".join(lines[1:i]), Loader=yaml.BaseLoader)
        except yaml.YAMLError:
            return 0
        return end if value is None or isinstance(value, yaml.MappingNode) else 0
    return 0


def pipe_cells(line: str) -> list[str] | None:
    """GFM-style unescaped pipes; escaped pipes stay in their original cells."""
    value = line.rstrip("\r\n")
    if len(value) - len(value.lstrip(" ")) > 3:
        return None
    value = value.strip()
    cuts = []
    slashes = 0
    for i, char in enumerate(value):
        if char == "|" and slashes % 2 == 0:
            cuts.append(i)
        slashes = slashes + 1 if char == "\\" else 0
    if not cuts:
        return None
    bounds = [-1, *cuts, len(value)]
    cells = [value[a + 1:b].strip() for a, b in zip(bounds, bounds[1:])]
    if cuts[0] == 0:
        cells.pop(0)
    if cuts[-1] == len(value) - 1:
        cells.pop()
    return cells


def table_at(lines: list[str], i: int, stop: int) -> tuple[int, int] | None:
    if i + 1 >= stop or opening(lines[i]) or _ATX.match(lines[i]):
        return None
    header, delimiter = pipe_cells(lines[i]), pipe_cells(lines[i + 1])
    if (not header or not delimiter or len(header) != len(delimiter) or
            not all(re.fullmatch(r":?-+:?", cell) for cell in delimiter)):
        return None
    j = i + 2
    while j < stop and pipe_cells(lines[j]) and not opening(lines[j]) and not _ATX.match(lines[j]):
        j += 1
    return i + 2, j


@dataclass
class Piece:
    start: int
    end: int
    prefix: str = ""
    suffix: str = ""
    fence_continuation: bool = False
    fence_synthetic_close: bool = False
    table_start: int | None = None
    table_header_end: int | None = None
    table_continuation: bool = False
    row_fragment: bool = False


class MarkdownSplitter(TransformComponent):
    max_chars: int

    def _error(self, doc, a: int, b: int, reason: str):
        raise ValueError(f"Markdown budget {self.max_chars}: {reason}; "
                         f"{doc.metadata.get('file_path', doc.node_id)} source [{a}:{b}]")

    def _table(self, doc, text, offsets, a, header_end, b, leading_start=None):
        """Prefer whole rows; an overlong data row is explicitly a fragment."""
        initial = a if leading_start is None else leading_start
        if b - initial <= self.max_chars:
            # A complete table needs no repeated-schema metadata. It remains an
            # atomic block and may share a node with neighboring prose/fences.
            return [Piece(initial, b)]
        schema = text[a:header_end]
        if len(schema) >= self.max_chars:
            self._error(doc, a, header_end, "table schema leaves no room for data")
        pieces = []
        p = initial
        while p < b:
            li = bisect.bisect_right(offsets, p) - 1
            row_start = offsets[li]
            continuation = p > initial
            prefix = schema if continuation else ""

            def fragment_prefix():
                position = max(p, header_end)
                row_start = offsets[bisect.bisect_right(offsets, position) - 1]
                cells = pipe_cells(text[row_start:position] + "x")
                column = len(cells) if cells else 1
                return (schema if continuation else "") + f"[Table row fragment; column {column}; offset {position - row_start}]\n"

            def fit(context):
                end = min(p + self.max_chars - len(context), b)
                boundary = text.rfind("\n", p, end)
                if end < b and boundary >= p and boundary + 1 > (header_end if p == initial else p):
                    end = boundary + 1
                return end

            end = fit(prefix)
            fragment = p != row_start or (end < b and text[end - 1] != "\n")
            if fragment:
                # First part may include the raw schema and preceding prose;
                # describe the data row, not that prose, in the fragment label.
                prefix = fragment_prefix()
                end = fit(prefix)
            if end < b and not text[end:b].strip():
                # The final blank lines belong to the table's source, too. Move
                # its last row into the final part rather than vectorize blanks.
                last = p + len(text[p:b].rstrip()) - 1
                row = offsets[bisect.bisect_right(offsets, last) - 1]
                if row > max(p, header_end):
                    end = row
                else:
                    fragment = True
                    prefix = fragment_prefix()
                    end = min(fit(prefix), (max(p, header_end) + last + 1) // 2)
            if end <= p:
                self._error(doc, a, header_end, "table schema/fragment context leaves no room for data")
            if p == initial and end <= header_end:
                self._error(doc, a, header_end, "table schema/fragment context and first row cannot fit")
            pieces.append(Piece(p, end, prefix=prefix, table_start=a,
                                table_header_end=header_end, table_continuation=continuation,
                                row_fragment=fragment or (end < b and text[end - 1] != "\n")))
            p = end
        return pieces

    def _block(self, doc, text, a, b, fence=None, closed=False, *, tail_end=None,
               leading_start=None, content_start=None):
        initial = a if leading_start is None else leading_start
        if fence:
            fence_lines = text[a:b].splitlines(keepends=True)
            content_start = a + len(fence_lines[0])
            content_end = b - len(fence_lines[-1]) if closed else b
        else:
            content_start = initial if content_start is None else content_start
            content_end = b
        b = b if tail_end is None else tail_end
        suffix = "\n" + fence[0] + "\n" if fence and not closed else ""
        if b - initial + len(suffix) <= self.max_chars:
            return [Piece(initial, b, suffix=suffix, fence_synthetic_close=bool(suffix))]
        pieces = []
        p = initial
        while p < b:
            prefix = fence[1] + "\n" if fence and p > initial else ""
            suffix = "\n" + fence[0] + "\n" if fence else ""
            room = self.max_chars - len(prefix) - len(suffix)
            if room < 1:
                self._error(doc, a, b, "fence wrappers leave no room for source")
            end = b if closed and b - p + len(prefix) <= self.max_chars else min(p + room, b)
            boundary = text.rfind("\n", p, end)
            meaningful_start = max(p, content_start)
            if end < b and boundary >= meaningful_start and text[meaningful_start:boundary + 1].strip():
                end = boundary + 1
            if end < b and not text[max(end, content_start):content_end].strip():
                # Keep actual body with the raw closer/whitespace. Prefer moving
                # the final complete code line; bisect a single overlong line.
                last = meaningful_start + len(text[meaningful_start:content_end].rstrip()) - 1
                line_start = text.rfind("\n", meaningful_start, last) + 1
                end = line_start if line_start > meaningful_start else (meaningful_start + last + 1) // 2
            if fence and p == initial and end < content_start:
                self._error(doc, a, b, "opening fence exceeds available source budget")
            if end <= meaningful_start or not text[meaningful_start:min(end, content_end)].strip():
                self._error(doc, a, b, "structural delimiters/whitespace leave no room for body")
            suffix = suffix if end < b or not closed else ""
            pieces.append(Piece(p, end, prefix, suffix, bool(prefix), bool(suffix)))
            p = end
        return pieces

    def __call__(self, nodes: Sequence[BaseNode], **kwargs) -> list[TextNode]:
        if self.max_chars < 1:
            raise ValueError("Markdown budget must be positive")
        output = []
        for doc in nodes:
            text = doc.get_content()
            if not text:
                continue
            body_start = frontmatter_end(text)
            if body_start and not text[body_start:].strip():
                # The full source Document is still persisted by update_index.
                continue
            lines = text.splitlines(keepends=True)
            offsets = [0]
            for line in lines:
                offsets.append(offsets[-1] + len(line))
            sections = []
            stack: list[tuple[int, str]] = []
            start = body_start
            content_start = body_start
            heading_path: list[str] = []
            fence = None
            i = bisect.bisect_left(offsets, body_start)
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
                table = table_at(lines, i, len(lines))
                if table:
                    i = table[1]
                    continue
                atx = _ATX.match(line)
                setext = (i + 1 < len(lines) and line.strip() and not _RULE.match(line) and
                          not line.startswith(("    ", "\t")) and _SETEXT.match(lines[i + 1]))
                if atx or setext:
                    level = len(atx[1]) if atx else (1 if setext[1][0] == "=" else 2)
                    title = re.sub(r"[ \t]+#+[ \t]*$", "", atx[2] or "").strip() if atx else line.strip()
                    if text[start:offsets[i]].strip():
                        sections.append((start, offsets[i], heading_path, content_start))
                        start = offsets[i]
                    stack = [h for h in stack if h[0] < level] + [(level, title)]
                    heading_path = [h[1] for h in stack]
                    content_start = offsets[i + (1 if atx else 2)]
                    if not atx:
                        i += 1
                i += 1
            sections.append((start, len(text), heading_path, content_start))

            # A heading with no own body is structural context for its first
            # descendant. Carry its exact source forward, retaining provenance.
            grouped = []
            leading = []
            group_start = None
            for index, (a, b, headings, content_start) in enumerate(sections):
                descendant = (index + 1 < len(sections) and headings and
                              len(sections[index + 1][2]) > len(headings) and
                              sections[index + 1][2][:len(headings)] == headings)
                if descendant and not text[content_start:b].strip():
                    group_start = a if group_start is None else group_start
                    leading.append(dict(char_start=a, char_end=b, heading_path=headings))
                    continue
                grouped.append((a if group_start is None else group_start, b, headings, content_start, leading))
                group_start, leading = None, []

            for ordinal, (section_start, section_end, headings, content_start, leading) in enumerate(grouped, 1):
                pieces = []
                p = section_start
                stop = bisect.bisect_left(offsets, section_end)
                while p < section_end:
                    li = bisect.bisect_right(offsets, p) - 1
                    f = opening(lines[li])
                    table = table_at(lines, li, stop) if not f else None
                    end = offsets[li + 1]
                    closed = False
                    carry_heading = (pieces and pieces[-1].start == section_start and
                                     content_start > section_start and p >= content_start and
                                     not text[content_start:p].strip())
                    if table:
                        header_end, table_end = offsets[table[0]], offsets[table[1]]
                        end = table_end
                        while end < section_end:
                            j = bisect.bisect_right(offsets, end) - 1
                            if lines[j].strip():
                                break
                            end = offsets[j + 1]
                        leading_start = None
                        if carry_heading or (table_end - p > self.max_chars and pieces and
                                not pieces[-1].prefix and not pieces[-1].suffix and
                                header_end - pieces[-1].start < self.max_chars and
                                (table[0] == table[1] or
                                 offsets[table[0] + 1] - pieces[-1].start <= self.max_chars)):
                            # Carry preceding prose/section title into the first
                            # part rather than emit a heading-only retrieval node.
                            leading_start = pieces.pop().start
                        new = self._table(doc, text, offsets, p, header_end, end, leading_start)
                    else:
                        if f:
                            j = li + 1
                            while end < section_end and j < len(lines):
                                end = offsets[j + 1]
                                if closes(lines[j], f):
                                    closed = True
                                    break
                                j += 1
                        source_end = min(end, section_end)
                        if f and closed:
                            while end < section_end:
                                j = bisect.bisect_right(offsets, end) - 1
                                if lines[j].strip():
                                    break
                                end = offsets[j + 1]
                        leading_start = pieces.pop().start if carry_heading else None
                        new = self._block(doc, text, p, source_end, f, closed, tail_end=end,
                                          leading_start=leading_start, content_start=content_start if carry_heading else None)
                    if (len(new) == 1 and not new[0].prefix and not new[0].suffix and pieces and
                            not pieces[-1].suffix and
                            not pieces[-1].fence_continuation and
                            new[0].end - pieces[-1].start + len(pieces[-1].prefix) <= self.max_chars):
                        pieces[-1].end = new[0].end
                    else:
                        pieces.extend(new)
                    p = end
                for part, piece in enumerate(pieces, 1):
                    a, b = piece.start, piece.end
                    context = f"File: {doc.metadata.get('file_path', '')}\nSection: {' > '.join(headings)}\n\n"
                    prefix = context + piece.prefix
                    metadata = dict(doc.metadata, kind="docs", heading_path=headings,
                                    section_ordinal=ordinal, part_ordinal=part,
                                    char_start=a, char_end=b, body_start=body_start,
                                    leading_heading_spans=[h for h in leading if h['char_start'] < b and h['char_end'] > a],
                                    line_start=bisect.bisect_right(offsets, a),
                                    line_end=bisect.bisect_right(offsets, b - 1),
                                    source_prefix_chars=len(prefix), source_suffix_chars=len(piece.suffix),
                                    context_prefix_chars=len(context),
                                    fence_continuation=piece.fence_continuation,
                                    fence_synthetic_close=piece.fence_synthetic_close,
                                    table_start=piece.table_start, table_header_end=piece.table_header_end,
                                    table_continuation=piece.table_continuation, table_row_fragment=piece.row_fragment)
                    service = [k for k in metadata if k not in {"kind", "file_path", "heading_path", "file_name"}]
                    output.append(TextNode(text=prefix + text[a:b] + piece.suffix, metadata=metadata,
                                           excluded_embed_metadata_keys=service,
                                           excluded_llm_metadata_keys=service,
                                           relationships={NodeRelationship.SOURCE: doc.as_related_node_info()}))
        return output
