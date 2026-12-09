"""Contiguous C# chunks selected at code-unit boundaries, never AST flushes.

No source is synthesised or overlapped. Coordinates here are characters in the
Document body; tree-sitter byte coordinates are converted once at the edge.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass


CHUNK_POLICY = "csharp-structural-v4"

_CONTAINERS = {
    "namespace_declaration", "class_declaration", "struct_declaration",
    "interface_declaration", "record_declaration", "enum_declaration",
}
_SERVICE = {"using_directive", "extern_alias_directive", "comment",
            "file_scoped_namespace_declaration"}
_MEMBERS = {
    "method_declaration", "constructor_declaration", "destructor_declaration",
    "operator_declaration", "conversion_operator_declaration", "property_declaration",
    "indexer_declaration", "event_declaration", "event_field_declaration",
    "field_declaration", "delegate_declaration", "enum_member_declaration",
    "accessor_declaration", "local_function_statement",
}
_ELEMENT_LISTS = {"initializer_expression", "collection_expression"}


def _content_leaf(node, value):
    # Literal *contents* are code even when they consist entirely of punctuation.
    # Quote delimiters, braces and separators are never substantive on their own.
    if node.type in {"raw_string_start", "raw_string_end", "string_literal_encoding"}:
        return False
    return (any(c.isalnum() or c == "_" for c in value) or bool(value) and node.type in {
        "string_content", "string_literal_content", "raw_string_content",
        "verbatim_string_literal", "character_literal", "character_literal_content",
    })


def _leaf_ranges(node, value, start, end):
    if not _content_leaf(node, value):
        return []
    if node.type == "verbatim_string_literal":
        # This grammar exposes the entire @"..." token as one leaf. Its quotes
        # must not qualify as literal contents when reserving a substantive tail.
        left, right = value.find('"') + 1, value.rfind('"')
        return [(start + left, start + right)] if left < right else []
    return [(start, end)]


def _character_offsets(text):
    offsets = {0: 0}
    byte = 0
    for char, value in enumerate(text, 1):
        byte += len(value.encode("utf-8"))
        offsets[byte] = char
    return offsets


def _identity_tokens(parts, raw):
    """Render only selected identity AST leaves, never their intervening trivia."""
    tokens = []
    stack = list(reversed(parts))
    while stack:
        part = stack.pop()
        if part.type == "comment":
            continue
        if part.children:
            stack.extend(reversed(part.children))
        else:
            tokens.append(raw[part.start_byte:part.end_byte].decode("utf-8"))
    result = ""
    previous = ""
    def word(char):
        return char.isalnum() or char in "_@\\"
    for token in tokens:
        # Qualified/generic/array names keep punctuation, while keywords and
        # adjacent words (including tuple element names) need separation.
        if previous and token and (previous in {"implicit", "explicit", "operator", "checked"} or
                                   word(token[0]) and (word(previous[-1]) or previous[-1] in "?]>*)")):
            result += " "
        result += token
        previous = token
    return result


@dataclass
class SourceScopes:
    scopes: list[tuple[int, int, str]]
    leaves: list[tuple[int, int]]

    def context(self, start: int, end: int) -> str:
        # A leading close delimiter/comment may belong to a preceding member.
        # Require scopes to contain all real code tokens and to have begun before
        # this raw slice (otherwise their declarations are already present).
        covered = [(max(start, left), min(end, right)) for left, right in self.leaves
                   if right > start and left < end]
        if not covered:
            return ""
        first, last = covered[0][0], covered[-1][1] - 1
        return " / ".join(label for left, right, label in self.scopes
                          if left < start and left <= first <= last < right)


def source_scopes(splitter, text: str) -> SourceScopes:
    """Small exact owner names for continuations; never copy enclosing bodies."""
    raw = text.encode("utf-8")
    offsets = _character_offsets(text)
    root = splitter._parser.parse(raw).root_node
    scopes = []
    leaves = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == "comment":
            continue
        stack.extend(reversed(node.children))
        # Include keyword leaves (e.g. bare return/break), never delimiters.
        if not node.children:
            leaves.extend(_leaf_ranges(node, raw[node.start_byte:node.end_byte].decode("utf-8"),
                                       offsets[node.start_byte], offsets[node.end_byte]))
        if node.type not in _CONTAINERS | _MEMBERS | {"file_scoped_namespace_declaration"}:
            continue
        name = node.child_by_field_name("name")
        start = offsets[node.start_byte]
        end = (len(text) if node.type == "file_scoped_namespace_declaration"
               else offsets[node.end_byte])
        kind = node.type.removesuffix("_declaration").removesuffix("_statement")
        if kind == "file_scoped_namespace":
            kind = "namespace"
        def exact(part):
            return _identity_tokens([part], raw)
        if node.type in {"field_declaration", "event_field_declaration"}:
            declaration = next((n for n in node.named_children if n.type == "variable_declaration"), None)
            if declaration is not None:
                for variable in declaration.named_children:
                    variable_name = variable.child_by_field_name("name")
                    if variable.type == "variable_declarator" and variable_name is not None:
                        scopes.append((offsets[variable.start_byte], offsets[variable.end_byte],
                                       f"{'event' if kind == 'event_field' else 'field'} {exact(variable_name)}"))
            continue
        if node.type in {"operator_declaration", "conversion_operator_declaration"}:
            keyword = next((n for n in node.children if n.type in {
                "implicit", "explicit", "explicit_interface_specifier", "operator"}), None)
            target = node.child_by_field_name("operator" if node.type == "operator_declaration" else "type")
            if keyword is not None and target is not None:
                # The operator symbol / conversion target is its source name.
                # Do not repeat an arbitrarily large parameter list in metadata.
                identity = _identity_tokens([n for n in node.children
                                             if keyword.start_byte <= n.start_byte and n.end_byte <= target.end_byte], raw)
                scopes.append((start, end, identity))
            continue
        if node.type == "indexer_declaration":
            keyword = next((n for n in node.children if n.type == "this"), None)
            interface = next((n for n in node.named_children if n.type == "explicit_interface_specifier"), None)
            if keyword is not None:
                scopes.append((start, end, "indexer " + (exact(interface) if interface is not None else "") + exact(keyword)))
            continue
        if name is not None:
            identity = exact(name)
            interface = next((n for n in node.named_children if n.type == "explicit_interface_specifier"), None)
            if interface is not None:
                identity = exact(interface) + identity
            if kind == "destructor":
                identity = "~" + identity
            scopes.append((start, end, f"{kind} {identity}"))
    leaves.sort()
    return SourceScopes(scopes, leaves)


def structural_chunks(splitter, text: str) -> list[str]:
    """Prefer shallow declarations/statements; descend only to meet the budget.

    Container headers and delimiters are not units. They stay in the contiguous
    source range of the first/last substantive neighbour. Atomic tokens that are
    themselves over budget use a character fallback (token mode measures every
    candidate). An impossible structural prefix/suffix fails instead of emitting
    an orphan or silently losing source.
    """
    if not text.strip():
        return []
    raw = text.encode("utf-8")
    root = splitter._parser.parse(raw).root_node
    if root.children and root.children[0].type == "ERROR":
        raise ValueError(f"Could not parse code with language {splitter.language}.")
    limit = splitter.max_chars if splitter.count_mode == "char" else splitter.max_tokens

    def size(start, end):
        value = text[start:end].strip()
        return len(value) if splitter.count_mode == "char" else len(splitter._tokenizer(value))

    if size(0, len(text)) <= limit:
        return [text.strip()]

    # UTF-8 bytes -> Python character offsets, including non-ASCII identifiers.
    offsets = _character_offsets(text)

    boundaries: dict[int, int] = {}
    forbidden: set[int] = set()
    trailing_ends: dict[int, int] = {}
    anchors: list[tuple[int, int]] = []
    member_spans: list[tuple[int, int]] = []
    containers: list[tuple[int, int]] = []

    def boundary(pos, rank):
        boundaries[pos] = min(rank, boundaries.get(pos, rank))

    work = [(root, 0, False, None)]
    while work:
        node, depth, substantive, prefix_start = work.pop()
        start, end = offsets[node.start_byte], offsets[node.end_byte]
        service = node.type in _SERVICE
        body = node.child_by_field_name("body")
        container = node.type in _CONTAINERS and body is not None
        if container:
            containers.append((start, end))
            # Keep complete containers as preferred units, even when descending
            # into their members. In particular, do not cut before a closing
            # brace when the whole small type still fits in the current range.
            boundary(start if prefix_start is None else prefix_start, depth)
            boundary(end, depth)
            if prefix_start is not None:
                forbidden.add(start)
            # Empty types are meaningful declarations in their own right.
            members = [n for n in body.named_children if n.type not in _SERVICE]
            if not members:
                substantive = True
            else:
                work.append((body, depth + 1, False, None))
                continue
        if service:
            continue
        unit = node.type in _MEMBERS or node.type.endswith("_statement")
        if node.type in _MEMBERS:
            member_spans.append((start, end))
        if (node.type == "variable_declarator" and node.parent is not None and
                node.parent.parent is not None and node.parent.parent.type in
                {"field_declaration", "event_field_declaration"}):
            variables = [n for n in node.parent.named_children if n.type == "variable_declarator"]
            index = variables.index(node)
            stop = variables[index + 1].start_byte if index + 1 < len(variables) else node.parent.parent.end_byte
            member_spans.append((start, offsets[stop]))
        element = (node.is_named and node.parent is not None and
                   (node.parent.type in _ELEMENT_LISTS or
                    node.type == "variable_declarator" and node.parent.type == "variable_declaration") and
                   node != next((n for n in node.parent.named_children if n.type != "comment" and
                                 (node.parent.type != "variable_declaration" or n.type == "variable_declarator")), None))
        if unit:
            boundary(start if prefix_start is None else prefix_start, depth)
            if prefix_start is not None:
                forbidden.add(start)
            boundary(end, depth)
            substantive = True
        elif element:
            # Break *between* initializer elements, not before their first value
            # or at variable/type/new[]/quote prefixes. The comma stays before
            # the next element and therefore with the preceding source range.
            boundary(start if prefix_start is None else prefix_start, depth)
            if prefix_start is not None:
                forbidden.add(start)
        if not node.children:
            value = text[start:end]
            # AST leaves inside actual declarations/statements supply evidence
            # of code. Structural namespace/type headers cannot qualify alone.
            if substantive:
                anchors.extend(_leaf_ranges(node, value, start, end))
            continue
        pending_comment = None
        previous = None
        children = []
        first_unit = next((child for child in node.named_children if child.type not in _SERVICE), None)
        for child in node.children:
            if child.type == "comment":
                # Leading documentation belongs with the following code unit;
                # a same-line trailing comment belongs with the preceding one.
                leading = previous is None or "\n" in text[offsets[previous.end_byte]:offsets[child.start_byte]]
                if pending_comment is None:
                    if leading:
                        pending_comment = offsets[child.start_byte]
                    elif previous is not None:
                        trailing_ends[offsets[previous.end_byte]] = offsets[child.end_byte]
                previous = child
                continue
            if child == first_unit and node.type in {"block", "declaration_list", "accessor_list"}:
                # The first member/statement/accessor must absorb its enclosing
                # signature/header. Splitting before it would merely emit that
                # header when this first body unit is itself over budget.
                forbidden.add(offsets[child.start_byte])
                if pending_comment is not None:
                    forbidden.add(pending_comment)
            children.append((child, depth + 1, substantive, pending_comment))
            if child.is_named:
                pending_comment = None
            previous = child
        work.extend(reversed(children))
    for old, rank in list(boundaries.items()):
        end = old
        while end in trailing_ends:
            end = trailing_ends[end]
        if end != old:
            boundaries.pop(old)
            boundary(end, rank)
    if not anchors:
        # A file consisting solely of directives/comments is intrinsically a
        # service unit; preserve it too, without pretending there is a method.
        anchors = [(0, len(text.rstrip()))]
    anchors.sort()
    starts = [a for a, _ in anchors]
    ends = [b for _, b in anchors]
    # Never leave only a member/type's closing delimiters for its next neighbour.
    # Merge these lexical tail intervals once, instead of rescanning every owner
    # for each candidate boundary in very large classes.
    tails = []
    for left, right in member_spans + containers:
        index = bisect_left(starts, right) - 1
        if index >= 0 and starts[index] >= left and ends[index] < right:
            tails.append((ends[index], right))
    merged = []
    for left, right in sorted(tails):
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
        else:
            merged.append((left, right))
    tail_starts = [left for left, _ in merged]

    def unsafe_tail(end):
        index = bisect_right(tail_starts, end) - 1
        return index >= 0 and end < merged[index][1]

    def complete_tail(end):
        # The smallest continued owner may be an accessor/local function inside
        # another member. Use the same lexical tails as boundary selection, so
        # all enclosing member/container closes stay with the code they close.
        while True:
            previous = end
            index = bisect_right(tail_starts, end) - 1
            if index >= 0 and end < merged[index][1]:
                end = merged[index][1]
            end = trailing_ends.get(end, end)
            if end == previous:
                return end

    candidates = [end for end in sorted(set(boundaries) - forbidden) if not unsafe_tail(end)]

    def has_code(start, end):
        index = bisect_right(ends, start)
        return index < len(starts) and starts[index] < end

    def continuation_end(start):
        enclosing = [(left, right) for left, right in member_spans if left < start < right]
        if not enclosing:
            return len(text)
        _, stop = min(enclosing, key=lambda span: span[1] - span[0])
        stop = complete_tail(stop)
        return stop if has_code(stop, len(text)) else len(text)

    chunks = []
    start = 0
    while start < len(text):
        while start < len(text) and text[start].isspace():
            start += 1
        if start == len(text):
            break
        stop = continuation_end(start)
        if size(start, stop) <= limit and not unsafe_tail(stop):
            if not has_code(start, stop):
                raise ValueError("AST structural suffix cannot fit beside code within chunk budget")
            chunks.append(text[start:stop].strip())
            start = stop
            continue

        # In char mode this is exact. In token mode BPE size is not monotonic;
        # enumerate AST candidates and explicitly measure the chosen range.
        upper = min(start + limit, stop) if splitter.count_mode == "char" else stop
        choices = [end for end in candidates[bisect_right(candidates, start):bisect_right(candidates, upper)]
                   if has_code(start, end) and has_code(end, len(text)) and size(start, end) <= limit]
        if choices:
            end = min(choices, key=lambda end: (boundaries[end], -end))
        else:
            # Truly overlong leaves/signatures have no fitting AST boundary.
            # Cut the source itself, never drop or duplicate the token. Reserve
            # a substantive tail so punctuation cannot become the last chunk.
            end = upper
            if splitter.count_mode == "token":
                end = start + min(limit, stop - start)
                while end < stop and size(start, end + 1) <= limit:
                    end += 1
            while end > start and (size(start, end) > limit or unsafe_tail(end) or
                                  not has_code(end, len(text))):
                end -= 1
            if end <= start or not has_code(start, end):
                raise ValueError("AST structural prefix/suffix cannot fit beside code within chunk budget")
        chunks.append(text[start:end].strip())
        start = end
    return chunks
