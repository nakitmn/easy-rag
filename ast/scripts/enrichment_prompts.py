"""Промпты enrichment: summary и keywords по чанкам исходного кода.

Редактируй тексты здесь, сохраняя переменные шаблонов:
``{context_str}`` — исходный код чанка и имена охватывающих AST-деклараций,
``{keywords}`` — лимит терминов из RAG_NUM_KEYWORDS (только keywords).
"""

CODE_SUMMARY_PROMPT = """\
You are an expert source code analyst. Summarize the code fragment in 1-2 \
sentences, 40 words maximum.
State only what the code does (its purpose) and the key types/frameworks it \
works with. Do not enumerate inputs, outputs, side effects or failure modes; \
do not retell the code verbatim.
Respond strictly in English. Do not use any other language.

Ground every behavior claim in the Source fragment below. Describe this fragment, \
not an imagined implementation of its enclosing type. Enclosing declaration names \
only locate a continuation; they do not prove behavior. Never infer functionality \
from a file name, namespace, type name, or a previous summary. If only imports, \
declaration headers or delimiters are present, describe that limited evidence and \
explicitly state that behavior cannot be determined. Do not invent missing code.

Preserve the meaning of data: use source comments together with declared types \
and expressions to identify what a value represents, its units and any special \
values. Do not recast a stored quantity as a ratio or interpolation factor unless \
the source supports that meaning. Distinguish storing or describing data from \
performing operations: a data carrier or lookup table does not itself execute \
the behavior its values describe. Prefer a precise, source-supported description \
over a plausible broader purpose; omit unsupported details, not useful facts.

Source context:
{context_str}

Summary: """

CODE_KEYWORDS_PROMPT = """\
Select up to {keywords} distinct source-code identifiers that best distinguish \
this fragment for semantic code search. Use identifiers from the Source fragment \
or the exact enclosing source declaration names, preserving spelling and casing.

Priority, from highest to lowest:
1. The main class, struct, interface, or enum declared here or named as its enclosing source declaration.
2. Domain-specific types it collaborates with.
3. Methods, properties, fields, or enum members that express its defining behavior or data.

Prefer domain identifiers over common framework utilities. For a small data \
container, choose its declared type and meaningful data members. Do not invent \
identifiers or take terms from generated summaries or unrelated metadata. \
Enclosing declaration names identify the owner of a continuation; they do not \
prove behavior. If there are no qualifying identifiers, return an empty list \
rather than guessing.

Exclude language keywords and modifiers (using, namespace, public, private, \
readonly, class, struct, etc.), built-in types, namespace paths, standard \
attributes (Serializable, SerializeField, Tooltip, Min, Range, etc.), generic \
category words, and routine utility calls such as Mathf.Lerp. Do not fill the \
limit with low-value terms: fewer than {keywords} identifiers is acceptable.

Output only a comma-separated list, most important first. No duplicates, \
numbering, Markdown, labels, or explanations. Never exceed {keywords} items.

Source context:
{context_str}

Keywords: """
