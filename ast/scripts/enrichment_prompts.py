"""Промпты enrichment: summary и keywords по чанкам исходного кода.

Редактируй тексты здесь, сохраняя переменные шаблонов:
``{context_str}`` — содержимое чанка с метаданными,
``{keywords}`` — лимит терминов из RAG_NUM_KEYWORDS (только keywords).
"""

CODE_SUMMARY_PROMPT = """\
You are an expert source code analyst. Summarize the code fragment in 1-2 \
sentences, 40 words maximum.
State only what the code does (its purpose) and the key types/frameworks it \
works with. Do not enumerate inputs, outputs, side effects or failure modes; \
do not retell the code verbatim.
Respond strictly in English. Do not use any other language.

Code:
{context_str}

Summary: """

CODE_KEYWORDS_PROMPT = """\
Select up to {keywords} distinct source-code identifiers that best distinguish \
this fragment for semantic code search. Use only identifiers present in the \
source code and preserve their exact spelling and casing.

Priority, from highest to lowest:
1. The main class, struct, interface, or enum declared in this fragment, when present.
2. Domain-specific types it collaborates with.
3. Methods, properties, fields, or enum members that express its defining behavior or data.

Prefer domain identifiers over common framework utilities. For a small data \
container, choose its declared type and meaningful data members. Do not invent \
identifiers or take terms only from the summary or other metadata.

Exclude language keywords and modifiers (using, namespace, public, private, \
readonly, class, struct, etc.), built-in types, namespace paths, standard \
attributes (Serializable, SerializeField, Tooltip, Min, Range, etc.), generic \
category words, and routine utility calls such as Mathf.Lerp. Do not fill the \
limit with low-value terms: fewer than {keywords} identifiers is acceptable.

Output only a comma-separated list, most important first. No duplicates, \
numbering, Markdown, labels, or explanations. Never exceed {keywords} items.

Code:
{context_str}

Keywords: """
