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
List up to {keywords} concrete technical terms found in the code fragment: \
class, interface or method names, frameworks, protocols, or design patterns \
that the code actually uses. Take identifiers from the code itself; never \
output generic category words such as "entities", "technologies", "patterns", \
"APIs", "classes". Format: strictly comma-separated, no numbering, no \
explanations.

Code:
{context_str}

Keywords: """
