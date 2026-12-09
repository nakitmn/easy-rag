"""Code-only enrichment inputs, independent of generated node metadata."""
from __future__ import annotations

from llama_index.core.extractors import KeywordExtractor, SummaryExtractor
from llama_index.core.prompts import PromptTemplate
from llama_index.core.schema import BaseNode, MetadataMode, TextNode


def render_code_context(node: BaseNode) -> str:
    """Keep raw code and AST scope, never filename or a previous LLM response.

    ``code_context`` is the splitter's exact enclosing declaration names for a
    continuation. It locates the fragment but does not supply missing behavior.
    Do not use the node's text_template: BaseExtractor rewrites it between stages.
    """
    source = node.get_content(metadata_mode=MetadataMode.NONE)
    scope = node.metadata.get("code_context", "")
    return (
        "Enclosing source declarations (names only, not behavior):\n"
        f"{scope or '(none)'}\n\nSource fragment:\n{source}"
    )


class CodeSummaryExtractor(SummaryExtractor):
    @classmethod
    def class_name(cls) -> str:
        return "CodeSummaryExtractorV1"

    async def _agenerate_node_summary(self, node: BaseNode) -> str:
        if self.is_text_node_only and not isinstance(node, TextNode):
            return ""
        summary = await self.llm.apredict(
            PromptTemplate(template=self.prompt_template),
            context_str=render_code_context(node),
        )
        # Upstream silently omits section_summary on an empty response. Preserve
        # the file preparation failure path instead of publishing missing data.
        if not summary.strip():
            raise ValueError(f"Empty code summary response for node {node.node_id}")
        return summary.strip()


class CodeKeywordExtractor(KeywordExtractor):
    @classmethod
    def class_name(cls) -> str:
        return "CodeKeywordExtractorV1"

    async def _aextract_keywords_from_node(self, node: BaseNode) -> dict[str, str]:
        if self.is_text_node_only and not isinstance(node, TextNode):
            return {}
        keywords = await self.llm.apredict(
            PromptTemplate(template=self.prompt_template),
            keywords=self.keywords,
            context_str=render_code_context(node),
        )
        return {"excerpt_keywords": keywords.strip()}
