"""Read-only retrieval for planning and troubleshooting."""

from mcp.types import ToolAnnotations

from ..knowledge import Knowledge
from ..protocol import BridgeRPCError
from .common import error_result, ok_result


def register_knowledge_tools(mcp, knowledge: Knowledge):
    offline = ToolAnnotations(
        read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
    )

    @mcp.tool(
        name="md_search_knowledge",
        annotations=offline,
        description=(
            "Start here before construction or troubleshooting. Search reusable techniques by part, "
            "mechanism or symptom in Chinese or English (e.g. 'lapel', '袖口抽褶', '领尖翘起'). "
            "Split complex looks into components. Optional template and topic filters. "
            "Omit query to browse. Follow IDs with md_get_construction_guide. Offline, read-only."
        ),
    )
    def search(
        query: str = "", template: str = "", topic: str = "", limit: int = 6, offset: int = 0
    ):
        try:
            if not 1 <= limit <= 12 or offset < 0 or len(query) > 512:
                raise ValueError("Use limit 1..12, nonnegative offset and at most 512 characters.")
            data = knowledge.search(query, template, topic, limit, offset)
            return ok_result(dict(data, using_fallback=knowledge.fallback))
        except ValueError as exc:
            return error_result(BridgeRPCError("INVALID_PARAMETERS", str(exc)))

    @mcp.tool(
        name="md_get_construction_guide",
        annotations=offline,
        description=(
            "Read 1..6 technique IDs from search or knowledge.ids. Returns required inputs, steps, "
            "diagnostic fixes, checks, limitations, related IDs and optional offline example_call. "
            "Use measured dimensions before fitting. Never treats examples as scene authorization."
        ),
    )
    def guides(ids: list[str]):
        try:
            if not 1 <= len(ids) <= 6:
                raise ValueError("Request 1..6 distinct technique IDs.")
            return ok_result(dict(knowledge.guides(ids), using_fallback=knowledge.fallback))
        except ValueError as exc:
            return error_result(BridgeRPCError("INVALID_PARAMETERS", str(exc)))
