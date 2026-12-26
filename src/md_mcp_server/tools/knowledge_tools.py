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
            "Filter kind by technique, component, combination or style. category filters styles. "
            "Use template and topic to narrow candidates. "
            "Omit query to browse. Follow IDs with md_get_construction_guide. Offline, read-only."
        ),
    )
    def search(
        query: str = "",
        template: str = "",
        topic: str = "",
        limit: int = 6,
        offset: int = 0,
        kind: str = "",
        category: str = "",
    ):
        try:
            if not 1 <= limit <= 12 or offset < 0 or len(query) > 512:
                raise ValueError("Use limit 1..12, nonnegative offset and at most 512 characters.")
            data = knowledge.search(query, template, topic, limit, offset, kind, category)
            return ok_result(dict(data, using_fallback=knowledge.fallback))
        except ValueError as exc:
            return error_result(BridgeRPCError("INVALID_PARAMETERS", str(exc)))

    @mcp.tool(
        name="md_get_construction_guide",
        annotations=offline,
        description=(
            "Read 1..6 IDs from search or knowledge.ids. Follow used_by up to assemblies and styles, "
            "components and techniques down to parts and operations. Returns relevant inputs, steps, "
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

    @mcp.tool(
        name="md_plan_construction",
        annotations=offline,
        description=(
            "Resolve a combination or style ID into measured mm paper patterns and ordered dry-run "
            "requests offline. Inspect steps[].block, then override parameters by block name. "
            "Use body in mm for wearables, parameters only for objects. Follow schedule in order, "
            "preview each piece_stage, verify manual_joins and external_seams before simulation."
        ),
    )
    def construct(
        id: str,
        body: dict[str, float] | None = None,
        parameters: dict[str, dict[str, int | float | str]] | None = None,
        prefix: str = "Draft",
        require_body: bool = False,
    ):
        try:
            result = knowledge.construction(id, body, parameters, prefix, require_body)
            return ok_result(dict(result, using_fallback=knowledge.fallback))
        except (ValueError, ArithmeticError) as exc:
            return error_result(BridgeRPCError("INVALID_PARAMETERS", str(exc)))
