"""Offline elastic channel planning."""

from ..cad.elastic_channel import ChannelSegment, Step, Total, plan_channel
from ..protocol import BridgeRPCError
from .common import OFFLINE, error_result, ok_result


def register_channel_tools(mcp, knowledge=None):
    @mcp.tool(
        name="md_plan_elastic_channel",
        annotations=OFFLINE,
        description=(
            "Offline. Budget one elastic opening, cuff, waist, casing or textile channel in mm. "
            "List consecutive segments with unique name, cut_length_mm and optional target_length_mm. "
            "Specify target_total_mm to divide the remaining length in proportion to unassigned cuts. "
            "Within a segment, optional parallel_cut_lengths_mm maps other row or layer names to "
            "their own cuts sharing this target. Returns absolute trial ratios and rounded contour "
            "percentages. max_step_pct is the maximum change in percentage points. No MD access."
        ),
    )
    def elastic_channel(
        segments: list[ChannelSegment],
        target_total_mm: Total | None = None,
        max_step_pct: Step = 10,
    ):
        try:
            result = plan_channel(segments, target_total_mm, max_step_pct)
            if knowledge:
                result.update(knowledge.hints(signals=["elastic_channel"]))
            return ok_result(result)
        except ValueError as exc:
            return error_result(BridgeRPCError("GEOMETRY_INVALID", str(exc)))
