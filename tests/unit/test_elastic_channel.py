"""Offline channel budgets in mm, independent of support type and edge indices."""

from itertools import pairwise
from unittest.mock import Mock

import pytest

from md_mcp_server.cad.elastic_channel import plan_channel
from md_mcp_server.config import ServerConfig


def span(name, cut, target=None, **rows):
    return dict(name=name, cut_length_mm=cut, target_length_mm=target, parallel_cut_lengths_mm=rows)


def test_fixed_and_proportional_spans_count_parallel_rows_once():
    plan = plan_channel(
        [span("front", 280, 210, facing=300), span("left", 100), span("right", 200, strip=240)],
        target_total_mm=390,
    )
    assert plan["cut_total_mm"] == 580
    assert plan["target_total_mm"] == 390
    front, left, right = plan["segments"]
    assert front["target_span_mm"] == [0, 210] and front["allocation"] == "specified"
    assert left["target_span_mm"] == [210, 270] and right["target_span_mm"] == [270, 390]
    assert left["ratio"] == right["ratio"] == 0.6
    assert front["ratio"] == 0.75
    assert front["parallel"][0]["ratio"] == 0.7
    assert right["parallel"][0]["ratio"] == 0.5
    assert right["target_length_mm"] == right["parallel"][0]["target_length_mm"] == 120


def test_synchronized_trials_are_absolute_and_report_contour_rounding():
    plan = plan_channel([span("panel", 300, 200, edge=500), span("tab", 100, 100)], max_step_pct=13)
    assert plan["stage_count"] == 5
    panel, tab = plan["segments"]
    assert panel["edge_ratio_pct"] == 67
    assert panel["edge_error_mm"] == plan["edge_total_error_mm"] == 1
    assert panel["parallel"][0]["trial_ratios"] == pytest.approx([0.88, 0.76, 0.64, 0.52, 0.4])
    for line in (panel, panel["parallel"][0], tab):
        ratios = line["trial_ratios"]
        pct = line["edge_trial_pct"]
        assert len(ratios) == len(pct) == 5
        assert ratios[-1] == line["ratio"]
        assert pct[-1] == line["edge_ratio_pct"]
        assert all(0 <= a - b <= 0.13 + 1e-12 for a, b in pairwise([1, *ratios]))
        assert all(0 <= a - b <= 13 for a, b in pairwise([100, *pct]))


def test_decimal_budgets_and_no_contraction_do_not_create_spurious_stages():
    plan = plan_channel([span("a", 20.1, 20.1), span("b", 10.2)], 30.3)
    assert plan["stage_count"] == 0
    assert plan["segments"][1]["trial_ratios"] == []
    plan = plan_channel([span("a", 20.1, 20.1), span("b", 10.2, 10.2)], 30.3)
    assert plan["target_total_mm"] == 30.3
    assert plan_channel([span("a", 100, 1)])["segments"][0]["ratio"] == 0.01


@pytest.mark.parametrize(
    "segments,total",
    [
        ([], 15),
        ([span("x", 100)], None),
        ([span("x", 100, 80)], 79),
        ([span("x", 100, 80), span("y", 10)], 80),
        ([span("x", 100, 80), span("y", 10)], 79),
        ([span("x", 100, 80), span("y", 10)], 91),
        ([span("x", 100), span("y", 20)], 1),
        ([span("x", 100)], 101),
        ([span("x", 100, 101)], None),
        ([span("x", 100, 10, parallel=8)], None),
        ([span("x", 100, 10, parallel=1001)], None),
        ([span("x", 100, 0)], None),
        ([span("x", -2)], 10),
        ([span("x", True)], 1),
        ([span("x", 100)], True),
        ([span("x", float("inf"))], 1),
        ([span("x", 100)], float("nan")),
        ([span(" x ", 100), span("X", 100)], 10),
        ([span(" ", 100)], 10),
        ([span("x", 100, **{" X ": 95})], 10),
        ([span("x", 100, **{" ": 95})], 10),
        ([span("x", 100, **{"y": 95, " Y ": 103})], 10),
        ([span("x", 100, **{str(i): 100 for i in range(64)})], 10),
        ([span("x", 100) | {"unused": 12}], 10),
    ],
)
def test_impossible_or_ambiguous_allocations_fail(segments, total):
    with pytest.raises(ValueError):
        plan_channel(segments, total)


@pytest.mark.parametrize("step", [0, 26, 2.5, True])
def test_invalid_percentage_step_is_rejected(step):
    with pytest.raises(ValueError):
        plan_channel([span("valance", 100)], 50, step)


async def test_mcp_channel_is_discoverable_and_offline(tmp_path, monkeypatch):
    from md_mcp_server.knowledge import Knowledge
    from md_mcp_server.server import create_server

    monkeypatch.delenv("MD_MCP_KNOWLEDGE_DIR", raising=False)
    hints = Mock(return_value={"knowledge": {"ids": ["method"]}})
    monkeypatch.setattr(Knowledge, "hints", hints)
    mcp, client = create_server(ServerConfig(state_dir=tmp_path, toolsets=("authoring",)))
    client.call = Mock(side_effect=AssertionError("Unexpected host call"))
    client.resolve_instance = Mock(side_effect=AssertionError("Unexpected host lookup"))
    try:
        name = "md_plan_elastic_channel"
        tool = next(t for t in await mcp.list_tools() if t.name == name)
        assert tool.annotations.read_only_hint and not tool.annotations.open_world_hint
        args = dict(segments=[span("edge", 900, binding=600)], target_total_mm=450)
        response = await mcp.call_tool(name, args)
        assert not response.is_error, response.content
        data = response.structured_content
        assert data["local_only"] and data["segments"][0]["ratio"] == 0.5
        assert data["knowledge"]["ids"] == ["method"]
        hints.assert_called_once_with(signals=["elastic_channel"])
        fail = await mcp.call_tool(name, args | {"target_total_mm": 650})
        assert fail.is_error and "GEOMETRY_INVALID" in fail.content[0].text
        client.call.assert_not_called()
        client.resolve_instance.assert_not_called()
    finally:
        client.close_all()
