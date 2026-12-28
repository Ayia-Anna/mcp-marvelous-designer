"""Offline checks for fit, temporary changes and centre-front guides."""

from unittest.mock import Mock

import pytest

from md_mcp_server.cad.blocks import generate
from md_mcp_server.config import ServerConfig
from md_mcp_server.knowledge import Knowledge
from md_mcp_server.server import create_server


@pytest.fixture(scope="module")
def library():
    with pytest.MonkeyPatch.context() as env:
        env.delenv("MD_MCP_KNOWLEDGE_DIR", raising=False)
        return Knowledge.load()


@pytest.mark.parametrize(
    "query,template,target,related",
    [
        ("内层暂缩", "", "assembly.sequence", "support.release"),
        ("temporary shrinkage", "", "assembly.sequence", "shaping.balance"),
        ("背部鼓包", "bodice", "shaping.balance", "shaping.dart"),
        ("inner layer bunching", "relaxed_top", "shaping.balance", "assembly.sequence"),
        ("菱形省", "dress", "shaping.dart", "shaping.panel"),
        ("dart drag lines", "top", "shaping.dart", "inspection.dart_fit"),
        ("切割时线距过近", "bodice", "shaping.panel", "assembly.join"),
        ("dart to seam", "top", "shaping.panel", "assembly.patch"),
        ("扣合基准", "jacket", "assembly.closure", "assembly.sequence"),
        ("buttonhole offset", "dress", "assembly.closure", "assembly.facing"),
    ],
)
def test_symptom_to_next_check(library, query, template, target, related):
    hits = library.search(query, template, "", 3, 0, "technique")
    assert target in {hit["id"] for hit in hits["results"]}
    (guide,) = library.guides([target])["guides"]
    assert related in guide["related"]


@pytest.mark.parametrize("template", ["bodice", "dress"])
def test_back_intake_changes_flat_width_without_changing_closed_size(template):
    def widths(intake):
        params = dict(front_dart_intake=0, back_dart_intake=intake)
        return generate(template, parameters=params)["metrics_mm"]

    smaller, larger = widths(8), widths(16)
    assert larger["Back_flat_waist"] - smaller["Back_flat_waist"] == 2 * (16 - 8)
    assert larger["Back_closed_waist"] == smaller["Back_closed_waist"]
    assert larger["finished_waist"] == smaller["finished_waist"]


@pytest.mark.parametrize("overlap", [17, 32])
def test_closure_preview_keeps_both_marks_on_original_centre(library, overlap):
    args = library.techniques["assembly.closure"].next_call()["arguments"]
    params = {**args["parameters"], "overlap": overlap}
    draft = generate(args["template"], parameters=params)
    fronts = {p["ref"]: p for p in draft["patterns"] if p["ref"] in {"JacketR", "JacketL"}}
    assert not any(s["pattern_a"] in fronts and s["pattern_b"] in fronts for s in draft["seams"])

    def heights(role, kind, cut_x):
        panel = fronts[role]
        assert panel["points"][0]["x"] == cut_x
        ox, oy = panel["offset_2d_mm"]
        labels = draft["guide_labels"][role]
        heights = []
        for i in range(params["button_count"]):
            guide = panel["internal_shapes"][labels.index(f"{kind}_{i}")]
            a, b = guide["points"]
            assert (a[0] + b[0]) / 2 == pytest.approx(ox, abs=0.001)
            heights.append((a[1] + b[1]) / 2 - oy)
        return heights

    assert heights("JacketR", "button", -overlap) == pytest.approx(
        heights("JacketL", "buttonhole", overlap), abs=0.001
    )


async def test_restore_an_existing_scale_before_releasing_other_supports(tmp_path, monkeypatch):
    monkeypatch.delenv("MD_MCP_KNOWLEDGE_DIR", raising=False)
    mcp, client = create_server(ServerConfig(state_dir=tmp_path))
    client.call = Mock(side_effect=AssertionError("Unexpected host call"))
    scale = dict(pattern_name="Underlay", axis="height", original_pct=104, temporary_pct=92)
    args = dict(scales=[scale], max_delta_pct=4, release_groups=[["Carrier"]])
    try:
        reply = await mcp.call_tool("md_plan_tension", args)
        assert not reply.is_error, reply.content
        result = reply.structured_content
        assert {"assembly.sequence", "support.release"} <= set(result["knowledge"]["ids"])
        hold, *ramp, release = result["phases"]
        assert hold["updates"] == [dict(pattern_name="Carrier", freeze=True)]
        assert release["updates"] == [dict(pattern_name="Carrier", freeze=False)]
        assert [step["action"] for step in ramp] == ["load"] * 3 + ["relax"] * 3
        assert all(step["simulate_and_inspect"] for step in ramp)
        assert [step["updates"][0]["height_shrinkage_pct"] for step in ramp] == [
            100,
            96,
            92,
            96,
            100,
            104,
        ]
        conflict = {**args, "release_groups": [["Underlay"]]}
        assert (await mcp.call_tool("md_plan_tension", conflict)).is_error
        client.call.assert_not_called()
    finally:
        client.close_all()
