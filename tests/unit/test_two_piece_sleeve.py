"""Independent measurements of the two-piece cap and its mating seams."""

from itertools import pairwise
from unittest.mock import Mock

import pytest

from md_mcp_server.cad import compile_garment_batch
from md_mcp_server.cad.assembly import select_stage
from md_mcp_server.cad.blocks import generate
from md_mcp_server.cad.wardrobe import Layer, measure_edge, plan
from md_mcp_server.config import ServerConfig
from md_mcp_server.server import create_server


def _corners(draft, role, edge):
    piece = next(p for p in draft["patterns"] if p["ref"] == role)
    points = [(v["x"], v["y"]) for v in piece["points"] if v["type"] == 0]
    i = draft["edge_ids"][role][edge]
    return points[i], points[(i + 1) % len(points)]


def _verify_seats(draft, side):
    # Following a cap from the crown must close at the crown. A transition to
    # another piece is only allowed at opposite ends of the same sewn pair.
    path = []
    lengths = []
    for seat in draft["cap_seats"]:
        role, edge = seat["role"], seat["edge"]
        if not role.endswith(side):
            continue
        _, _, actual = measure_edge(draft, role, edge)
        key = seat["seat"]
        ratio = draft["options"][key.split("_")[0] + "_ratio"]
        assert seat["seat_mm"] == draft["dimensions_mm"][key]
        assert seat["cap_mm"] == pytest.approx(actual, abs=0.001)
        assert actual == pytest.approx(seat["seat_mm"] * ratio, abs=0.001)
        lengths.append(actual)
        a, b = _corners(draft, role, edge)
        path.append((role, a, b) if seat["from_start"] else (role, b, a))
    assert sum(lengths) == pytest.approx(draft["metrics_mm"]["sleeve_cap"], abs=0.001)
    assert path[0][1] == path[-1][2] == (0, draft["dimensions_mm"]["sleeve_length"])
    transitions = iter(("side_front", "side_back"))
    for (left, _, end), (right, start, _) in pairwise(path):
        if left == right:
            assert end == start
        else:
            seam = next(transitions)
            i = _corners(draft, left, seam).index(end)
            assert _corners(draft, right, seam)[1 - i] == start
    assert list(transitions) == []


@pytest.mark.parametrize("scale", [0.55, 1, 1.7])
@pytest.mark.parametrize("transfer", [0, 68])
def test_rebalanced_lifted_cap_from_measured_sectors(scale, transfer):
    dims = dict(
        front_seat=190,
        under_front_seat=57,
        under_back_seat=62,
        under_rise_seat=transfer,
        back_seat=156 - transfer,
        rear_lift=76,
        sleeve_length=560,
        arm_ease=54,
        cuff=231,
        elbow_bow=15,
        cuff_shift=11,
    )
    draft = generate(
        "two_piece_sleeve",
        body={"upper_arm": 30 * scale},
        unit="cm",
        parameters=dict(
            {k: v * scale / 10 for k, v in dims.items()},
            front_ratio=0.97,
            back_ratio=1.025,
            under_ratio=1.013,
        ),
    )
    preflight = compile_garment_batch(draft).preflight_report
    assert len(preflight["seams"]) == 4
    for seam in preflight["seams"]:
        assert seam["direction_a"] != seam["direction_b"]
        assert seam["approx_length_a_mm"] == pytest.approx(seam["approx_length_b_mm"], abs=0.001)
    assert len(draft["cap_seats"]) == (10 if transfer else 8)
    assert draft["metrics_mm"]["root_span"] == pytest.approx(354 * scale, abs=0.001)
    for side in ("R", "L"):
        _verify_seats(draft, side)
        wrist = sum(measure_edge(draft, name + side, "cuff")[2] for name in ("Under", "Outer"))
        assert wrist == pytest.approx(dims["cuff"] * scale, abs=0.001)
        front, rear = [_corners(draft, "Outer" + side, "cap_" + s) for s in ("front", "back")]
        i = int(side == "R")
        assert rear[1 - i][1] - front[i][1] == pytest.approx(dims["rear_lift"] * scale, abs=0.001)


def test_notch_transfer_retains_total_and_changes_distribution():
    plain = generate("two_piece_sleeve")
    revised = generate("two_piece_sleeve", parameters=dict(under_rise_seat=58, back_seat=97))
    for key in ("root_span", "sleeve_cap", "armhole", "cuff"):
        assert plain["metrics_mm"][key] == revised["metrics_mm"][key]
    assert plain["metrics_mm"]["under_span"] < revised["metrics_mm"]["under_span"]
    assert "cap_rise" not in plain["edge_ids"]["UnderR"]
    assert "cap_rise" in revised["edge_ids"]["UnderR"]


def test_true_section_and_root_span_distinguish_taper_below_lifted_seam():
    snug = generate("two_piece_sleeve", body={"upper_arm": 350}, parameters={"arm_ease": 0})
    metrics = snug["metrics_mm"]
    assert metrics["underarm_section"] < metrics["root_span"] == 350
    assert metrics["section_ease"] == pytest.approx(metrics["underarm_section"] - 350)
    assert any("smaller than upper_arm" in warning for warning in snug["finishing"])
    level = generate("two_piece_sleeve", parameters={"rear_lift": 0})["metrics_mm"]
    assert level["underarm_section"] == pytest.approx(level["root_span"], abs=0.01)


def test_side_specific_stages_and_independent_support():
    roles = [["OuterR", "UnderR"], ["OuterL", "UnderL"]]
    draft = generate("two_piece_sleeve", parameters={"rear_lift": 0})
    select_stage(draft, roles, 2)
    assert {p["role"] for p in draft["cap_seats"]} == set(roles[1])
    assert len(compile_garment_batch(draft).preflight_report["seams"]) == 2
    result = plan([Layer(component="two_piece_sleeve")], {}, "mm", "Test", False)
    step = result["steps"][0]
    assert step["placement"] == "manual"
    assert step["nominal_length_mm"] == draft["dimensions_mm"]["sleeve_length"]
    assert not step["request"]["auto_arrange"]
    assert any("support" in warning for warning in step["warnings"])


@pytest.mark.parametrize(
    "options",
    [
        {"under_rise_seat": 2},
        {"rear_lift": 123},
        {"back_ratio": 1.7},
        {"sleeve_length": 90},
        {"elbow_bow": 150, "cuff_shift": 300},
        {"cuff": 45},
        {"arm_ease": 420},
        {"front_seat": float("nan")},
    ],
)
def test_impossible_geometry_or_invalid_input_fails_before_emission(options):
    with pytest.raises(ValueError):
        generate("two_piece_sleeve", parameters=options)


async def test_offline_template_and_layer_preview_share_the_same_pending_joins(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("MD_MCP_KNOWLEDGE_DIR", raising=False)
    mcp, client = create_server(ServerConfig(state_dir=tmp_path))
    client.call = Mock(side_effect=AssertionError("Unexpected host call"))
    client.resolve_instance = Mock(side_effect=AssertionError("Unexpected host lookup"))

    async def call(tool, **kwargs):
        result = await mcp.call_tool(tool, kwargs)
        assert not result.is_error, result.content
        return result.structured_content

    try:
        template = "two_piece_sleeve"
        catalog = await call("md_list_pattern_templates", template=template)
        fields = catalog["templates"][template]["fields"]
        assert fields["upper_arm"]["source"] == "body"
        assert fields["under_ratio"]["unit"] == "ratio"
        layer = dict(component=template, parameters=dict(under_rise_seat=48, back_seat=107))
        result = await call(
            "md_plan_layers", layers=[layer], body={"upper_arm": 290}, require_body=True
        )
        (step,) = result["steps"]
        preview = await call(
            "md_build_pattern_template", **step["request"], include_preview_on_dry_run=False
        )
        assert len(step["cap_seats"]) == 10
        assert preview["draft"]["cap_seats"] == step["cap_seats"]
        client.call.assert_not_called()
        client.resolve_instance.assert_not_called()
    finally:
        client.close_all()


def test_segmented_sleeve_knowledge_has_a_matching_preview_and_fit_guide():
    from md_mcp_server.knowledge import Knowledge

    index = Knowledge.load()
    for term in ("小袖上延", "two_piece_sleeve", "two-piece sleeves", "后袖根抬高"):
        first = index.search(term, "", "", 1, 0, "technique")["results"][0]
        assert first["id"] == "assembly.split_sleeve"
    guide = index.guides(["assembly.split_sleeve"])["guides"][0]
    assert guide["example_call"]["arguments"]["template"] == "two_piece_sleeve"
    assert "component.arm" in index.parents[guide["id"]]
    related = index.hints("two_piece_sleeve", draft=True)["knowledge"]["ids"]
    assert {"assembly.split_sleeve", "inspection.underarm"} <= set(related)
    assert "inspection.panel_folds" in guide["related"]
    checks = index.guides(["inspection.panel_folds"])["guides"][0]
    assert {"md_measure_panel_folds", "md_measure_seam_folds"} <= set(checks["tools"])
