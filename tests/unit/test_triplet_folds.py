"""Structural checks with synthetic dimensions. No MD host or sample project needed."""

from collections import Counter
from math import dist
from unittest.mock import Mock

import pytest

from md_mcp_server.cad import compile_garment_batch
from md_mcp_server.cad.assembly import assembly_steps
from md_mcp_server.cad.blocks import generate
from md_mcp_server.cad.blocks.pleats import folded_mesh
from md_mcp_server.cad.fold_copy import FoldEdit
from md_mcp_server.cad.wardrobe import Layer, plan
from md_mcp_server.config import ServerConfig
from md_mcp_server.server import create_server


def skirt(**params):
    return generate(
        "pleated_skirt",
        body=dict(waist=805, hip=1060),
        parameters=dict(waist_finish="triplet", waist_ease=35, **params),
        prefix="Trial",
        require_body=True,
    )


@pytest.mark.parametrize("kind", ("knife", "knife_reverse"))
@pytest.mark.parametrize("count", (3, 11, 36))
def test_material_order_and_shared_return_edges(kind, count):
    d = skirt(pleat_type=kind, pleat_count=count, triplet_ease=21)
    packet = compile_garment_batch(d)
    plan = d["pleat_plans"]["Pleats"]
    assert plan["folded_width_mm"] == pytest.approx(861)
    assert plan["flat_width_mm"] == pytest.approx(3 * 861)
    assert d["metrics_mm"]["finished_skirt_waist"] == 840
    assert len(d["guide_labels"]["Pleats"]) == 2 * count
    assert not plan["fold_angles_applied"] and not plan["turned_seams_verified"]
    assert plan["pending_joins"] == []
    band, panel = packet.bridge_payload["patterns"]
    assert len(panel["points"]) == count * 3 + 3
    assert max(p[1] for p in band["points"]) - min(p[1] for p in band["points"]) == pytest.approx(
        2 * d["dimensions_mm"]["band_height"]
    )
    ids = d["edge_ids"]
    aliases = {r: {index: label for label, index in names.items()} for r, names in ids.items()}
    pairs = set()
    for seam in d["seams"]:
        assert seam["pairing"] == "start_to_end"
        if seam["pattern_a"] != "Pleats":
            continue
        first = aliases["Pleats"][seam["edge_a"]]
        second = aliases[seam["pattern_b"]][seam["edge_b"]]
        pairs.add((first, second))
        assert seam["allow_gather_pleat"] == (seam["pattern_b"] == "Band")
    for i in range(count):
        a, b, c = (f"top_{3 * i + j}" for j in (1, 2, 3))
        if kind == "knife_reverse":
            a, c = c, a
        assert {(a, b), (b, c), (a, f"base_{i + 1}")} <= pairs
    mesh = folded_mesh(plan, plan["length_mm"])["vertices_mm"][::2]
    assert all(
        dist(a, b) == pytest.approx(861 / count, abs=0.0001)
        for a, b in zip(mesh, mesh[1:], strict=False)
    )
    assert mesh[-1][0] == pytest.approx(count * plan["reference_pitch_mm"])
    assert mesh[-1][0] > plan["folded_width_mm"]


def segment(pattern, internal, edge):
    if internal is None:
        points = pattern["points"]
        return points[edge][:2], points[(edge + 1) % len(points)][:2]
    points = pattern["internal_shapes"][internal]["points"]
    return points[edge][:2], points[edge + 1][:2]


@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("count", (1, 7))
def test_directional_clusters_and_lock_endpoints(reverse, count):
    pitch, spacing = 26.5, 1.75
    params = dict(
        grid_mode="triplet",
        pleat_type="knife_reverse" if reverse else "knife",
        repeat_count=count,
        pitch=pitch,
        lock_length=45,
        crease_spacing=spacing,
        ridge_lead_angle=205,
        ridge_angle=90,
        ridge_trail_angle=115,
        valley_lead_angle=240,
        valley_angle=300,
        valley_trail_angle=265,
    )
    d = generate("pleat_grid", parameters=params)
    panel = compile_garment_batch(d).bridge_payload["patterns"][0]
    labels = d["guide_labels"]["Panel"]
    edit = FoldEdit.model_validate(d["fold_edit_candidates"][0])
    angles = {labels[line.index]: line.angle for line in edit.lines}
    joins = d["pleat_plans"]["Panel"]["pending_joins"]
    assert len(angles) == count * 6
    assert len(joins) == count
    origin = panel["points"][0][0]
    sign = -1 if reverse else 1
    for i, join in enumerate(joins):
        start = origin + (i + int(reverse)) * pitch * 3
        seam = join["seam_candidate"]
        first, _ = segment(panel, seam["internal_a"], seam["edge_a"])
        second, _ = segment(panel, seam.get("internal_b"), seam["edge_b"])
        assert first[0] == pytest.approx(start + sign * pitch)
        assert second[0] == pytest.approx(start + sign * 3 * pitch)
        if i == (0 if reverse else count - 1):
            assert join["second"]["edge"] == ("left_lock" if reverse else "right_lock")
        else:
            assert join["second"]["guide"] == f"lock_{i + 1}"
        for step, kind, expected in ((1, "ridge", [205, 90, 115]), (2, "valley", [240, 300, 265])):
            centre = start + sign * step * pitch
            keys = [f"{kind}_{i + 1}{suffix}" for suffix in ("_l", "", "_r")]
            positions = [segment(panel, labels.index(key), 0)[0][0] for key in keys]
            assert positions == pytest.approx([centre - spacing, centre, centre + spacing])
            assert [angles[key] for key in keys] == (expected[::-1] if reverse else expected)


def test_flat_and_extreme_angle_options():
    d = generate(
        "pleat_grid", parameters=dict(grid_mode="triplet", ridge_angle=180, valley_angle=180)
    )
    assert d["fold_edit_candidates"] == []
    d = skirt(crease_spacing=2, ridge_angle=0, valley_angle=360)
    plan = d["pleat_plans"]["Pleats"]["suggested_angles_deg"]
    assert (plan["ridge_1"], plan["valley_1"]) == (0, 360)


@pytest.mark.parametrize("reverse", (False, True))
def test_open_and_internal_segment_candidates(reverse):
    count = 13
    d = skirt(
        pleat_count=count,
        pleat_type="knife_reverse" if reverse else "knife",
        lock_length=72,
        crease_spacing=2.5,
        hem_turnback=12,
        trim_count=2,
        trim_width=15,
        trim_gap=14,
    )
    packet = compile_garment_batch(d).bridge_payload
    patterns = {p["name"]: p for p in packet["patterns"]}
    assert set(patterns) == {"Trial_Pleats", "Trial_Band", "Trial_Trim1", "Trial_Trim2"}
    assert len(d["guide_labels"]["Pleats"]) == count * 6 + (count - 1) + 2 + 2 * 2
    edits = [FoldEdit.model_validate(edit) for edit in d["fold_edit_candidates"]]
    assert [len(edit.lines) for edit in edits] == [1, count * 6 + 1]
    for edit in edits:
        assert edit.expected_line_count == len(patterns[edit.pattern_name]["internal_shapes"])
        assert len({line.index for line in edit.lines}) == len(edit.lines)
        assert all(
            line.expected_angle == 180 and line.index < edit.expected_line_count
            for line in edit.lines
        )
    stages = assembly_steps(d)
    assert [s["roles"] for s in stages] == [["Band"], ["Pleats"], ["Trim1", "Trim2"]]
    assert [len(s["connections"]) for s in stages] == [0, count, 4]
    assert Counter(j["kind"] for j in stages[1]["pending_joins"]) == dict(lock=count, hem=1)
    assert Counter(j["kind"] for j in stages[2]["pending_joins"]) == dict(trim=4)
    side_joins = 0
    for join in d["pleat_plans"]["Pleats"]["pending_joins"]:
        seam = join["seam_candidate"]
        a, b = [
            segment(
                patterns[seam["pattern_" + side]],
                seam.get("internal_" + side),
                seam["edge_" + side],
            )
            for side in "ab"
        ]
        if seam["pairing"] == "start_to_end":
            b = b[::-1]
        assert dist(*a) == pytest.approx(dist(*b), abs=0.001)
        if join["kind"] == "lock":
            assert a[0][1] - a[1][1] == pytest.approx(72)
            assert [p[1] for p in a] == pytest.approx([p[1] for p in b])
            assert (
                len(patterns[seam["pattern_a"]]["internal_shapes"][seam["internal_a"]]["points"])
                == 3
            )
            assert seam["edge_a"] == 0
            side_joins += int("internal_b" not in seam)
        else:
            assert a[0][0] < a[1][0] and b[0][0] < b[1][0]
    assert side_joins == 1


def test_triplets_transfer_to_open_panels_and_single_attachment():
    params = dict(grid_mode="triplet", repeat_count=3, pitch=32, length=600, lock_length=45)
    d = generate("pleat_grid", parameters=params)
    panel = d["pleat_plans"]["Panel"]
    assert not panel["waist_partner"] and len(panel["support_edges"]) == 3
    assert len(compile_garment_batch(d).bridge_payload["seams"]) == 6
    link = dict(
        support_index=1,
        support_role="Panel",
        support_edge="bottom_1",
        role="Panel",
        edge="top_1",
        pairing="start_to_end",
    )

    def arranged(**change):
        return plan(
            [
                Layer(component="pleat_grid", parameters=dict(pitch=32)),
                Layer(component="pleat_grid", parameters=params, attachments=[link | change]),
            ],
            {},
            "mm",
            "Trial",
            False,
        )

    assert len(arranged()["steps"][1]["assembly"][0]["external_seams"]) == 1
    with pytest.raises(ValueError, match="already sewn"):
        arranged(edge="top_2")
    with pytest.raises(ValueError, match="reserved for an internal join"):
        arranged(edge="right_lock")


@pytest.mark.parametrize(
    "params",
    [
        dict(pleat_count=1),
        dict(pleat_count=9.5),
        dict(pleats_per_panel=6),
        dict(pleat_depth=12),
        dict(pleat_type="accordion"),
        dict(pleat_count=28, crease_spacing=15),
        dict(crease_spacing=0.01),
        dict(ridge_lead_angle=120),
        dict(valley_angle=True),
        dict(ridge_angle=180.5),
        dict(crease_spacing=2, valley_trail_angle=361),
        dict(lock_length=1),
        dict(lock_length=480),
        dict(lock_length=420, trim_count=3, trim_offset=35),
        dict(hem_turnback=11, trim_count=1, trim_offset=4),
        dict(triplet_ease=300),
        dict(trim_width=8),
        dict(hem_turnback=1),
    ],
)
def test_invalid_fold_and_release_constraints(params):
    with pytest.raises(ValueError):
        skirt(**params)


def test_modes_and_units_in_combined_builds():
    p = {
        "pleated_skirt.waist_finish": "triplet",
        "pleated_skirt.lock_length": 7,
        "pleated_skirt.pleat_count": 15,
        "pleated_skirt.crease_spacing": 0.2,
        "pleated_skirt.ridge_lead_angle": 135,
    }
    d = generate("top+pleated_skirt", parameters=p, unit="cm")
    assert d["options"]["pleated_skirt.pleat_count"] == 15
    assert d["dimensions_mm"]["pleated_skirt.lock_length"] == 70
    assert d["dimensions_mm"]["pleated_skirt.crease_spacing"] == 2
    assert d["pleat_plans"]["Pleats"]["suggested_angles_deg"]["ridge_1_l"] == 135
    assert not compile_garment_batch(d).preflight_report["winding_remaps"]
    with pytest.raises(ValueError, match="triplet"):
        generate("top+pleated_skirt", parameters={"pleated_skirt.lock_length": 40})
    with pytest.raises(ValueError, match="triplet"):
        generate("pleat_grid", parameters={"lock_length": 40})


async def test_mcp_preview_each_stage_exposes_only_current_edit_candidates(tmp_path):
    server, client = create_server(ServerConfig(state_dir=tmp_path))
    client.call = Mock(side_effect=AssertionError("Preview attempted to use a host"))
    try:
        params = dict(
            waist_finish="triplet",
            lock_length=50,
            pleat_count=12,
            trim_count=1,
            crease_spacing=2,
            valley_lead_angle=310,
        )
        result = await server.call_tool(
            "md_plan_layers", dict(layers=[dict(component="pleated_skirt", parameters=params)])
        )
        assert not result.is_error, result.content
        step = result.structured_content["steps"][0]
        assert not step["request"]["auto_arrange"]
        for i in (1, 2, 3):
            result = await server.call_tool(
                "md_build_pattern_template",
                dict(step["request"], piece_stage=i, include_fold_mesh=True, include_dsl=True),
            )
            assert not result.is_error, result.content
            d = result.structured_content["draft"]
            edits = d["fold_edit_candidates"]
            assert [e["pattern_name"] for e in edits] == (
                [step["pattern_names"][i - 1]] if i < 3 else []
            )
            assert len(d.get("pending_joins", [])) == [0, 12, 2][i - 1]
            if i == 2:
                assert d["pleat_plans"]["Pleats"]["pending_joins"] == d["pending_joins"]
                assert sum(line["angle"] == 310 for line in edits[0]["lines"]) == 12
            assert len(d["reference_meshes"]) == int(i == 2)
        client.call.assert_not_called()
    finally:
        client.close_all()
