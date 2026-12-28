"""Check independent fit controls and supports, including the optional free openings."""

from math import hypot

import pytest

from md_mcp_server.cad import compile_garment_batch
from md_mcp_server.cad.blocks import generate


def draft(**options):
    return generate("relaxed_top", parameters=options)


@pytest.mark.parametrize("ratio", [0.96, 1, 1.03])
def test_reach_and_both_cap_segments_use_the_new_shoulder(ratio):
    pattern = draft(front_back_balance=17, cap_ratio=ratio, shoulder_extension=37)
    m = pattern["metrics_mm"]
    assert hypot(m["shoulder_out"], m["shoulder_down"]) == pytest.approx(37, abs=0.002)
    assert m["front_armhole"] != m["back_armhole"]
    for face in ("front", "back"):
        assert m["cap_" + face] == pytest.approx(m[face + "_armhole"] * ratio, abs=0.002)
    assert m["cap_difference"] == pytest.approx(m["armhole"] * (ratio - 1), abs=0.002)
    assert m["outer_reach"] == pytest.approx(
        m["shoulder_seam"]
        + m["cap_height"]
        + m["underarm_length"]
        + pattern["dimensions_mm"]["cuff_height"]
    )
    seams = compile_garment_batch(pattern).preflight_report["seams"]
    caps = [
        s
        for s in seams
        if s["pattern_b"].endswith(("SleeveR", "SleeveL")) and s["pattern_a"] != s["pattern_b"]
    ]
    assert len(caps) == 4
    assert all(s["allow_gather_pleat"] == (ratio != 1) for s in caps)


def test_straight_band_lengths_and_options_do_not_modify_core_pattern():
    plain = draft(hood_enabled=0, pocket_enabled=0, cuff_height=0, hem_height=0)
    assert set(plain["edge_ids"]) == {"Front", "Back", "SleeveR", "SleeveL"}
    assert "channel_plan" not in plain
    assert len(plain["seams"]) == 10
    wide = draft(cuff_ratio=1, hem_ratio=1, hood_enabled=1, hood_lining=1, pocket_enabled=1)
    assert len(wide["patterns"]) == 13
    assert not any(s["allow_gather_pleat"] for s in wide["seams"])
    for key in ("armhole", "cap_height", "finished_chest", "body_hem"):
        assert wide["metrics_mm"][key] == plain["metrics_mm"][key]
    assert wide["metrics_mm"]["hem_opening"] == wide["metrics_mm"]["body_hem"]
    compile_garment_batch(wide)


def test_pocket_references_four_ordered_paths_leaving_entries_free():
    p = draft(pocket_enabled=1, pocket_clearance=32, pocket_height=182)
    assert p["metrics_mm"]["pocket_center_y"] == 123
    roles = {piece["ref"]: piece for piece in p["patterns"]}
    front, pocket = roles["Front"], roles["Pocket"]
    edges = p["edge_ids"]["Pocket"]
    points = [(pt["x"], pt["y"]) for pt in pocket["points"] if pt["type"] == 0]
    joins = p["channel_plan"]["pending_joins"]
    assert len(joins) == 4
    assert {j["second"]["edge"] for j in joins} == set(edges) - {"entry_r", "entry_l"}
    ox, oy = front["offset_2d_mm"]
    for join in joins:
        s = join["seam_candidate"]
        assert s["pairing"] == "start_to_start"
        guide = front["internal_shapes"][s["internal_a"]]["points"]
        for ix, (x, y, _) in enumerate(guide):
            assert (x - ox, y - oy - 32) == pytest.approx(
                points[(s["edge_b"] + ix) % len(points)], abs=0.001
            )


@pytest.mark.parametrize(
    "options",
    [
        dict(hood_enabled=0, hood_lining=1),
        dict(pocket_enabled=1, pocket_width=890),
        dict(pocket_enabled=1, pocket_height=430),
        dict(cap_ratio=0.7),
        dict(shoulder_extension=320),
        dict(cuff_height=3),
    ],
)
def test_incompatible_proportions_rejected(options):
    with pytest.raises(ValueError):
        draft(**options)
