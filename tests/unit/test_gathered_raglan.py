"""Check physical spans, row direction and return consumption before any live drape."""

from math import dist

import pytest

from md_mcp_server.cad import compile_garment_batch
from md_mcp_server.cad.blocks import generate
from md_mcp_server.cad.wardrobe import measure_edge


@pytest.mark.parametrize("unit,scale", [("mm", 1), ("cm", 0.1), ("in", 1 / 25.4)])
def test_casing_matches_two_actual_unequal_lines(unit, scale):
    body = dict(chest=964, waist=815, armhole_depth=230, bodice_length=450, upper_arm=323)
    d = generate(
        "gathered_raglan",
        unit=unit,
        require_body=True,
        body={k: v * scale for k, v in body.items()},
        parameters=dict(casings=1, channel_width=15 * scale, sleeve_fullness=1.4),
    )
    compile_garment_batch(d)
    assert d["metrics_mm"]["flat_sleeve"] == pytest.approx((323 + 60) * 1.4)
    assert d["metrics_mm"]["opening_upper"] < d["metrics_mm"]["opening_lower"]
    pieces = {p["ref"]: p for p in d["patterns"]}
    rows = d["channel_plan"]["rows"]
    for item in d["channel_plan"]["pending_joins"]:
        a, b = item["first"], item["second"]
        if item["kind"] != "casing":
            continue
        expected = measure_edge(d, b["role"], b["edge"])[2]
        if "guide" in a:
            ids = d["guide_labels"][a["role"]]
            line = pieces[a["role"]]["internal_shapes"][ids.index(a["guide"])]
            start, end = line["points"]
            assert start[0] < end[0]
            assert expected == pytest.approx(dist(start, end), abs=0.001)
        else:
            assert item["shared_support"] and a["edge"] == "waist"
            assert expected == pytest.approx(d["metrics_mm"]["flat_half_waist"], abs=0.001)
        assert (item["pairing"] == "start_to_start") == (b["edge"] == "bottom")
        matches = [
            row for row in rows if row["role"] == a["role"] and row.get("guide") == a.get("guide")
        ]
        assert len(matches) == 1 and matches[0]["cut_length_mm"] == pytest.approx(
            expected, abs=0.001
        )


@pytest.mark.parametrize(
    "opts",
    [
        dict(raglan_inset=270),
        dict(neck_drop=200),
        dict(waist_depth=12),
        dict(waist_depth=204),
        dict(cuff_depth=10),
        dict(cuff_depth=154),
        dict(turn_depth=2),
        dict(body_fullness=1, waist_ease=685),
    ],
)
def test_reject_impossible_openings_or_collapsed_channels(opts):
    with pytest.raises(ValueError):
        generate("gathered_raglan", parameters=opts)


@pytest.mark.parametrize(
    "incompatible",
    [
        dict(spread_deg=40),
        dict(extra_drop=15),
        dict(guide_count=4),
        dict(return_length=100),
        dict(length=20),
    ],
)
def test_turnback_does_not_silently_trim_another_detail(incompatible):
    with pytest.raises(ValueError, match="hem_turn"):
        generate("fullness_panel", parameters={**incompatible, "hem_turn": 16})


def test_net_fall_stays_constant_when_adding_a_cut_return():
    d = generate("fullness_panel", parameters=dict(length=350, hem_turn=11))
    assert d["metrics_mm"]["cut_drop"] == 361
    assert d["metrics_mm"]["left_drop"] == 350
    assert measure_edge(d, "Panel", "left")[2] == pytest.approx(361)
    panel = d["patterns"][0]
    fold, stitch = panel["internal_shapes"]
    bottom = panel["points"][0]["y"] + panel["offset_2d_mm"][1]
    assert fold["points"][0][1] == bottom + 11
    assert stitch["points"][0][1] == bottom + 22
