"""Contract tests for measured apparel and home textiles, with no MD dependency."""

import math
from itertools import combinations

import pytest

from md_mcp_server.cad import compile_garment_batch
from md_mcp_server.cad.blocks import CATALOG, generate

EXPECTED = {
    "hood_pair": (2, 1),
    "relaxed_top": (8, 18),
    "gathered_raglan": (4, 8),
    "ruched_wrap": (5, 15),
    "pleat_grid": (1, 0),
    "fullness_panel": (1, 0),
    "drape_panel": (1, 0),
    "tapered_band": (1, 0),
    "mounted_drop": (1, 0),
    "suspended_band": (3, 3),
    "sailor_blouse": (9, 19),
    "pleated_skirt": (4, 6),
    "circle_skirt": (4, 6),
    "jacket": (6, 13),
    "bodice": (2, 4),
    "sleeve": (2, 2),
    "two_piece_sleeve": (4, 4),
    "collar": (2, 2),
    "turnover_collar": (4, 6),
    "neck_facing": (1, 0),
    "top": (6, 14),
    "skirt": (2, 2),
    "trousers": (4, 6),
    "dress": (4, 8),
    "sheet": (1, 0),
    "fitted_sheet": (1, 4),
    "duvet_cover": (2, 3),
    "pillowcase": (2, 3),
    "cushion": (6, 12),
    "slipcover": (5, 8),
    "curtain": (4, 2),
}


@pytest.mark.parametrize("template", CATALOG)
def test_blocks_are_deterministic_sewable_and_separated(template):
    draft = generate(template)
    assert draft == generate(template)
    compiled = compile_garment_batch(draft)
    r = compiled.preflight_report
    assert (r["pattern_count"], r["seam_count"]) == EXPECTED[template]
    assert not r["winding_remaps"]
    seen = set()
    shared = set()
    if template == "ruched_wrap":
        shared = {
            (f"{template}_{role}", draft["edge_ids"][role][edge])
            for role, edge in (
                ("BandFront", "bottom"),
                ("SkirtBack", "upper_r"),
                ("SkirtBack", "upper_l"),
            )
        }
    for seam in r["seams"]:
        for letter in "ab":
            key = seam["pattern_" + letter], seam["edge_" + letter]
            if key in seen:
                assert key in shared
                shared.remove(key)
            seen.add(key)
        overlay = seam["pattern_b"].split("_")[-1] in {"SailorBib", "SailorL", "SailorR"} and seam[
            "pattern_a"
        ].split("_")[-1] in {"Front", "Back"}
        assert (seam["direction_a"] == seam["direction_b"]) == overlay
        if seam["pattern_a"].endswith("_WrapFront"):
            assert seam["allow_gather_pleat"] == (
                seam["edge_a"] != draft["edge_ids"]["WrapFront"]["waist"]
            )
        elif (
            template == "relaxed_top"
            and seam["pattern_b"].split("_")[-1] in {"CuffL", "CuffR", "HemFront", "HemBack"}
            and seam["edge_b"] == draft["edge_ids"][seam["pattern_b"].split("_")[-1]]["mount"]
        ):
            band = "cuff" if "_Cuff" in seam["pattern_b"] else "hem"
            assert seam["allow_gather_pleat"]
            assert seam["approx_length_ratio"] == pytest.approx(
                1 / draft["options"][band + "_ratio"], abs=0.0001
            )
        elif template != "curtain" and not seam["pattern_a"].split("_")[-1].startswith("Pleats"):
            assert not seam["allow_gather_pleat"]
            assert seam["approx_length_ratio"] == pytest.approx(1, abs=0.021)
    assert not shared
    boxes = []
    for pattern in compiled.blueprint_patterns:
        xs, ys = zip(*pattern.outline, strict=True)
        boxes.append((min(xs), max(xs), min(ys), max(ys)))
    for a, b in combinations(boxes, 2):
        assert a[1] < b[0] or b[1] < a[0] or a[3] < b[2] or b[3] < a[2]


@pytest.mark.parametrize(
    "chest,waist,shoulder,depth,arm",
    [(820, 700, 350, 200, 240), (1020, 1050, 440, 265, 345), (1300, 1130, 510, 320, 460)],
)
def test_body_profile_seam_fit(chest, waist, shoulder, depth, arm):
    body = dict(
        chest=chest,
        waist=waist,
        shoulder_span=shoulder,
        armhole_depth=depth,
        upper_arm=arm,
        neck_width=160,
        bodice_length=depth + 240,
        hip=waist + 145,
        hip_depth=180,
        rise=285,
    )
    top = generate("top", body=body, require_body=True, parameters={"collar_flare": 35})
    pants = generate("trousers", body=body, require_body=True)
    assert not top["defaulted_body"]
    assert set(top["unused_body"]) == {"hip", "hip_depth", "rise"}
    m = top["metrics_mm"]
    assert m["finished_waist"] == pants["metrics_mm"]["finished_waist"] == waist + 60
    assert m["finished_chest"] == chest + 100
    assert m["sleeve_cap"] == pytest.approx(m["armhole"], abs=0.01)
    assert m["front_neck_band"] == pytest.approx(m["front_neck"], abs=0.5)
    compile_garment_batch(top)
    compile_garment_batch(pants)


def test_units_and_profile_defaults_are_explicit():
    metric = generate("bodice", unit="cm", body={"chest": 101.6})
    inch = generate("bodice", unit="in", body={"chest": 40})
    assert metric == inch
    assert "waist" in metric["defaulted_body"]
    assert metric["dimensions_mm"]["waist"] == 760
    assert metric["dimensions_mm"]["chest"] == 1016


@pytest.mark.parametrize(
    "template,kwargs",
    [
        ("bodice", {"body": {"chest": 92}}),
        ("bodice", {"body": {"chset": 920}}),
        ("top", {"parameters": {"chest": 950}}),
        ("top", {"parameters": {"front_neck_depth": 360}}),
        ("bodice", {"require_body": True}),
        ("skirt", {"parameters": {"skirt_length": 150}}),
        ("sleeve", {"body": {"upper_arm": 800}}),
        ("trousers", {"body": {"rise": 160}}),
        ("skirt", {"parameters": {"hem_flare": math.nan}}),
        ("curtain", {"parameters": {"panels": 1.5}}),
        ("curtain", {"parameters": {"panels": True}}),
        ("curtain", {"parameters": {"fullness": 4}}),
        ("cushion", {"parameters": {"width": math.inf}}),
        ("cushion", {"body": {"hip": 990}}),
        ("collar", {"parameters": {"collar_flare": 270}}),
        ("sheet", {"unit": "m"}),
        ("unknown", {}),
        ("top", {"prefix": " "}),
    ],
)
def test_reject_conflicting_and_invalid_inputs(template, kwargs):
    with pytest.raises(ValueError):
        generate(template, **kwargs)


def test_curtain_counts_are_dimensionless_and_gather_is_explicit():
    result = generate(
        "curtain",
        unit="cm",
        parameters=dict(track_width=360, panels=3, fullness=2.5, drop_length=220),
    )
    assert result["metrics_mm"]["flat_panel_width"] == 3000
    seams = compile_garment_batch(result).preflight_report["seams"]
    assert len(seams) == 3 and all(s["approx_length_ratio"] == 2.5 for s in seams)
    assert not generate("curtain", parameters={"header_height": 0})["seams"]


def test_fitted_sheet_notch_area():
    draft = generate(
        "fitted_sheet", unit="cm", parameters=dict(width=180, length=200, depth=25, tuck=10)
    )
    assert draft["metrics_mm"]["corner_notch"] == 350
    r = compile_garment_batch(draft).preflight_report
    assert r["patterns"][0]["area_mm2"] == 2500 * 2700 - 4 * 350**2


@pytest.mark.parametrize(
    "template,params",
    [
        ("skirt", {"skirt_length": 2300}),
        ("trousers", {"leg_length": 1700}),
        ("trousers", {"leg_length": 1000}),
    ],
)
def test_long_side_spline_never_turns_back_at_hip(template, params):
    compiled = compile_garment_batch(generate(template, parameters=params))
    side = compiled.blueprint_patterns[0].edges[1]
    ys = [p[1] for p in [side.start, *side.midpoints, side.end]]
    assert all(a < b for a, b in zip(ys, ys[1:], strict=False))


@pytest.mark.parametrize("name", ["bodice", "collar", "trousers", "sheet"])
def test_preview_parameters_roundtrip(name):
    import json

    request = dict(template=name, prefix="Unit", unit="cm")
    compiled = compile_garment_batch(generate(**json.loads(json.dumps(request))))
    assert compiled.preflight_report["pattern_count"] == EXPECTED[name][0]


@pytest.mark.parametrize(
    "template", ["sailor_blouse+pleated_skirt", "jacket+trousers", "circle_skirt"]
)
def test_component_guides_follow_the_packed_piece(template):
    draft = generate(template)
    patterns = compile_garment_batch(draft).blueprint_patterns
    for p in patterns:
        xs, ys = zip(*p.outline, strict=True)
        for line in p.guides:
            assert all(min(xs) < x < max(xs) and min(ys) < y < max(ys) for x, y in line)
    assert (
        sum(len(p.guides) for p in patterns)
        == {"sailor_blouse+pleated_skirt": 33, "jacket+trousers": 4, "circle_skirt": 0}[template]
    )


def test_custom_pleats_separate_underfold_from_pitch():
    d = generate(
        "pleated_skirt",
        body={"waist": 83, "hip": 107},
        parameters={"pleat_depth": 3, "pleats_per_panel": 7},
        unit="cm",
        require_body=True,
    )
    assert d["metrics_mm"]["flat_panel_width"] == 445 + 2 * 30 * 7
    assert len(d["guide_labels"]["PleatsFront"]) == 14
    assert sum(s["allow_gather_pleat"] for s in d["seams"]) == 2
    with pytest.raises(ValueError, match="pleat_depth"):
        generate("pleated_skirt", parameters={"pleats_per_panel": 20, "pleat_depth": 80})


@pytest.mark.parametrize("sweep", [0.5, 0.75, 1])
def test_sector_waist_matches_bodice(sweep):
    d = generate("circle_skirt", parameters={"sweep": sweep})
    assert 2 * math.pi * sweep * d["metrics_mm"]["waist_radius"] == pytest.approx(820, abs=0.01)
    assert d["metrics_mm"]["finished_hem"] == pytest.approx(
        820 + 2 * math.pi * sweep * 490, abs=0.01
    )


def test_custom_placement_names_are_input_not_a_machine_specific_mapping():
    source = {"Front": "my front", "Back": "torso posterior"}
    x = generate("bodice", prefix="Client", arrangement_points=source)
    assert x["measurement_source"] == "example"
    assert x["unassigned_roles"] == []
    compiled = compile_garment_batch(x)
    assert [
        p["arrangement"]["arrangement_name"] for p in compiled.bridge_payload["patterns"]
    ] == list(source.values())
    assert generate("top", body={"chest": 980})["measurement_source"] == "partial"
    with pytest.raises(ValueError, match="roles"):
        generate("bodice", arrangement_points={"Client_Front": "a"})
    with pytest.raises(ValueError, match="Missing"):
        generate("bodice", arrangement_points={"Back": "  "})


@pytest.mark.parametrize(
    "template", ["sailor_blouse+pleated_skirt", "sailor_blouse+trousers", "sailor_blouse"]
)
def test_sailor_collar_follows_same_neck_direction_only(template):
    seams = generate(template)["seams"]
    assert {
        (s["pattern_a"], s["pattern_b"]) for s in seams if s["pairing"] == "start_to_start"
    } == {("Front", "SailorR"), ("Front", "SailorL"), ("Back", "SailorBib")}


def test_one_piece_hem_removes_only_the_trim():
    d = generate("circle_skirt", parameters={"hem_band": 0, "sweep": 0.5})
    assert len(d["patterns"]) == 2 and len(d["seams"]) == 2
    assert not any(p["ref"].startswith("Trim") for p in d["patterns"])
    assert d["metrics_mm"]["finished_hem"] == pytest.approx(820 + math.pi * 490, abs=0.01)
    compile_garment_batch(d)


@pytest.mark.parametrize("params", [{"lapel_width": 25}, {"break_depth": 550}, {"overlap": 90}])
def test_invalid_jacket_dimensions_fail_early(params):
    with pytest.raises(ValueError, match="lapel"):
        generate("jacket", parameters=params)


@pytest.mark.parametrize("count,pitch", [(1, 6), (6, 30), (12, 22.25), (40, 7)])
def test_pleat_grid_endpoints_and_edge_groups(count, pitch):
    d = generate("pleat_grid", parameters=dict(repeat_count=count, pitch=pitch, length=272.25))
    packet = compile_garment_batch(d).bridge_payload
    panel = packet["patterns"][0]
    assert len(panel["points"]) == 6 * count + 2
    assert len(panel["internal_shapes"]) == 3 * count - 1
    assert not packet["seams"] and not d["pleat_plans"]
    assert d["metrics_mm"]["flat_panel_width"] == 3 * count * pitch
    assert d["metrics_mm"]["nominal_support_length"] == count * pitch
    assert all(not line["closed"] for line in panel["internal_shapes"])
    points = {tuple(p) for p in panel["points"]}
    for line in panel["internal_shapes"]:
        assert all(tuple(p) in points for p in line["points"])


def test_pleat_grid_rejects_excessive_width():
    with pytest.raises(ValueError, match="shorter groups"):
        generate("pleat_grid", parameters=dict(repeat_count=40, pitch=500))


@pytest.mark.parametrize("dart", [0, 18])
def test_wrap_separate_hem_and_stages(dart):
    from md_mcp_server.cad.assembly import assembly_steps

    draft = generate(
        "ruched_wrap",
        body={"waist": 700, "hip": 960, "hip_depth": 205},
        parameters={
            "back_dart_extra": dart,
            "skirt_length": 460,
            "lift_ratio": 0.45,
            "side_fullness": 1.8,
            "long_fullness": 1.16,
        },
    )
    m = draft["metrics_mm"]
    assert m["raised_drop"] == 253
    assert m["short_side_take_up"] > m["long_side_take_up"] > 0
    assert m["finished_waist"] == 708
    assert m["finished_hip"] == 982
    stages = assembly_steps(draft)
    assert len(stages) == 2 and stages[1]["roles"] == ["WrapFront"]
    assert len(stages[1]["connections"]) == 4
    for seam in draft["seams"]:
        for side in "ab":
            role = seam["pattern_" + side]
            assert seam["edge_" + side] != draft["edge_ids"][role].get("hem")
    compile_garment_batch(draft)
    compile_garment_batch(
        generate("top+ruched_wrap", parameters={"ruched_wrap.back_dart_extra": dart})
    )


def test_wrap_lift_respects_hip_and_unit_conversion():
    with pytest.raises(ValueError, match="lift_ratio"):
        generate(
            "ruched_wrap",
            body={"hip_depth": 245},
            parameters={"skirt_length": 420, "lift_ratio": 0.55},
        )
    assert generate(
        "ruched_wrap", unit="cm", parameters={"skirt_length": 48, "side_fullness": 1.8}
    ) == generate("ruched_wrap", parameters={"skirt_length": 480, "side_fullness": 1.8})


def test_wrap_taper_and_shared_edge_limits():
    from md_mcp_server.cad.blocks.draft import Draft
    from md_mcp_server.cad.blocks.home import rectangle

    with pytest.raises(ValueError, match="hem_taper"):
        generate("ruched_wrap", parameters={"lift_ratio": 0.2, "hem_taper": 300})
    d = Draft()
    d.add(*(rectangle(name, 100, 50) for name in ("Band", "Inner", "Outer", "Third")))
    for name in ("Inner", "Outer"):
        d.sew("Band", "bottom", name, "top")
    with pytest.raises(ValueError, match="Repeated join"):
        d.lower("Test")
    d.shared_supports.add(("Band", "bottom"))
    assert len(d.lower("Test")["seams"]) == 2
    d.sew("Band", "bottom", "Third", "top")
    with pytest.raises(ValueError, match="Repeated join"):
        d.lower("Test")
