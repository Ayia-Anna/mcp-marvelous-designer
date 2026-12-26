"""Neck seam geometry, layer direction, support and offline fold plans."""

from math import hypot

import pytest

from md_mcp_server.cad import compile_garment_batch
from md_mcp_server.cad.assembly import select_stage
from md_mcp_server.cad.blocks import generate
from md_mcp_server.cad.geometry_validator import sample_spline, validate_and_normalize_pattern
from md_mcp_server.cad.wardrobe import Layer, measure_edge, plan


def _inside(x, y, outline):
    return (
        sum(
            (u > y) != (v > y) and x < a + (b - a) * (y - u) / (v - u)
            for (a, u), (b, v) in zip(outline, outline[1:], strict=False)
        )
        % 2
    )


@pytest.mark.parametrize("layout", ["split", "continuous"])
@pytest.mark.parametrize(
    "front,back,roll,fall,flare,tip",
    [
        (104, 78, 6, 22, 0, 0),
        (286, 169, 14, 52, 70, 32),
        (440, 196, 24, 96, 285, 75),
        (1650, 1400, 2, 61, 96, 40),
    ],
)
def test_measured_attachment_mirrored_returns_and_roll(layout, front, back, roll, fall, flare, tip):
    draft = generate(
        "turnover_collar",
        parameters=dict(
            front_neck=front,
            back_neck=back,
            collar_layout=layout,
            roll_depth=roll,
            fall_depth=fall,
            point_extension=tip,
            collar_flare=flare,
        ),
    )
    compile_garment_batch(draft)
    assert draft["metrics_mm"]["front_neck"] == pytest.approx(front, abs=0.2)
    assert draft["metrics_mm"]["back_neck"] == pytest.approx(back, abs=0.2)
    if tip:
        assert draft["metrics_mm"]["outer_length"] > front + back + flare
    else:
        assert draft["metrics_mm"]["outer_length"] == pytest.approx(front + back + flare)

    shapes = {}
    for p in draft["patterns"]:
        role = p["ref"]
        segments = validate_and_normalize_pattern(p["points"], normalize_winding=False).segments
        shapes[role] = segments
        outline = [segments[0].start]
        for edge in segments:
            chain = [edge.start, *((x, y) for x, y, _ in edge.control_points), edge.end]
            outline.extend(sample_spline(chain)[1:])
        assert draft["guide_labels"][role] == ["roll"]
        (guide,) = p["internal_shapes"]
        assert not guide["closed"]
        dx, dy = p["offset_2d_mm"]
        pts = [(x - dx, y - dy) for x, y, _ in guide["points"]]
        for (x, y), (a, b) in zip(pts, pts[1:], strict=False):
            for t in (0, 0.5, 1):
                assert _inside(x + t * (a - x), y + t * (b - y), outline)

    assert len(draft["seams"]) == (6 if layout == "split" else 3)
    for seam in draft["seams"]:
        face, reverse = seam["pattern_a"], seam["pattern_b"]
        assert reverse == face + "Facing"
        assert seam["pairing"] == "start_to_end"
        for side in ("a", "b"):
            labels = list(draft["edge_ids"][seam["pattern_" + side]])
            assert not labels[seam["edge_" + side]].startswith("neck_")
        a = shapes[face][seam["edge_a"]]
        b = shapes[reverse][seam["edge_b"]]
        assert a.start == (-b.end[0], b.end[1])
        assert a.end == (-b.start[0], b.start[1])


def test_fold_suggestions_are_complementary_and_staged():
    for index, angle in ((1, 280), (2, 80)):
        draft = generate("turnover_collar", parameters=dict(roll_angle=280))
        select_stage(draft, None, index)
        assert len(draft["patterns"]) == len(draft["fold_edit_candidates"]) == 2
        for candidate in draft["fold_edit_candidates"]:
            assert candidate["pattern_name"].endswith("Facing") == (index == 2)
            assert candidate["lines"] == [dict(index=0, expected_angle=180, angle=angle)]
        assert not draft["seams"]
        assert len(draft["connections"]) == (6 if index == 2 else 0)
        compile_garment_batch(draft)


@pytest.mark.parametrize("layout", ["split", "continuous"])
@pytest.mark.parametrize("base", ["bodice", "dress"])
def test_load_bearing_face_connects_to_partitioned_body_after_shaping(layout, base):
    split = layout == "split"
    params = dict(
        neck_partition="both" if split else "front", front_neck_shape="round" if split else "v"
    )
    if base == "bodice":
        params.update(shaping="princess", dart_intake=12)
    d = generate(base, parameters=params)
    compile_garment_batch(d)
    if not split:
        assert d["metrics_mm"]["front_neck"] == pytest.approx(2 * hypot(80, 95), abs=0.001)
    joins = (
        [
            ("Front", "neck_r", "CollarLeft", "neck_front"),
            ("Back", "neck_l", "CollarLeft", "neck_back"),
            ("Front", "neck_l", "CollarRight", "neck_front"),
            ("Back", "neck_r", "CollarRight", "neck_back"),
        ]
        if split
        else [
            ("Front", "neck_r", "Collar", "neck_front_l"),
            ("Back", "neck", "Collar", "neck_back"),
            ("Front", "neck_l", "Collar", "neck_front_r"),
        ]
    )
    links = [
        dict(
            support_index=1, support_role=a, support_edge=b, role=c, edge=e, pairing="start_to_end"
        )
        for a, b, c, e in joins
    ]
    dims = {k: d["metrics_mm"][k] for k in ("front_neck", "back_neck")}
    body = Layer(component=base, parameters=params)
    collar = Layer(
        component="turnover_collar",
        parameters=dict(collar_layout=layout, **dims),
        attachments=links,
    )
    step = plan([body, collar], {}, "mm", "Layer", False)["steps"][1]
    face, facing = step["assembly"]
    assert len(face["external_seams"]) == len(links)
    assert all(not seam["pattern_b"].endswith("Facing") for seam in face["external_seams"])
    assert "external_seams" not in facing
    assert not step["request"]["auto_arrange"]
    collar.attachments[0].role += "Facing"
    with pytest.raises(ValueError, match="load-bearing"):
        plan([body, collar], {}, "mm", "Layer", False)


def test_deep_v_preserves_the_measured_length_below_the_armhole():
    parameters = dict(neck_partition="front", front_neck_depth=260)
    d = generate("dress", parameters=dict(parameters, front_neck_shape="v"))
    compile_garment_batch(d)
    assert measure_edge(d, "Front", "neck_l")[2] == pytest.approx(hypot(80, 260))
    with pytest.raises(ValueError, match="neck depth"):
        generate("dress", parameters=parameters)
    with pytest.raises(ValueError, match="neck depth"):
        generate("dress", parameters=dict(parameters, front_neck_shape="v", front_neck_depth=420))


@pytest.mark.parametrize("width,depth", [(114, 24), (175, 33), (238, 67)])
def test_back_facing_recovers_neck_curve_and_free_outer_edge(width, depth):
    body = generate("bodice", body={"neck_width": width}, parameters={"back_neck_depth": depth})
    arc = body["metrics_mm"]["back_neck"]
    d = generate(
        "neck_facing",
        unit="cm",
        parameters=dict(
            back_neck=arc / 10, back_neck_depth=depth / 10, facing_width=4.8, shoulder_drop=1.4
        ),
    )
    assert d["metrics_mm"]["neck_width"] == pytest.approx(width, abs=0.002)
    assert measure_edge(d, "BackNeckFacing", "neck")[2] == pytest.approx(arc, abs=0.001)
    for label in ("shoulder_l", "shoulder_r"):
        assert measure_edge(d, "BackNeckFacing", label)[2] == pytest.approx(48)
    assert "outer" in d["edge_ids"]["BackNeckFacing"]
    assert not d["seams"]


@pytest.mark.parametrize(
    "template,params,problem",
    [
        ("turnover_collar", dict(fall_depth=10, roll_depth=3, collar_flare=130), "collar_flare"),
        ("turnover_collar", dict(point_extension=240), "point_extension"),
        ("turnover_collar", dict(roll_angle=242.5), "integer degrees"),
        ("neck_facing", dict(back_neck=100, back_neck_depth=70), "back_neck_depth"),
        ("neck_facing", dict(facing_width=24, shoulder_drop=24), "shoulder_drop"),
        ("bodice", dict(front_neck_shape="v"), "neck_partition"),
    ],
)
def test_neckline_rejects_inconsistent_dimensions(template, params, problem):
    with pytest.raises(ValueError, match=problem):
        generate(template, parameters=params)
