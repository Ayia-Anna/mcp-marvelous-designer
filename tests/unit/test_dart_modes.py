"""Measured dart pivots, trued shoulder sections and net waist joins."""

import math

import pytest

from md_mcp_server.cad import compile_garment_batch
from md_mcp_server.cad.blocks import generate
from md_mcp_server.cad.geometry_validator import sample_spline, validate_and_normalize_pattern
from md_mcp_server.cad.wardrobe import measure_edge


def _edges(draft, role):
    part = next(p for p in draft["patterns"] if p["ref"] == role)
    shape = validate_and_normalize_pattern(part["points"], normalize_winding=False)
    return {k: shape.segments[i] for k, i in draft["edge_ids"][role].items()}


def _check_seams(draft):
    report = compile_garment_batch(draft).preflight_report
    assert not report["winding_remaps"]
    assert all(s["approx_length_ratio"] == 1 for s in report["seams"])
    used = set()
    for s in draft["seams"]:
        assert not s["allow_gather_pleat"]
        assert s["pairing"] == "start_to_end"
        lengths = []
        for side in "ab":
            piece, idx = s["pattern_" + side], s["edge_" + side]
            assert (piece, idx) not in used
            used.add((piece, idx))
            edge = list(draft["edge_ids"][piece])[idx]
            lengths.append(measure_edge(draft, piece, edge)[2])
        assert lengths[0] == pytest.approx(lengths[1], abs=1e-6)


@pytest.mark.parametrize("delta", [18, -16])
@pytest.mark.parametrize("transfer", [False, True])
def test_free_hem_balance_preserves_joins_and_upper_block(delta, transfer):
    params = dict(dart_intake=24, back_shoulder_intake=10, front_back_balance=18, dart_curve=0.03)
    if transfer:
        params.update(shaping="side_bust", transfer_ratio=0.45, apex_above_waist=145)
    base = generate("bodice", parameters=params)
    corrected = generate("bodice", parameters=dict(params, hem_balance=delta))
    _check_seams(corrected)
    before, after = base["metrics_mm"], corrected["metrics_mm"]
    for field in [
        "finished_waist",
        "Front_closed_waist",
        "Back_closed_waist",
        "front_armhole",
        "back_armhole",
        "front_neck",
        "back_neck",
        "closed_shoulder",
    ]:
        assert before[field] == after[field]
    for face, shift in (("Front", delta / 2), ("Back", -delta / 2)):
        orig = _edges(base, face)["waist_center"]
        end = _edges(corrected, face)["waist_center"]
        assert end.end[1] == pytest.approx(orig.end[1] - shift)
        assert after[face.lower() + "_hem_drop"] == shift


@pytest.mark.parametrize(
    "variant",
    [
        dict(back_dart_intake=0),
        dict(front_dart_intake=0),
        dict(shaping="side_bust", apex_above_waist=145),
        dict(shaping="princess"),
    ],
)
def test_free_hem_requires_actual_waist_darts(variant):
    with pytest.raises(ValueError, match="retained waist darts"):
        generate("bodice", parameters=dict(dart_intake=24, hem_balance=12, **variant))


@pytest.mark.parametrize("template", ["bodice", "dress"])
@pytest.mark.parametrize("ratio", [0.2, 0.5, 0.8])
def test_partial_rotation_and_both_tips(template, ratio):
    params = dict(
        front_dart_intake=24,
        back_dart_intake=14,
        transfer_ratio=ratio,
        shaping="side_bust",
        apex_above_waist=150,
        apex_setback=27,
        front_dart_length=98,
        dart_curve=0.07,
        back_shoulder_intake=10,
        neck_partition="front",
        front_neck_shape="v",
        front_neck_depth=232,
    )
    draft = generate(template, parameters=params)
    _check_seams(draft)
    front = _edges(draft, "Front")
    assert front["neck_r"].approx_arc_length_mm == pytest.approx(math.hypot(80, 232), abs=0.001)
    pivot = (90, 150)
    alpha = 2 * math.atan(12 / 150)
    for tag, angle in (("waist_dart_r", alpha * (1 - ratio)), ("dart_r", alpha * ratio)):
        a, b = front[tag + "_a"], front[tag + "_b"]
        assert a.end == b.start
        radius = math.dist(a.start, pivot)
        assert radius == pytest.approx(math.dist(b.end, pivot))
        assert math.dist(a.start, b.end) == pytest.approx(2 * radius * math.sin(angle / 2))
        assert math.dist(a.start, a.end) == pytest.approx(math.dist(b.start, b.end))
        if tag == "dart_r":
            assert math.dist(a.end, pivot) == pytest.approx(27)
        else:
            middle = tuple((i + j) / 2 for i, j in zip(a.start, b.end, strict=True))
            assert math.dist(middle, a.end) == pytest.approx(98)
            assert math.dist(a.end, pivot) > 5
    assert (
        draft["metrics_mm"]["Front_closed_waist"] == draft["metrics_mm"]["Back_closed_waist"] == 410
    )
    assert draft["metrics_mm"]["finished_waist"] == 820


@pytest.mark.parametrize("curve", [-0.2, 0, 0.12, 0.2])
def test_curved_legs_are_clear_equal_and_symmetric_at_the_tip(curve):
    d = generate("bodice", parameters=dict(dart_curve=curve, dart_intake=18))
    _check_seams(d)
    front = _edges(d, "Front")

    def points(edge):
        return sample_spline([edge.start, *((x, y) for x, y, _ in edge.control_points), edge.end])

    a, b = points(front["dart_r_a"]), points(front["dart_r_b"])
    assert a[-1] == pytest.approx(b[0], abs=1e-9)
    for (x, y), (u, v) in zip(a[:-1], b[:0:-1], strict=True):
        assert x < 90 < u
        assert x + u == pytest.approx(180)
        assert y == pytest.approx(v)
    if curve:
        assert a[len(a) // 2][0] == pytest.approx(90 - 18 / 4 + curve * 18)


@pytest.mark.parametrize("width,depth,position", [(5, 50, 0.25), (11, 85, 0.43), (20, 110, 0.7)])
def test_closing_back_shoulder_recovers_a_straight_seam_without_armhole_change(
    width, depth, position
):
    settings = dict(front_dart_intake=12, back_dart_intake=24)
    old = generate("bodice", parameters=settings)
    draft = generate(
        "bodice",
        parameters=dict(
            settings,
            back_shoulder_intake=width,
            back_shoulder_length=depth,
            back_shoulder_position=position,
        ),
    )
    _check_seams(draft)
    back = _edges(draft, "Back")
    assert draft["metrics_mm"]["armhole"] == old["metrics_mm"]["armhole"]
    for side in ("r", "l"):
        assert measure_edge(draft, "Back", "arm_" + side)[2] == pytest.approx(
            measure_edge(old, "Back", "arm_" + side)[2]
        )
    closed = measure_edge(old, "Back", "shoulder_r")[2]
    assert measure_edge(draft, "Back", "shoulder_inner_r")[2] == pytest.approx(closed * position)
    assert measure_edge(draft, "Back", "shoulder_outer_r")[2] == pytest.approx(
        closed * (1 - position)
    )
    far, near = back["shoulder_dart_r_a"].start, back["shoulder_dart_r_b"].end
    tip = back["shoulder_dart_r_a"].end
    assert math.dist(far, near) == pytest.approx(width)
    assert math.dist(far, tip) == pytest.approx(math.hypot(depth, width / 2))
    angle = 2 * math.atan(width / (2 * depth))

    def close(point):
        x, y = point[0] - tip[0], point[1] - tip[1]
        return (
            tip[0] + x * math.cos(angle) - y * math.sin(angle),
            tip[1] + x * math.sin(angle) + y * math.cos(angle),
        )

    assert close(far) == pytest.approx(near)
    assert math.dist(
        close(back["shoulder_outer_r"].start), back["shoulder_inner_r"].end
    ) == pytest.approx(closed)


@pytest.mark.parametrize("mode", ["waist", "side_bust", "princess"])
def test_dress_attachment_excludes_intake_and_walks_the_reverse_waist(mode):
    d = generate(
        "dress",
        parameters=dict(
            shaping=mode, front_dart_intake=20, back_dart_intake=15, apex_above_waist=155
        ),
    )
    _check_seams(d)
    for base in ("Front", "Back"):
        skirt = "Skirt" + base
        joins = [
            s
            for s in d["seams"]
            if s["pattern_b"] == skirt and not s["pattern_a"].startswith("Skirt")
        ]
        assert len(joins) == 3
        edges = [list(d["edge_ids"][skirt])[s["edge_b"]] for s in joins]
        assert edges == ["waist_r", "waist_center", "waist_l"]
        assert sum(measure_edge(d, skirt, edge)[2] for edge in edges) == pytest.approx(410)
        if mode == "princess":
            assert [j["pattern_a"] for j in joins] == [base + "PanelR", base, base + "PanelL"]
        else:
            labels = [list(d["edge_ids"][base])[j["edge_a"]] for j in joins]
            assert all("dart" not in label for label in labels)
            assert labels[0] in ("waist_end", "waist_r")


def test_inheritance_and_explicit_zero_are_distinct_after_scaling_and_composition():
    original = generate("bodice", parameters={"dart_intake": 18})
    inherited = generate(
        "bodice",
        unit="cm",
        parameters={"dart_intake": 1.8, "front_dart_intake": 1.8, "back_dart_intake": 1.8},
    )
    assert inherited["patterns"] == original["patterns"]
    assert inherited["seams"] == original["seams"]
    d = generate(
        "bodice+skirt",
        unit="cm",
        parameters={"bodice.dart_intake": 1.8, "bodice.front_dart_intake": 0},
    )
    assert d["dimensions_mm"]["bodice.back_dart_intake"] == 18
    assert "waist" in d["edge_ids"]["Front"]
    assert "dart_r_a" in d["edge_ids"]["Back"]
    assert "waist" in d["edge_ids"]["SkirtBack"]
    _check_seams(d)


def test_ratio_endpoints_retain_old_waist_and_full_side_modes():
    args = dict(dart_intake=17)
    waist = generate("bodice", parameters=args)
    zero = generate("bodice", parameters=dict(args, shaping="side_bust", transfer_ratio=0))
    assert zero["patterns"] == waist["patterns"]
    full = generate("bodice", parameters=dict(args, shaping="side_bust", apex_above_waist=141))
    assert "waist_dart_l_a" not in full["edge_ids"]["Front"]
    assert full["metrics_mm"]["front_waist_intake"] == 0
    assert full["metrics_mm"]["side_intake"] > 0


@pytest.mark.parametrize(
    "params",
    [
        dict(back_shoulder_intake=1),
        dict(back_shoulder_intake=12, back_shoulder_length=20),
        dict(shaping="princess", dart_intake=16, back_shoulder_intake=12),
        dict(shaping="side_bust", front_dart_intake=0, back_dart_intake=14),
        dict(transfer_ratio=0.4, dart_intake=15),
        dict(
            shaping="side_bust",
            transfer_ratio=0.5,
            apex_above_waist=140,
            front_dart_length=143,
            dart_intake=16,
        ),
        dict(shaping="side_bust", transfer_ratio=0.995, apex_above_waist=140, dart_intake=16),
        dict(dart_curve=0.3),
        dict(front_dart_intake=3),
    ],
)
def test_invalid_darts_rejected_before_compilation(params):
    with pytest.raises(ValueError):
        generate("dress", parameters=params)
