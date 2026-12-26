"""Offline rotation and local sewing invariants for dart redistribution."""

import json
import math

import pytest

from md_mcp_server.cad.dart_spread import DartTarget, plan_spread

PIVOT = (36, -51)


def ray(angle, length=100):
    t = math.radians(angle)
    return [PIVOT[0] + length * math.cos(t), PIVOT[1] + length * math.sin(t)]


@pytest.mark.parametrize("sign", [-1, 1])
def test_closed_plane_order_across_angle_wrap_with_cumulative_rotation(sign):
    source = [ray(170 * sign), ray(-170 * sign)]
    targets = [
        DartTarget(name="far", entry_mm=ray(390 * sign, 220), share=0.25, finish="flare"),
        DartTarget(name="near", entry_mm=ray(201 * sign, 80), share=0.25, setback_mm=11),
        DartTarget(name="middle", entry_mm=ray(250 * sign, 110), share=0.5, finish="panel"),
    ]
    result = plan_spread(PIVOT, source, targets)
    assert result["local_only"]
    assert result["source_angle_deg"] == pytest.approx(20)
    assert result["rotation_direction"] == ("CW" if sign < 0 else "CCW")
    assert result == plan_spread(
        list(PIVOT), source, [t.model_dump(mode="json") for t in targets[::-1]]
    )
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    a, b, c = result["targets"]
    assert [a["name"], b["name"], c["name"]] == ["near", "middle", "far"]
    assert [t["angle_deg"] for t in result["targets"]] == pytest.approx([5, 10, 5])
    assert a["rotation_before_deg"] == 0
    assert a["rotation_after_deg"] == b["rotation_before_deg"]
    assert b["rotation_after_deg"] == c["rotation_before_deg"]
    assert c["rotation_after_deg"] == pytest.approx(sign * 20)
    for item, r, leading, trailing in [(a, 80, 201, 206), (b, 110, 255, 265), (c, 220, 405, 410)]:
        leading_point, trailing_point = item["feet_mm"]
        assert leading_point == pytest.approx(ray(leading * sign, r))
        assert trailing_point == pytest.approx(ray(trailing * sign, r))
        assert item["width_mm"] == pytest.approx(math.dist(leading_point, trailing_point))
    assert c["width_mm"] / a["width_mm"] == pytest.approx(220 / 80)
    assert a["tip_mm"] == pytest.approx(ray(203.5 * sign, 11))
    for foot in a["feet_mm"]:
        assert math.dist(a["tip_mm"], foot) == pytest.approx(a["leg_length_mm"])
    assert a["depth_mm"] == pytest.approx(80 * math.cos(math.radians(2.5)) - 11)
    assert b["leg_length_mm"] is c["leg_length_mm"] is None
    assert b["tip_mm"] is c["tip_mm"] is None


def test_five_finishes_share_angle_and_preserve_only_dart_sewing_lengths():
    finishes = ["dart", "tuck", "gather", "flare", "panel"]
    targets = [
        dict(name=k, finish=k, entry_mm=ray(15 + i * 40), share=0.2) for i, k in enumerate(finishes)
    ]
    result = plan_spread(PIVOT, [ray(0), ray(40)], targets)
    assert sum(t["angle_deg"] for t in result["targets"]) == pytest.approx(40)
    assert sum(t["width_mm"] for t in result["targets"]) > result["source_width_mm"]
    for finish, t in zip(finishes, result["targets"], strict=True):
        assert t["finish"] == finish and t["checks"]
        assert (t["leg_length_mm"] is not None) == (finish == "dart")
    assert result["checks"]


def test_untrued_source_short_legs_and_narrow_sectors_have_review_notes():
    result = plan_spread(
        PIVOT,
        [ray(0), ray(58, 125)],
        [
            dict(name="short", entry_mm=ray(120, 9), share=0.65, setback_mm=5),
            dict(name="close", entry_mm=ray(121), share=0.35, finish="gather"),
        ],
    )
    assert result["source_radius_difference_mm"] == pytest.approx(25)
    assert any("Unequal" in w for w in result["warnings"])
    assert any("Large" in w for w in result["warnings"])
    a, b = result["targets"]
    assert any("Short dart" in w for w in a["warnings"])
    assert any("close" in w for w in b["warnings"])


@pytest.mark.parametrize(
    "feet",
    [
        [ray(0), ray(0, 200)],
        [PIVOT, ray(30)],
        [ray(0), ray(180)],
        [ray(0)],
        [ray(0), [float("nan"), 10]],
        [ray(0), [True, 4]],
    ],
)
def test_reject_degenerate_or_ambiguous_source(feet):
    with pytest.raises(ValueError):
        plan_spread(PIVOT, feet, [dict(name="edge", entry_mm=ray(50), share=1)])


@pytest.mark.parametrize(
    "targets",
    [
        [],
        [dict(name=" ", entry_mm=ray(40), share=1)],
        [dict(name="x", entry_mm=PIVOT, share=1)],
        [dict(name="x", entry_mm=ray(40), share=0.7)],
        [dict(name="x", entry_mm=ray(40), share=True)],
        [dict(name="x", entry_mm=ray(40), share=1, setback_mm=99)],
        [dict(name="x", entry_mm=ray(40), share=1, finish="panel", setback_mm=10)],
        [dict(name="x", entry_mm=ray(40), share=0.5), dict(name="X", entry_mm=ray(80), share=0.5)],
        [
            dict(name="x", entry_mm=ray(40), share=0.5),
            dict(name="y", entry_mm=ray(40, 30), share=0.5),
        ],
    ],
)
def test_reject_invalid_shares_rays_and_setbacks(targets):
    with pytest.raises(ValueError):
        plan_spread(PIVOT, [ray(0), ray(30)], targets)
