"""Synthetic torso sections isolate shape signals from mesh sampling and pose."""

import json
from math import cos, pi, sin, tau

import pytest

from md_mcp_server.vision.crossings import crossings
from md_mcp_server.vision.dart_review import ZONE_NAMES, review_darts


def _shell(gap, *, n=180, yaw=0, omit=None):
    # Deliberately shifted from world origin with a displaced upper torso.
    def vertex(i, y):
        a = tau * i / n
        r = 110 + gap(a, y)
        return (34 + y / 20 + r * sin(a + yaw), y, -80 + r * cos(a + yaw))

    rows = [0, 60, 70, 80, 100, 120, 130, 140, 200]
    triangles = []
    for i in range(n):
        if omit and omit(tau * (i + 0.5) / n):
            continue
        for h in range(len(rows) - 1):
            ids = [
                row * n + col % n for col, row in ((i, h), (i + 1, h), (i + 1, h + 1), (i, h + 1))
            ]
            for a, b, c in ((0, 1, 2), (0, 2, 3)):
                tri = tuple(ids[j] for j in (a, b, c))
                points = tuple(vertex(v % n, rows[v // n]) for v in tri)
                axes = tuple(zip(*points, strict=True))
                triangles.append((tri, points, tuple(map(min, axes)) + tuple(map(max, axes))))
    return triangles


def _analysis(yaw):
    return dict(
        frame=dict(front_xz=[sin(yaw), cos(yaw)], waist_center_mm=[34, 0, -80]),
        sections=dict(chest=dict(center_mm=[44, 200, -80])),
        confidence="medium",
        status="needs_review",
    )


def _review(garment, *, yaw=0, **kwargs):
    opts = dict(
        analysis=_analysis(yaw),
        parameters=dict(dart_intake=18),
        settled=True,
        single_layer=True,
        crossings={"avatar": 0, "self": 0},
    )
    return review_darts(_shell(lambda *_: 0, yaw=yaw), garment, **(opts | kwargs))


def _folds(a, y):
    return 12 + 4 * cos(18 * a) if 70 <= y <= 130 and cos(a) > 0 else 6


def test_smoothed_fit_has_no_action_and_compares_with_wrinkled_shell():
    controls = _review(_shell(lambda *_: 6))
    assert set(controls["zones"]) == set(ZONE_NAMES)
    assert controls["metrics"]["coverage"] == 1
    assert controls["metrics"]["fit_error_mm"] == 0
    assert not controls["findings"]
    assert not controls["can_adjust"]
    assert not controls["suggested_parameters"]
    for yaw in (0, pi / 3):
        fitted = _review(_shell(_folds, yaw=yaw), yaw=yaw)
        assert fitted["confidence"] == "medium"
        assert fitted["can_adjust"] and not fitted["blockers"]
        assert fitted["suggested_parameters"] == {"front_dart_intake": 16.2}
        assert fitted["metrics"]["fit_error_mm"] > controls["metrics"]["fit_error_mm"]
        for side in ("left", "right"):
            z = fitted["zones"][f"front_{side}_mid"]
            assert z["issue"] == "possible_slack_folds"
            assert z["ripple_mm"] > 1 and z["arc_surplus_fraction"] > 0
            assert fitted["zones"][f"back_{side}_mid"]["issue"] == "within_tolerance"
        json.dumps(fitted, allow_nan=False)


def test_back_only_step_uses_explicit_width_and_does_not_mutate_parameters():
    params = {"dart_intake": 10, "back_dart_intake": 24}
    report = _review(_shell(lambda a, y: _folds(a + pi, y)), parameters=params, template="dress")
    assert report["suggested_parameters"] == {"back_dart_intake": 22}
    assert params == {"dart_intake": 10, "back_dart_intake": 24}


@pytest.mark.parametrize(
    "options, reason",
    [
        ({"settled": False}, "settle_unconfirmed"),
        ({"single_layer": False}, "single_layer_unconfirmed"),
        ({"crossings": None}, "avatar_crossings_unknown"),
        ({"crossings": {"avatar": 0, "self": 2}}, "self_crossings"),
        ({"crossings": {"avatar": 1, "self": 0}}, "avatar_crossings"),
        ({"analysis": _analysis(0) | {"confidence": "low"}}, "uncertain_frame"),
        ({"excluded_zones": ["front_left_mid"]}, "excluded"),
        ({"parameters": {"dart_intake": 20, "front_dart_intake": 0}}, "no_adjustable_waist_dart"),
        ({"parameters": {"shaping": "side_bust", "dart_intake": 20}}, "unsupported_shaping"),
        ({"parameters": {"dart_curve": 0.15, "dart_intake": 20}}, "curved_dart"),
        ({"template": "skirt"}, "unsupported_shaping"),
    ],
)
def test_no_automatic_adjustment_when_context_is_uncertain(options, reason):
    report = _review(_shell(_folds), **options)
    assert reason in report["blockers"]
    assert not report["can_adjust"]
    assert report["suggested_parameters"] == {}


def test_ridge_is_not_a_cluster_and_unilateral_fullness_does_not_change_both_sides():
    seam = _review(_shell(lambda a, y: 17 if 70 <= y <= 130 and abs(a - pi / 4) < 0.05 else 6))
    assert seam["zones"]["front_left_mid"]["issue"] == "check_fold_or_seam"
    one_side = _review(_shell(lambda a, y: _folds(a, y) if sin(a) > 0 else 6))
    assert "asymmetric_sections" in one_side["blockers"]
    assert not one_side["can_adjust"] and not seam["can_adjust"]


def test_partial_coverage_and_overlapping_layers_are_not_inferred_as_slack():
    partial = _review(_shell(_folds, omit=lambda a: 0 < a < pi / 2))
    assert partial["zones"]["front_left_waist"]["median_gap_mm"] is None
    assert partial["confidence"] == "low"
    assert "incomplete_section" in partial["blockers"]
    layered = _review(_shell(_folds) + _shell(lambda *_: 22))
    assert layered["metrics"]["ambiguous_fraction"] == 1
    assert layered["metrics"]["fit_error_mm"] is None
    assert "multiple_surfaces" in layered["blockers"]
    for result in (partial, layered):
        assert not result["can_adjust"]
        json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "gap, issue", [(-2, "inside_avatar"), (1, "possible_tension"), (21, "smooth_clearance")]
)
def test_gap_alone_does_not_determine_dart_change(gap, issue):
    report = _review(_shell(lambda *_: gap, n=90))
    assert report["zones"]["back_right_mid"]["issue"] == issue
    assert report["metrics"]["median_gap_mm"] == pytest.approx(gap, abs=0.1)
    assert not report["can_adjust"]


@pytest.mark.parametrize(
    "opts",
    [
        {"analysis": dict(status="insufficient")},
        {"analysis": {}},
        {"target_gap_mm": float("nan")},
        {"excluded_zones": ["unknown"]},
    ],
)
def test_bad_frame_target_and_masks_fail_closed(opts):
    with pytest.raises(ValueError):
        _review([], **opts)


def _with_landmarks():
    def pair(depth, y):
        return [(44 + sign * 55, y, -80 + depth * 95) for sign in (-1, 1)]

    return _analysis(0) | {
        "landmarks": {"bust": {"points_mm": pair(1, 200)}, "scapula": {"points_mm": pair(-1, 100)}}
    }


def _bump(a, y, face):
    d = abs((a + pi) % tau - pi)
    return 11 if abs(d - face) < 0.08 and y == 100 else 6


@pytest.mark.parametrize(
    "angle,field,key",
    [
        (pi / 6, "front_dart_length", "front_tip"),
        (5 * pi / 6, "back_dart_length", "back_tip"),
        (5 * pi / 6, "back_shoulder_length", "scapula"),
    ],
)
def test_peak_manual_comparison_targets_one_existing_tip(angle, field, key):
    params = {"dart_intake": 20, field: 100}
    if field == "back_shoulder_length":
        params["back_shoulder_intake"] = 10
    garment = _shell(lambda a, y: _bump(a, y, angle))
    analysis = _with_landmarks()
    if key == "back_tip":
        for i, (x, _, z) in enumerate(analysis["landmarks"]["scapula"]["points_mm"]):
            analysis["landmarks"]["scapula"]["points_mm"][i] = (x, 170, z)
    report = _review(garment, analysis=analysis, parameters=params)
    assert report["local_checks"][key]["paired_peak"]
    assert not report["can_adjust"] and not report["suggested_parameters"]
    assert not report["hard_blockers"]
    assert "confirm_local_peak" in report["review_reasons"]
    (trial,) = report["manual_trials"]
    assert list(trial["parameters"]) == [field]
    assert abs(trial["parameters"][field] - 100) == 3
    assert trial["verify"] and trial["recheck"]
    assert not _review(garment, parameters=params)["manual_trials"]


def test_partial_pivot_and_curved_legs_remain_isolated_manual_comparisons():
    params = dict(shaping="side_bust", transfer_ratio=0.46, dart_intake=20)
    garment = _shell(_folds)
    partial = _review(garment, parameters=params)
    unturned = _review(garment, parameters=params | {"transfer_ratio": 0})
    assert unturned["suggested_parameters"] == {"front_dart_intake": 18}
    (trial,) = partial["manual_trials"]
    assert trial["parameters"] == {"transfer_ratio": 0.5}
    assert not partial["can_adjust"] and "confirm_transfer" in partial["review_reasons"]
    curved = _review(garment, parameters=params | {"dart_curve": -0.1})
    (trial,) = curved["manual_trials"]
    assert trial["parameters"] == {"dart_curve": -0.085}
    assert "curved_dart" in curved["review_reasons"] and not curved["suggested_parameters"]
    for opts in (
        dict(crossings={"avatar": 0, "self": 1}),
        dict(single_layer=False),
        dict(excluded_zones=["front_left_mid"]),
        dict(settled=False),
    ):
        blocked = _review(garment, parameters=params, **opts)
        assert blocked["hard_blockers"] and not blocked["manual_trials"]


def test_smooth_excess_at_the_waist_only_compares_ease():
    garment = _shell(lambda a, y: 11 if y <= 60 else 6)
    report = _review(garment, parameters={"dart_intake": 18, "waist_ease": 54})
    assert not report["suggested_parameters"]
    (trial,) = report["manual_trials"]
    assert trial["parameters"] == {"waist_ease": 50}
    assert not _review(garment)["manual_trials"]
    assert not _review(_shell(lambda *_: 11), parameters={"waist_ease": 54})["manual_trials"]


def _waist_data():
    analysis = _analysis(0)
    analysis["sections"]["waist"] = {"width_mm": 220, "depth_mm": 220}
    analysis["body"] = {"bodice_length": 360}
    return analysis


def test_high_hem_balance_is_independent_and_leaves_dart_checks_blocked():
    cropped = [t for t in _shell(lambda *_: 6) if t[2][1] >= 60]
    data = _waist_data()
    review = _review(cropped, analysis=data, hem_at_waist=True)
    assert not review["can_adjust"] and not review["manual_trials"]
    assert "incomplete_section" in review["hard_blockers"]
    balance = review["balance"]
    for v in balance["quadrants"].values():
        assert v == {"coverage": 1, "offset_mm": 60.0}
    assert balance["front_minus_back_mm"] == 0
    assert balance["body_patch"] == {"bodice_length": 368}
    assert "balance" not in _review(cropped, analysis=data)
    assumed = data | {"body_sources": {"bodice_length": "surface_estimate"}}
    report = _review(cropped, analysis=assumed, hem_at_waist=True)
    assert "confirm_current_bodice_length" in report["balance"]["blockers"]
    assert not report["balance"]["body_patch"]
    for opts in (
        dict(settled=False),
        dict(single_layer=False),
        dict(crossings={"avatar": 1, "self": 0}),
        dict(template="dress"),
        dict(analysis=_analysis(0)),
    ):
        report = _review(cropped, **({"analysis": data, "hem_at_waist": True} | opts))
        assert not report["balance"]["body_patch"] and report["balance"]["blockers"]


@pytest.mark.parametrize(
    "gap, reason", [(-2, "inside_avatar"), (1, "possible_tension"), (6, "incomplete_section")]
)
def test_missing_torso_rays_cannot_be_excused_by_a_high_hem(gap, reason):
    # Small symmetric gaps in the body leave over 90% chest coverage. The
    # missing lower rows are explained by the hem, the upper ones are not.
    avatar = _shell(lambda *_: 0, omit=lambda a: round(a * 180 / tau) % 90 in (6, 7, 83, 84))
    cloth = [t for t in _shell(lambda *_: gap) if t[2][1] >= 60]
    assert crossings(cloth, avatar)["triangle_pairs"] == 0
    report = review_darts(
        avatar,
        cloth,
        analysis=_waist_data(),
        settled=True,
        single_layer=True,
        crossings={"avatar": 0, "self": 0},
        hem_at_waist=True,
    )
    chest = report["zones"]["front_left_chest"]
    assert 0.9 < chest["coverage"] < 0.98 and chest["issue"] == reason
    assert report["confidence"] == "low" and reason in report["hard_blockers"]
    assert reason in report["balance"]["blockers"]
    assert not report["balance"]["body_patch"] and not report["balance"]["parameter_patch"]
    assert not report["can_adjust"] and not report["manual_trials"]


def test_high_hem_cannot_override_asymmetric_upper_sections():
    cloth = [t for t in _shell(lambda a, _: 12 if sin(a) > 0 else 6) if t[2][1] >= 60]
    report = _review(cloth, analysis=_waist_data(), hem_at_waist=True)
    assert "asymmetric_sections" in report["balance"]["blockers"]
    assert not report["balance"]["body_patch"]


def test_asymmetric_ripples_at_equal_clearance_allow_only_independent_length_check():
    shell = _shell(lambda a, y: 12 + 4 * cos(18 * a) if sin(a) > 0 and 70 <= y <= 130 else 12)
    cropped = [t for t in shell if t[2][1] >= 60]
    report = _review(cropped, analysis=_waist_data(), hem_at_waist=True)
    assert "unequal_ripples" in report["hard_blockers"]
    assert not report["can_adjust"]
    assert report["balance"]["body_patch"] == {"bodice_length": 368}


def test_opposing_free_hem_offsets_only_trial_with_retained_darts():
    mesh = []
    for ids, pts, _ in _shell(lambda *_: 6):
        pts = tuple((x, y if y else (10 if z > -80 else -10), z) for x, y, z in pts)
        axes = tuple(zip(*pts, strict=True))
        mesh.append((ids, pts, tuple(map(min, axes)) + tuple(map(max, axes))))

    def trial(**options):
        return _review(mesh, analysis=_waist_data(), hem_at_waist=True, **options)["balance"]

    balance = trial()
    assert balance["front_minus_back_mm"] == 20
    assert balance["parameter_patch"] == {"hem_balance": 14}
    assert not balance["body_patch"]
    for ratio in (0, 0.5):
        params = dict(dart_intake=18, shaping="side_bust", transfer_ratio=ratio)
        assert trial(parameters=params)["parameter_patch"] == {"hem_balance": 14}
    for opts in (
        dict(settled=False),
        dict(single_layer=False),
        dict(crossings={"avatar": 0, "self": 1}),
        dict(parameters=dict(dart_intake=18, shaping="side_bust")),
        dict(parameters=dict(dart_intake=18, hem_balance=37)),
        dict(parameters=dict(dart_intake=18, hem_balance=-45)),
        dict(parameters=dict(dart_intake=18, front_dart_intake=-1)),
        dict(parameters=dict(dart_intake=18, back_dart_intake=0)),
    ):
        blocked = trial(**opts)
        assert not blocked["parameter_patch"] and blocked["blockers"]


def test_low_back_hem_or_missing_boundary_does_not_lengthen_the_whole_block():
    shell = _shell(lambda *_: 6)
    high_front = [t for t in shell if t[2][1] >= 60 or t[2][5] <= -80]
    report = _review(high_front, analysis=_waist_data(), hem_at_waist=True)
    assert report["balance"]["front_minus_back_mm"] == 60
    assert "front rises more" in report["balance"]["panel_review"]
    assert not report["balance"]["body_patch"]
    half = _shell(lambda *_: 6, omit=lambda a: sin(a) > 0)
    report = _review(half, analysis=_waist_data(), hem_at_waist=True)
    assert "insufficient_hem_or_chest_coverage" in report["balance"]["blockers"]
    assert not report["balance"]["body_patch"]
    assert "verify_hem_first" in report["hard_blockers"]


def test_an_arm_beyond_the_sampling_window_does_not_pollute_the_torso_normal():
    garment = _shell(lambda *_: 6)

    def assess(start):
        # Add a disjoint patch whose inner boundary is one ray beyond
        # or one ray inside the outer limit of the measurement window.
        arm = _shell(lambda *_: 80, omit=lambda a: not (95 < a * 180 / pi < start))
        return review_darts(_shell(lambda *_: 0) + arm, garment, analysis=_analysis(0))

    outside = assess(110)
    assert outside["zones"]["back_left_mid"]["issue"] == "within_tolerance"
    assert outside["metrics"]["coverage"] == 1
    inside = assess(114)
    assert inside["zones"]["back_left_mid"]["issue"] == "multiple_surfaces"


def test_a_dominant_long_ridge_with_weaker_neighbours_is_not_distributed_slack():
    def ridge(a, y):
        d = abs((a + pi) % tau - pi)
        return (
            11 + 1.6 * cos(18 * a) + (6 if abs(d - pi / 6) < 0.05 else 0)
            if cos(a) > 0 and 70 <= y <= 130
            else 6
        )

    report = _review(_shell(ridge))
    assert report["zones"]["front_left_mid"]["issue"] == "check_fold_or_seam"
    assert report["zones"]["front_left_mid"]["peak_ripple_mm"] > 3
    assert not report["can_adjust"]
