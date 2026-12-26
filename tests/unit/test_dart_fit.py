from math import cos, exp, sin, tau

import pytest

from md_mcp_server.cad.blocks import generate
from md_mcp_server.cad.dart_fit import analyze_darts
from md_mcp_server.knowledge import Knowledge


def _torso(*, arms=True, peaks=True, taper=True, height=1, offset=0, drift=0):
    pts = []
    for h in range(-180, 290, 10):
        y = h * height + offset
        fullness = min(1, abs(h) / 160) if taper else 0
        for i in range(96):
            a = tau * i / 96
            x = sin(a) * (109 + 29 * fullness)
            z = cos(a) * (76 + 22 * fullness)
            if peaks:
                crest = exp(-(((abs(x) - 68) / 28) ** 2))
                z += crest * (
                    44 * exp(-(((h - 155) / 45) ** 2))
                    if z > 0
                    else -32 * exp(-(((h - 205) / 52) ** 2))
                )
            pts.append((x + drift * max(0, h), y, z))
        if arms:
            for side in (-1, 1):
                pts.extend(
                    (side * 280 + 33 * sin(i * tau / 24), y, 34 * cos(i * tau / 24))
                    for i in range(24)
                )
    return pts


_BODY = dict(shoulder_span=338, neck_width=143, bodice_length=397, armhole_depth=188)


def _whole():
    pts = [p for p in _torso() if p[1] < 210]
    for y in range(210, 610, 10):
        if y < 390:
            w, d = 225 - (y - 210) * 0.32, 93
        elif y < 470:
            w, d = 63 + 0.1 * abs(y - 440), 60
        else:
            w, d = 90, 105
        pts.extend((w * sin(i * tau / 72), y, d * cos(i * tau / 72)) for i in range(72))
    return pts


def test_oblique_forearm_slices_do_not_displace_the_waist_on_a_shallow_torso():
    torso = [(x * 1.15, y, z * 0.92) for x, y, z in _torso(arms=False)]
    arms = [
        (sign * 373 + 69 * sin(i * tau / 40), y, 28 * cos(i * tau / 40))
        for y in range(-180, 290, 10)
        for sign in (-1, 1)
        for i in range(40)
    ]

    def scan(pts):
        return analyze_darts(
            [(100 - x, y + 350, 53 - z) for x, y, z in pts], front_xz=(0, -1), body=_BODY
        )

    ref, test = scan(torso), scan(torso + arms)
    assert test["sections"]["waist"]["excluded_vertices"] == 80
    assert test["body"] == ref["body"]
    assert test["sections"]["waist"]["y_mm"] == 350


def test_full_surface_without_landmarks_gives_a_valid_initial_block():
    report = analyze_darts(_whole())
    assert report["dry_run"] and report["status"] == "estimated"
    assert report["confidence"] == "medium"
    assert not report["missing_body"]
    balance = report["balance"]
    assert balance["method"] == "paired_tapes"
    assert balance["vertical_armhole_mm"] == pytest.approx(185)
    assert balance["vertical_bodice_mm"] == pytest.approx(390)
    assert balance["front_mm"] > balance["back_mm"] > balance["vertical_bodice_mm"]
    assert report["body"]["bodice_length"] == pytest.approx(
        (balance["front_mm"] + balance["back_mm"]) / 2, abs=0.01
    )
    assert report["body"]["armhole_depth"] == pytest.approx(
        (balance["front_to_underarm_mm"] + balance["back_to_underarm_mm"]) / 2, abs=0.01
    )
    assert report["parameters"]["front_back_balance"] == pytest.approx(
        balance["front_mm"] - balance["back_mm"]
    )
    assert report["sections"]["waist"]["excluded_vertices"] == 48
    for section in report["sections"].values():
        assert section["front_arc_mm"] + section["back_arc_mm"] == pytest.approx(
            section["perimeter_mm"], abs=0.02
        )
    assert report["landmarks"]["scapula"]["source"] == "estimated"
    assert report["landmarks"]["bust"]["above_waist_mm"] == 160
    trial = report["parameters"]
    assert 0 < trial["transfer_ratio"] < 1
    assert trial["front_dart_intake"] > trial["back_dart_intake"] >= 5
    draft = generate("bodice", body=report["body"], parameters=trial, require_body=True)
    metrics = draft["metrics_mm"]
    assert metrics["front_bodice_length"] == pytest.approx(balance["front_mm"], abs=0.01)
    assert metrics["back_bodice_length"] == pytest.approx(balance["back_mm"], abs=0.01)
    assert 0 < metrics["front_waist_intake"] < trial["front_dart_intake"]
    assert metrics["side_intake"] > 0
    assert metrics["back_shoulder_intake"] >= 3
    assert metrics["finished_waist"] == pytest.approx(report["body"]["waist"] + 60)


def test_measured_dart_params_reach_both_dress_plans_without_a_default_apex(monkeypatch):
    monkeypatch.delenv("MD_MCP_KNOWLEDGE_DIR", raising=False)
    library = Knowledge.load()
    report = analyze_darts(_whole())
    for name in ("style.waisted", "style.shirt_dress"):
        initial = library.construction(name)
        assert "apex_above_waist" not in initial["steps"][0]["request"]["parameters"]
        plan = library.construction(
            name,
            body=report["body"] | {"upper_arm": 296},
            parameters={"shell": report["parameters"]},
            require_body=True,
        )
        assert plan["dry_run"] and not plan["defaulted_bindings"]
        assert {"inspection.dart_fit", "shaping.transfer", "shaping.dart"} <= set(
            plan["techniques"]
        )
        assert any("parameters.shell" in step for step in plan["procedure_steps"])
        shell = next(s["request"] for s in plan["steps"] if s["block"] == "shell")
        assert report["parameters"].items() <= shell["parameters"].items()
        metrics = generate(
            "bodice", body=shell["body"], parameters=shell["parameters"], require_body=True
        )["metrics_mm"]
        assert metrics["front_waist_intake"] > 0 and metrics["side_intake"] > 0
        assert metrics["back_shoulder_intake"] > 0


def test_fitting_links_are_bidirectional_and_searchable_by_template(monkeypatch):
    monkeypatch.delenv("MD_MCP_KNOWLEDGE_DIR", raising=False)
    library = Knowledge.load()
    for term, component in (
        ("后肩省", "component.contour"),
        ("curved dart", "component.contour"),
        ("部分转省", "component.contour"),
        ("bodice balance", "component.shell"),
    ):
        result = library.search(term, "dress", "", 5, 0, kind="component")
        assert result["results"][0]["id"] == component
        assert "inspection.dart_fit" in library.guides([component])["guides"][0]["techniques"]
    fitting = library.guides(["inspection.dart_fit"])["guides"][0]
    assert {
        "component.shell",
        "component.contour",
        "combine.arc_waist",
        "combine.tucked_opening",
    } <= set(fitting["used_by"])


def test_missing_vertical_samples_are_flagged_not_bridged():
    surface = [p for p in _whole() if not 220 < p[1] < 340]
    report = analyze_darts(surface)
    assert report["balance"]["method"] == "vertical_fallback"
    assert report["status"] == "needs_review"
    assert report["body_sources"]["bodice_length"] == "vertical_fallback"
    assert report["body"]["bodice_length"] == report["balance"]["vertical_bodice_mm"]
    assert report["body"]["armhole_depth"] == report["balance"]["vertical_armhole_mm"]
    assert "front_back_balance" not in report["parameters"]


def test_large_neck_shift_requires_manual_balance_instead_of_silent_clipping():
    displaced = [
        (x, y + 0.3 * max(y - 210, 0), z - 92 * min(1, max(0, (y - 355) / 35)))
        for x, y, z in _whole()
    ]
    report = analyze_darts(displaced)
    assert report["balance"]["front_minus_back_mm"] > 80
    assert "front_back_balance" not in report["parameters"]
    assert report["status"] == "needs_review"
    assert any("front_back_balance" in warning for warning in report["warnings"])


def test_balance_requires_both_peaks_and_does_not_replace_manual_length_or_balance():
    cloud = _whole()
    for options in (
        dict(body={"bodice_length": 412}),
        dict(body={"armhole_depth": 195}),
        dict(parameters={"front_back_balance": 0}),
    ):
        report = analyze_darts(cloud, **options)
        assert report["balance"]["method"] == "paired_tapes"
        assert "front_back_balance" not in report["parameters"]
    smooth = [p for p in _torso(peaks=False) if p[1] < 210] + [p for p in cloud if p[1] >= 210]
    report = analyze_darts(smooth)
    assert report["balance"]["front_via"] == "vertical_neck_projection"
    assert "front_back_balance" not in report["parameters"]


@pytest.mark.parametrize("fx,fz", [(1, 0), (0, -1), (0.6, 0.8)])
def test_user_frame_is_in_world_units_and_not_tied_to_sample_density(fx, fz):
    def rotate(x, y, z):
        return (x * fz + z * fx + 500, y - 670, z * fz - x * fx - 240)

    bare = analyze_darts(_torso(arms=False), body=_BODY)
    cloud = [rotate(*p) for p in reversed(_torso())]
    result = analyze_darts(cloud, front_xz=(3 * fx, 3 * fz), body=_BODY)
    assert result["frame"]["waist_center_mm"] == pytest.approx(rotate(0, 0, 0))
    assert result["frame"]["front_xz"] == pytest.approx((fx, fz))
    assert result["body"] == bare["body"]
    assert result["parameters"] == bare["parameters"]
    for p, q in zip(
        bare["landmarks"]["bust"]["points_mm"],
        result["landmarks"]["bust"]["points_mm"],
        strict=True,
    ):
        assert rotate(*p) == pytest.approx(q, abs=0.001)
    if not fz:
        assert analyze_darts(cloud)["status"] == "insufficient"


def test_heights_use_local_shape_and_do_not_imply_extra_intake():
    base = analyze_darts(_torso())
    longer = analyze_darts(_torso(height=1.4, offset=-875))
    assert longer["sections"]["waist"]["y_mm"] == -875
    assert (
        longer["landmarks"]["bust"]["above_waist_mm"]
        == 1.4 * base["landmarks"]["bust"]["above_waist_mm"]
    )
    assert longer["parameters"]["front_dart_intake"] == base["parameters"]["front_dart_intake"]
    assert set(longer["missing_body"]) == set(_BODY)
    assert "back_shoulder_intake" not in longer["parameters"]
    assert longer["status"] == "needs_review"


def test_manual_points_and_section_heights_override_estimates_without_overwriting_style():
    style = dict(front_dart_intake=17, shaping="side_bust", transfer_ratio=0.5)
    cloud = _torso()
    result = analyze_darts(
        cloud,
        body=_BODY,
        parameters=style,
        waist_y_mm=10,
        chest_y_mm=170,
        bust_points_mm=[[72, 150, 125], [-72, 150, 125]],
        scapula_points_mm=[[-67, 200, -116], [67, 200, -116]],
    )
    assert result["landmarks"]["bust"]["source"] == "supplied"
    assert result["landmarks"]["scapula"]["source"] == "supplied"
    assert result["parameters"]["apex_above_waist"] == 140
    assert result["parameters"]["dart_spacing"] == 144
    assert style.keys().isdisjoint(result["parameters"])
    generate(
        "bodice", body=result["body"], parameters=result["parameters"] | style, require_body=True
    )
    no_waist = analyze_darts(cloud, body=_BODY, parameters={"dart_intake": 0})
    assert {"front_dart_intake", "back_dart_intake", "transfer_ratio", "shaping"}.isdisjoint(
        no_waist["parameters"]
    )


def test_zero_taper_or_permitted_waist_growth_does_not_invent_waist_intake():
    cylinder = _torso(peaks=False, taper=False)
    unspecified = analyze_darts(cylinder)
    assert unspecified["status"] == "insufficient" and not unspecified["parameters"]
    explicit = analyze_darts(cylinder, waist_y_mm=0, chest_y_mm=160, parameters={"chest_ease": 350})
    roomy = analyze_darts(_torso(), parameters={"chest_ease": 0, "waist_ease": 300})
    for report in (explicit, roomy):
        assert report["allocation"]["available_mm"] == 0
        assert (
            report["parameters"]["front_dart_intake"]
            == report["parameters"]["back_dart_intake"]
            == 0
        )
        assert "shaping" not in report["parameters"]


def test_ellipse_has_no_bilateral_landmarks():
    result = analyze_darts(_torso(peaks=False), body=_BODY)
    assert result["status"] == "needs_review" and result["confidence"] == "low"
    assert all(p["source"] == "unresolved" for p in result["landmarks"].values())
    assert result["parameters"]["front_dart_intake"] > 0
    assert {"transfer_ratio", "back_shoulder_intake", "apex_above_waist"}.isdisjoint(
        result["parameters"]
    )


def test_trunk_drift_unsupported_girth_and_underarm_contact_do_not_become_darts():
    cloud = _torso()
    touching = [(x - (136 if x > 0 else -136) if abs(x) > 170 else x, y, z) for x, y, z in cloud]
    for result in (
        analyze_darts(_torso(drift=0.5)),
        analyze_darts(cloud, body={"waist": 1200}),
        analyze_darts(touching, waist_y_mm=0, chest_y_mm=170),
        analyze_darts(cloud, chest_y_mm=-40),
    ):
        assert result["status"] == "insufficient" and not result["parameters"]


@pytest.mark.parametrize(
    "options",
    [
        dict(waist_y_mm=float("nan")),
        dict(front_xz=[0, 0]),
        dict(body={"chest": -3}),
        dict(parameters={"chest_ease": -1}),
        dict(bust_points_mm=[[60, 160, 125], [65, 161, 127]]),
        dict(scapula_points_mm=[[-65, 210, -8], [65, 210, -8]]),
        dict(bust_points_mm=[[-65, 140, 33], [65, 140, 33]]),
    ],
)
def test_invalid_overrides_are_not_silently_replaced(options):
    with pytest.raises(ValueError):
        analyze_darts(_torso(), **options)
