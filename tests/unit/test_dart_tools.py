"""Exercise the MCP boundary with a private, synthetic surface-capture transport."""

import json
from math import cos, sin, tau
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from mcp.server.mcpserver import MCPServer

from md_mcp_server.config import ServerConfig
from md_mcp_server.tools import dart_tools

_BODY = dict(
    chest=910, waist=740, shoulder_span=375, neck_width=155, armhole_depth=205, bodice_length=417
)
_REVIEW = dict(mode="review", parameters={"dart_intake": 16}, settled=True, single_layer=True)


def _surface(radius):
    """Two concentric open shells give the real mesh readers a known clearance."""
    n = 36
    rows = [
        f"v {radius * sin(i * tau / n)} {y} {radius * cos(i * tau / n)}"
        for y in (0, 200)
        for i in range(n)
    ]
    for i in range(n):
        a, b = i + 1, (i + 1) % n + 1
        rows.extend((f"f {a} {b} {b + n}", f"f {a} {b + n} {a + n}"))
    return ("\n".join(rows) + "\n").encode()


class SurfaceClient:
    """Only the two read calls are permitted. No rig, real process or discovery."""

    def __init__(self, config):
        self.root = config.runtime_dir("local")
        self.calls = []
        self.scene = dict(avatar_count=1, pattern_count=1, revision="r1")
        self.surfaces = dict(avatar=_surface(100), garment=_surface(106))
        self.stale_at = None

    def resolve_instance(self, instance_id):
        assert instance_id in (None, "local")
        self.calls.append("resolve")
        return SimpleNamespace(instance_id="local")

    def call(self, method, args, *, instance_id, is_mutating=False, timeout_sec=None):
        assert instance_id == "local" and is_mutating is False
        revision = self.scene["revision"]
        if method == "scene.get_summary":
            stage = "before" if self.calls[-1] == "resolve" else "after"
            self.calls.append(stage)
            return self.scene | dict(revision="stale" if self.stale_at == stage else revision)
        assert method == "surface.capture"
        assert timeout_sec >= 90 and args["expected_revision"] == revision
        source = args["source"]
        self.calls.append(source)
        key = args["capture_id"]
        assert args["retry_capture_id"] != key
        path = self.root / ("surface_" + key) / "surface.obj"
        path.parent.mkdir(parents=True)
        path.write_bytes(self.surfaces[source])
        return dict(
            capture_id=key,
            size=path.stat().st_size,
            revision="stale" if self.stale_at == source else revision,
        )


@pytest.fixture
def rig(tmp_path, monkeypatch):
    config = ServerConfig(state_dir=tmp_path)
    client = SurfaceClient(config)
    server = MCPServer("dart-tests")
    lookup = Mock()
    lookup.hints.side_effect = lambda signals: {"signals": signals}
    analyze = Mock(
        return_value=dict(
            body=_BODY.copy(),
            parameters={"front_dart_intake": 12, "back_dart_intake": 15},
            frame=dict(front_xz=[0, 1], waist_center_mm=[0, 0, 0]),
            sections=dict(chest=dict(center_mm=[0, 200, 0])),
            status="estimated",
            confidence="medium",
        )
    )
    monkeypatch.setattr(dart_tools, "analyze_darts", analyze)
    dart_tools.register_dart_tools(server, client, config, lookup)

    async def fit(**kwargs):
        args = dict(expected_revision=client.scene["revision"], instance_id="local")
        response = await server.call_tool("md_fit_darts", args | kwargs)
        assert not list(client.root.glob("surface_*"))
        if response.is_error:
            return json.loads(response.content[0].text)
        return response.structured_content

    return SimpleNamespace(server=server, client=client, analyze=analyze, fit=fit)


async def test_measure_preview_reads_only_the_avatar_and_keeps_explicit_inputs(rig):
    points = [[-60, 155, 118], [60, 155, 118]]
    data = await rig.fit(
        body={"waist": 730},
        parameters=dict(front_dart_intake=18),
        front_xz=[0, 1],
        bust_points_mm=points,
    )
    assert data["ok"] and data["visual_review_required"] and not data["scene_modified"]
    assert rig.client.calls == ["resolve", "before", "avatar", "after"]
    assert data["signals"] == ["dart_fit"]
    assert len(rig.analyze.call_args.args[0]) == 72
    assert rig.analyze.call_args.kwargs["bust_points_mm"] == tuple(map(tuple, points))
    preview = data["trial"]["preview"]
    assert preview["tool"] == "md_build_pattern_template"
    assert preview["arguments"] == dict(
        template="bodice",
        body=_BODY | dict(waist=730),
        unit="mm",
        require_body=True,
        dry_run=True,
        auto_arrange=False,
        parameters=dict(front_dart_intake=18, back_dart_intake=15),
    )
    assert data["trial"]["metrics_mm"]["finished_waist"] == 790


@pytest.mark.parametrize("issue", ["missing", "missing_lower", "insufficient", "invalid_intake"])
async def test_measure_never_fills_missing_dimensions_or_previews_unsupported_geometry(rig, issue):
    options = {}
    analysis = rig.analyze.return_value
    if issue == "missing":
        analysis["body"].pop("shoulder_span")
    elif issue == "missing_lower":
        options["template"] = "dress"
    elif issue == "insufficient":
        analysis["status"] = "insufficient"
    else:
        options["parameters"] = dict(front_dart_intake=1)
    report = await rig.fit(**options)
    assert report["ok"] and report["trial"]["reason"]
    assert "preview" not in report["trial"]


@pytest.mark.parametrize("stage", ["before", "garment", "avatar", "after"])
async def test_scene_change_invalidates_the_entire_review(rig, stage):
    rig.client.stale_at = stage
    data = await rig.fit(**_REVIEW)
    assert data["error_type"] == "STALE_TARGET"
    assert rig.client.calls[-1] == stage and "baseline" not in data


@pytest.mark.parametrize("avatars,patterns", [(0, 1), (2, 1), (1, 0)])
async def test_review_requires_one_body_and_cloth_before_any_export(rig, avatars, patterns):
    rig.client.scene.update(avatar_count=avatars, pattern_count=patterns)
    data = await rig.fit(**_REVIEW)
    assert data["error_type"] == "GEOMETRY_INVALID"
    assert rig.client.calls == ["resolve", "before"]


async def test_insufficient_surface_abstains_from_review(rig):
    rig.analyze.return_value["status"] = "insufficient"
    report = await rig.fit(**_REVIEW)
    assert not report["review"]["can_adjust"]
    assert report["review"]["blockers"] and not report["review"]["suggested_parameters"]
    assert "trial" not in report and "baseline" not in report


@pytest.mark.parametrize(
    "blocker", ["uncertain_frame", "settle_unconfirmed", "single_layer_unconfirmed"]
)
async def test_unreliable_review_cannot_suggest_a_correction(rig, blocker):
    args = _REVIEW.copy()
    if blocker == "uncertain_frame":
        rig.analyze.return_value.update(status="needs_review", confidence="low")
    else:
        args.pop("settled" if blocker == "settle_unconfirmed" else "single_layer")
    report = await rig.fit(**args)
    review = report["review"]
    assert blocker in review["blockers"] and not review["can_adjust"]
    assert not review["suggested_parameters"] and not review["manual_trials"]
    assert "trial" not in report


async def test_review_baseline_is_not_a_measurement_input(rig):
    baseline = (await rig.fit(**_REVIEW))["baseline"]
    rig.client.calls.clear()
    rejected = await rig.fit(baseline=baseline)
    assert rejected["error_type"] == "GEOMETRY_INVALID" and not rig.client.calls


async def test_fresh_surface_without_torso_evidence_cannot_fall_back_to_supplied_body(
    rig, monkeypatch
):
    from md_mcp_server.cad.dart_fit import analyze_darts

    monkeypatch.setattr(dart_tools, "analyze_darts", analyze_darts)
    rig.client.surfaces["avatar"] = b"v -10 0 1\nv 10 0 2\nv 0 1 0\nf 1 2 3\n"
    data = await rig.fit(body=_BODY, front_xz=[0, 1])
    assert data["analysis"]["status"] == "insufficient"
    assert "preview" not in data["trial"]


async def test_real_review_and_retest_use_both_private_captures(rig):
    first = await rig.fit(**_REVIEW)
    assert rig.client.calls == ["resolve", "before", "garment", "avatar", "after"]
    assert first["crossings"] == dict(avatar=0, self=0)
    assert first["signals"] == ["dart_fit", "dart_review"]
    assert first["baseline"]["coverage"] == 1 and not first["review"]["can_adjust"]
    rig.client.scene["revision"] = "r2"
    second = await rig.fit(**_REVIEW, baseline=first["baseline"])
    assert second["revision"] == "r2" and second["comparison"]["status"] == "compare_views"
    assert second["comparison"]["fit_error_change_mm"] == 0
    assert second["comparison"]["ripple_change_mm"] == 0


@pytest.mark.parametrize(
    "issue",
    ["body", "exclusions", "target", "coverage", "settled", "layers", "crossing", "no_data"],
)
async def test_baseline_cannot_certify_changed_or_uncertain_measurements(rig, issue):
    before = (await rig.fit(**_REVIEW))["baseline"]
    args = _REVIEW | dict(baseline=before)
    expected = "inspect_manually"
    if issue == "body":
        rig.client.surfaces["avatar"] = _surface(101)
        expected = "incompatible_frame"
    elif issue == "exclusions":
        args["excluded_zones"] = ["front_left_mid"]
        expected = "incompatible_frame"
    elif issue == "target":
        args["target_gap_mm"] = 8
        expected = "incompatible_frame"
    elif issue == "settled":
        args["settled"] = False
    elif issue == "layers":
        before["single_layer"] = False
    elif issue == "coverage":
        before["coverage"] = 0.53
    elif issue == "crossing":
        before["crossings"] = 1
    else:
        args["excluded_zones"] = [
            f"{face}_{side}_{band}"
            for face in ("front", "back")
            for side in ("left", "right")
            for band in ("waist", "mid", "chest")
        ]
        expected = "no_coverage"
    result = await rig.fit(**args)
    assert result["comparison"] == {"status": expected}


@pytest.mark.parametrize("issue", ["none", "missing_parameters", "invalid_patch", "missing_body"])
async def test_review_suggestions_must_compile_against_current_parameters(rig, monkeypatch, issue):
    args = _REVIEW.copy()
    if issue == "missing_parameters":
        args.pop("parameters")
    if issue == "missing_body":
        rig.analyze.return_value["body"].pop("neck_width")
    candidate = dict(front_dart_intake=1 if issue == "invalid_patch" else 13)
    review = Mock(
        return_value=dict(
            can_adjust=True,
            suggested_parameters=candidate,
            blockers=[],
            metrics=dict(fit_error_mm=3, ripple_mm=2, coverage=1),
        )
    )
    monkeypatch.setattr(dart_tools, "review_darts", review)
    result = await rig.fit(**args)
    if issue == "none":
        preview = result["trial"]["preview"]["arguments"]
        assert preview["parameters"] == dict(dart_intake=16, front_dart_intake=13)
        assert preview["dry_run"] and preview["require_body"]
    else:
        assert "trial" not in result
        assert not result["review"]["can_adjust"]
        assert not result["review"]["suggested_parameters"] and result["review"]["blockers"]


async def test_balance_and_manual_checks_stay_separate_from_dart_correction(rig, monkeypatch):
    review = Mock(
        return_value=dict(
            can_adjust=False,
            suggested_parameters={},
            blockers=["check_length_first"],
            metrics=dict(fit_error_mm=2, ripple_mm=1, coverage=1),
            balance=dict(body_patch={"bodice_length": 424}),
            manual_trials=[
                dict(parameters=dict(dart_curve=0.04)),
                dict(parameters=dict(dart_curve=3)),
            ],
        )
    )
    monkeypatch.setattr(dart_tools, "review_darts", review)
    report = await rig.fit(**_REVIEW, body=_BODY, hem_at_waist=True)
    assert review.call_args.kwargs["hem_at_waist"] is True
    preview = report["balance_trial"]["preview"]["arguments"]
    assert preview["body"] == _BODY | dict(bodice_length=424)
    assert preview["dry_run"] and "trial" not in report
    valid, invalid = report["review"]["manual_trials"]
    assert valid["preview"]["arguments"]["dry_run"]
    assert invalid["invalid_reason"] and not invalid["parameters"] and "preview" not in invalid


@pytest.mark.parametrize(
    "args",
    [
        {},
        dict(mode="review"),
        dict(mode="review", template="dress", body=_BODY),
        dict(mode="review", body=_BODY, parameters={"shaping": "double_ended"}),
    ],
)
async def test_hem_opt_in_needs_a_known_waist_length_bodice(rig, args):
    result = await rig.fit(**args, hem_at_waist=True)
    assert result["error_type"] == "GEOMETRY_INVALID" and not rig.client.calls


@pytest.mark.parametrize(
    "params",
    [
        {"transfer_ratio": "half"},
        {"transfer_ratio": True},
        {"hem_balance": []},
        {"dart_intake": -10},
        {"shaping": ["side_bust"]},
        {"chest": 840},
    ],
)
async def test_bad_parameters_fail_before_live_export(rig, params):
    result = await rig.fit(mode="review", parameters=params)
    assert result["error_type"] == "GEOMETRY_INVALID"
    assert not rig.client.calls


async def test_unreliable_baseline_or_fully_inside_cloth_is_not_an_improvement(rig):
    before = await rig.fit(**_REVIEW)
    legacy = before["baseline"].copy()
    legacy.pop("comparable")
    assert (await rig.fit(**_REVIEW, baseline=legacy))["comparison"]["status"] == "inspect_manually"
    rig.client.surfaces["garment"] = _surface(99)
    inside = await rig.fit(**_REVIEW, baseline=before["baseline"])
    assert inside["crossings"] == {"avatar": 0, "self": 0}
    assert inside["comparison"] == {"status": "inspect_manually"}
    assert not inside["baseline"]["comparable"]
    rig.client.surfaces["garment"] = _surface(106)
    assert (await rig.fit(**_REVIEW, baseline=inside["baseline"]))["comparison"][
        "status"
    ] == "inspect_manually"


async def test_transfer_is_offline_and_orders_closed_pattern_entries(rig):
    args = dict(
        apex_mm=[0, 0],
        source_feet_mm=[[-10, -100], [10, -100]],
        targets=[
            dict(name="second", entry_mm=[0, 170], share=0.3, finish="flare"),
            dict(name="first", entry_mm=[150, 0], share=0.7, setback_mm=24),
        ],
    )
    result = await rig.server.call_tool("md_plan_dart_transfer", args)
    data = result.structured_content
    assert not result.is_error and data["local_only"] and data["signals"] == ["dart_spread"]
    first, second = data["targets"]
    assert first["name"] == "first" and first["rotation_after_deg"] == second["rotation_before_deg"]
    assert first["tip_mm"] and second["tip_mm"] is None
    args["targets"][1]["share"] = 0.3
    rejected = await rig.server.call_tool("md_plan_dart_transfer", args)
    assert rejected.is_error and "GEOMETRY_INVALID" in rejected.content[0].text
    assert not rig.client.calls
