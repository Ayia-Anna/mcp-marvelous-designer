"""Read-only fitting on one exported avatar, with optional independent cloth review."""

import hashlib
import json
import math
import struct
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool

from ..cad.blocks import BODY, CATALOG, generate
from ..cad.dart_fit import analyze_darts
from ..cad.dart_spread import DartTarget, Point, plan_spread
from ..cad.spatial import vertices
from ..protocol import BridgeRPCError
from ..vision.crossings import avatar_reader, crossings, thin_mesh
from ..vision.dart_review import review_darts
from .common import OFFLINE, error_result, ok_result
from .spatial_tools import sample

Point3 = tuple[float, float, float]


class DartBaseline(BaseModel):
    """Small comparison sample. Never used to authorize a change."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    frame_id: str = Field(min_length=24, max_length=24)
    fit_error_mm: float = Field(ge=0)
    ripple_mm: float = Field(ge=0)
    coverage: float = Field(ge=0, le=1)
    crossings: int = Field(ge=0)
    settled: StrictBool
    single_layer: StrictBool
    comparable: StrictBool = False


def _validate_inputs(template, body, style):
    """Reject malformed inputs before exporting. Permit incomplete measurements."""
    for key, value in (body or {}).items():
        if key not in BODY or not BODY[key].low <= value <= BODY[key].high:
            raise ValueError(f"Check body measurement {key} in mm.")
    for key, value in (style or {}).items():
        field = CATALOG[template].fields.get(key)
        if not field or key in BODY:
            raise ValueError(f"Unknown or misplaced {template} parameter: {key}.")
        if field.choices:
            if value not in field.choices:
                raise ValueError(f"{key} must be one of {field.choices}.")
        elif type(value) not in (int, float) or not field.low <= value <= field.high:
            raise ValueError(f"Check {key} against the template limits ({field.unit}).")


def _trial(analysis, template, body, parameters):
    """Validate the exact proposed draft. No hidden fallback to an example body."""
    if analysis["status"] == "insufficient":
        return dict(reason="Insufficient surface evidence. Supply landmarks or take measurements.")
    try:
        draft = generate(template, body=body, parameters=parameters, require_body=True)
    except ValueError as exc:
        return dict(reason=str(exc))
    return dict(
        preview=dict(
            tool="md_build_pattern_template",
            arguments=dict(
                template=template,
                body=body,
                parameters=parameters,
                unit="mm",
                require_body=True,
                dry_run=True,
                auto_arrange=False,
            ),
        ),
        metrics_mm=draft["metrics_mm"],
        finishing=draft["finishing"],
    )


def _compare(
    review, analysis, template, exclude, target, hits, settled, single, baseline, avatar_id
):
    metrics = review["metrics"]
    if any(metrics.get(k) is None for k in ("fit_error_mm", "ripple_mm", "coverage")):
        return dict(comparison=dict(status="no_coverage"))
    # A different body, direction, sampling height or target invalidates the comparison.
    identity = [
        template,
        analysis.get("frame"),
        analysis.get("sections"),
        avatar_id,
        sorted(set(exclude)),
        target,
    ]
    key = hashlib.sha256(
        json.dumps(identity, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()[:24]
    current = DartBaseline(
        frame_id=key,
        fit_error_mm=metrics["fit_error_mm"],
        ripple_mm=metrics["ripple_mm"],
        coverage=metrics["coverage"],
        crossings=sum(hits.values()),
        settled=settled,
        single_layer=single,
        comparable=(
            review.get("confidence") in ("medium", "high")
            and not review.get("hard_blockers")
            and not metrics.get("penetration_fraction")
            and not metrics.get("ambiguous_fraction")
        ),
    )
    result = dict(baseline=current.model_dump())
    if baseline:
        if baseline.frame_id != current.frame_id:
            result["comparison"] = dict(status="incompatible_frame")
        elif (
            not (baseline.settled and settled and single and baseline.single_layer)
            or not (baseline.comparable and current.comparable)
            or max(current.crossings, baseline.crossings)
            or min(current.coverage, baseline.coverage) < 0.95
            or abs(current.coverage - baseline.coverage) > 0.05
        ):
            result["comparison"] = dict(status="inspect_manually")
        else:
            result["comparison"] = dict(
                status="compare_views",
                fit_error_change_mm=round(current.fit_error_mm - baseline.fit_error_mm, 3),
                ripple_change_mm=round(current.ripple_mm - baseline.ripple_mm, 3),
                coverage_change=round(current.coverage - baseline.coverage, 4),
                note="Positive values mean increases. Compare the same design, fabric, pose and release interval. Lower errors cannot establish fit alone.",
            )
    return result


def register_dart_tools(mcp, client, config, knowledge=None):
    @mcp.tool(
        name="md_plan_dart_transfer",
        annotations=OFFLINE,
        description=(
            "Offline 2D local slash-and-spread in mm. Supply the pivot, original dart feet "
            "(fixed foot first), and one or more radial entries on the CLOSED pattern. "
            "Divide the pivot angle into positive shares summing to 1. Each finish is dart, "
            "panel, tuck, gather or flare. Returns local openings and checks, not a full pattern."
        ),
    )
    def transfer(apex_mm: Point, source_feet_mm: tuple[Point, Point], targets: list[DartTarget]):
        try:
            result = plan_spread(apex_mm, source_feet_mm, targets)
            if knowledge:
                result.update(knowledge.hints(signals=["dart_spread"]))
            return ok_result(result)
        except ValueError as exc:
            return error_result(BridgeRPCError("GEOMETRY_INVALID", str(exc)))

    @mcp.tool(
        name="md_fit_darts",
        annotations=OFFLINE,
        description=(
            "Read one MD avatar mesh in world mm, without arrangement points. Use mode=measure "
            "before drafting a fitted bodice. Check waist, bust and back evidence and the preview. "
            "Assumes a standing torso with +Y up. Supply front_xz for other facing directions and "
            "paired world XYZ landmarks if needed. In mode=review export actual cloth after release. "
            "Report local gap and ripple proxies, crossings and conservative candidate corrections. "
            "Pass the current template body and parameters, exclude intentional folds by zone, "
            "confirm settled and single_layer only for a verified area. Recheck using the returned "
            "baseline with identical settings. Zone names follow {front|back}_{left|right}_{waist|mid|chest}. "
            "Use hem_at_waist only for a waist-length bodice with a level free lower edge. "
            "Never edits, simulates or infers fabric stress."
        ),
    )
    def fit_darts(
        expected_revision: str,
        mode: Literal["measure", "review"] = "measure",
        template: Literal["bodice", "dress"] = "bodice",
        body: dict[str, float] | None = None,
        parameters: dict[str, Any] | None = None,
        waist_y_mm: float | None = None,
        chest_y_mm: float | None = None,
        front_xz: tuple[float, float] | None = None,
        bust_points_mm: tuple[Point3, Point3] | None = None,
        scapula_points_mm: tuple[Point3, Point3] | None = None,
        target_gap_mm: float = 6.0,
        excluded_zones: list[str] | None = None,
        settled: StrictBool = False,
        single_layer: StrictBool = False,
        hem_at_waist: StrictBool = False,
        baseline: DartBaseline | None = None,
        instance_id: str | None = None,
    ):
        try:
            if not math.isfinite(target_gap_mm) or not 0 < target_gap_mm <= 100:
                raise ValueError("Supply a positive target gap in mm up to 100.")
            if baseline and mode != "review":
                raise ValueError("A baseline applies to review only.")
            _validate_inputs(template, body, parameters)
            if hem_at_waist and (
                mode != "review"
                or template != "bodice"
                or not body
                or "bodice_length" not in body
                or (parameters or {}).get("shaping") == "double_ended"
            ):
                raise ValueError(
                    "Hem check needs a waist-length bodice in review mode and its current bodice_length."
                )
            inst = client.resolve_instance(instance_id).instance_id

            def current():
                scene = client.call("scene.get_summary", {}, instance_id=inst)
                if scene["revision"] != expected_revision:
                    raise BridgeRPCError("STALE_TARGET", "Scene changed during dart analysis.")
                return scene

            before = current()
            if before["avatar_count"] != 1:
                raise ValueError("Select a scene with exactly one avatar.")
            if mode == "review" and not before["pattern_count"]:
                raise ValueError("Drape the garment before reviewing.")

            def read(source, reader):
                return sample(client, config, inst, expected_revision, source, reader)

            garment = read("garment", thin_mesh) if mode == "review" else None

            def read_body(path):
                return vertices(path), avatar_reader(garment)(path) if garment else None

            points, avatar = read("avatar", read_body)
            section_args = dict(
                waist_y_mm=waist_y_mm,
                chest_y_mm=chest_y_mm,
                front_xz=front_xz,
                bust_points_mm=bust_points_mm,
                scapula_points_mm=scapula_points_mm,
            )
            analysis = analyze_darts(points, body=body, parameters=parameters, **section_args)
            report = dict(
                mode=mode,
                revision=expected_revision,
                analysis=analysis,
                visual_review_required=True,
                scene_modified=False,
            )
            measurements = {**analysis.get("body", {}), **(body or {})}
            style = parameters or {}
            signals = ["dart_fit"]
            if mode == "measure":
                proposed = {**analysis.get("parameters", {}), **style}
                report["trial"] = _trial(analysis, template, measurements, proposed)
            elif not avatar or not garment or analysis["status"] == "insufficient":
                report["review"] = dict(
                    can_adjust=False,
                    suggested_parameters={},
                    blockers=["No reliable torso or overlapping surfaces."],
                )
            else:
                hits = dict(
                    avatar=crossings(garment, avatar)["triangle_pairs"],
                    self=crossings(garment)["triangle_pairs"],
                )
                report["crossings"] = hits
                exclude = excluded_zones or []
                review = review_darts(
                    avatar,
                    garment,
                    analysis=analysis,
                    parameters=parameters,
                    template=template,
                    target_gap_mm=target_gap_mm,
                    excluded_zones=exclude,
                    settled=settled,
                    single_layer=single_layer,
                    crossings=hits,
                    hem_at_waist=hem_at_waist,
                )
                report["review"] = review
                for option in review.get("manual_trials", []):
                    evaluated = _trial(
                        analysis, template, measurements, {**style, **option["parameters"]}
                    )
                    if "preview" not in evaluated:
                        option["parameters"] = {}
                        option["invalid_reason"] = evaluated["reason"]
                    else:
                        option["preview"] = evaluated["preview"]
                balance = review.get("balance") or {}
                if balance.get("body_patch") or balance.get("parameter_patch"):
                    test = _trial(
                        analysis,
                        template,
                        {**measurements, **balance.get("body_patch", {})},
                        {**style, **balance.get("parameter_patch", {})},
                    )
                    if "preview" not in test:
                        balance["blockers"].append(test["reason"])
                        balance["parameter_patch"] = {}
                        balance["body_patch"] = {}
                    report["balance_trial"] = test
                if review["can_adjust"]:
                    trial = _trial(
                        analysis,
                        template,
                        measurements,
                        {**style, **review["suggested_parameters"]},
                    )
                    if "preview" not in trial or not parameters:
                        review["can_adjust"] = False
                        review["blockers"].append(
                            trial.get("reason", "Supply existing parameters.")
                        )
                        review["suggested_parameters"] = {}
                    else:
                        report["trial"] = trial
                digest = hashlib.sha256()
                for point in points:
                    digest.update(struct.pack("<fff", *point))
                report.update(
                    _compare(
                        review,
                        analysis,
                        template,
                        exclude,
                        target_gap_mm,
                        hits,
                        settled,
                        single_layer,
                        baseline,
                        digest.hexdigest(),
                    )
                )
                signals.append("dart_review")
            current()
            if knowledge:
                report.update(knowledge.hints(signals=signals))
            return ok_result(report)
        except BridgeRPCError as exc:
            return error_result(exc)
        except (ValueError, OverflowError, OSError) as exc:
            return error_result(BridgeRPCError("GEOMETRY_INVALID", str(exc)))
