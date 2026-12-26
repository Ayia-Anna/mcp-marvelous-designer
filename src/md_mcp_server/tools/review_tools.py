"""Four-view drape inspection and bounded, checkpointed settling trial."""

import shutil
import uuid
from functools import partial
from typing import Literal

import anyio
from mcp.types import CallToolResult
from PIL import Image

from ..protocol import BridgeRPCError
from ..vision.drape import assess, compare, settling_improved
from ..vision.visibility import VisibilityGoal, reseat_targets
from .common import ensure_operation_id, error_result, json_text, multi_image_and_text_result
from .vision_tools import _capture_slices, _render_capture


def _observe(client, config, instance, revision):
    capture = uuid.uuid4().hex
    # The bridge derives the same directory from capture_id.
    folder = config.runtime_dir(instance) / f"capture_{capture}"
    folder.mkdir()
    try:
        raw = _capture_slices(client, instance, capture, False, True, None)
        if raw["revision"] != revision:
            raise BridgeRPCError("STALE_TARGET", "Scene changed before inspection.")
        frames = {}
        result = _render_capture(raw, folder, 800, frames=frames)
        return frames, assess(frames), result.content[0].data
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def register_review_tool(mcp, client, config, simulate, knowledge=None):
    @mcp.tool(
        name="md_review_drape",
        description=(
            "Check four views for unreliable framing and possible detached geometry. "
            "By default only switches and restores camera views. auto_correct requires expected_revision, checkpoints the whole "
            "scene and tries two equal settling intervals. Restores on insufficient improvement. "
            "visibility optionally checks a contrast patch in normalized foreground coordinates. "
            "For a missed target, auto_correct re-seats only the specified patterns on existing anchors before simulating. "
            "To repair initial clipping BEFORE simulation, provide all first_layer_patterns and a visibility goal naming panels to move outward. "
            "Only before any piece has settled. Confirmed placements apply only to settling intervals. Resets the entire arrangement, up to 3 trials, without simulating. "
            "Does not verify fit, collisions or folds. Inspect returned images."
        ),
    )
    async def review(
        auto_correct: bool = False,
        expected_revision: str | None = None,
        interval_steps: int = 15,
        visibility: VisibilityGoal | None = None,
        first_layer_patterns: list[str] | None = None,
        clearance_step: int = 20,
        confirmed_placements: dict[str, Literal["manual", "supported", "attached", "wrapped"]]
        | None = None,
        operation_id: str | None = None,
        instance_id: str | None = None,
    ) -> CallToolResult:
        op = ensure_operation_id(operation_id, "review")
        checkpoint = None
        images = []
        report = dict(
            operation_id=op,
            interval_steps=interval_steps,
            observations=[],
            intervals=[],
            manual_review_required=True,
        )

        if visibility:
            report["visibility_goal"] = visibility.model_dump(mode="json")

        async def rpc(method, params, write=False):
            return await anyio.to_thread.run_sync(
                partial(client.call, method, params, instance_id=instance_id, is_mutating=write)
            )

        async def observe():
            frames, metrics, png = await anyio.to_thread.run_sync(
                _observe, client, config, instance_id, rev
            )
            if visibility:
                metrics["visibility"] = visibility.measure(frames, metrics)
            report["observations"].append(dict(revision=rev, **metrics))
            images.append(png)
            return frames, metrics

        def finish(action):
            if knowledge:
                signals = set()
                for obs in report["observations"]:
                    signals.update(obs.get("warnings", []))
                    signals.add(obs.get("visibility", {}).get("status", ""))
                for interval in report["intervals"]:
                    signals.update(interval["risks"])
                signals.update(report.get("overall", {}).get("risks", []))
                report.update(knowledge.hints(signals=signals))
            return multi_image_and_text_result(
                images,
                dict(
                    **report,
                    action=action,
                    instance_id=instance_id,
                    checkpoint_id=checkpoint,
                    revision=rev,
                ),
            )

        async def rollback():
            restored = await rpc(
                "checkpoint.restore",
                dict(
                    expected_revision=rev,
                    checkpoint_id=checkpoint,
                    operation_id=op + "_restore",
                    save_escape_copy=True,
                ),
                True,
            )
            report["escape_checkpoint"] = restored.get("escape_checkpoint")
            report["readback_counts"] = restored["readback_counts"]
            return restored["revision"]

        async def restore_and_check():
            nonlocal rev
            rev = await rollback()
            await observe()
            report["restored_frame_index"] = len(images) - 1
            report["working_copy_active"] = True
            report["save_notice"] = (
                "Restored into a working copy. Use Save As outside the runtime directory to keep changes."
            )
            return finish("restored")

        try:
            if (
                auto_correct
                and confirmed_placements
                and (
                    first_layer_patterns is not None
                    or (visibility and set(visibility.patterns or []) & confirmed_placements.keys())
                )
            ):
                raise BridgeRPCError(
                    "INVALID_PARAMETERS", "Do not reset or re-seat confirmed manual placements."
                )
            if first_layer_patterns is not None and (
                not visibility or not 1 <= clearance_step <= 40
            ):
                raise BridgeRPCError(
                    "INVALID_PARAMETERS",
                    "Initial clearance requires visibility and a native step of 1..40.",
                )
            if auto_correct and (not expected_revision or not 2 <= interval_steps <= 50):
                raise BridgeRPCError(
                    "INVALID_PARAMETERS", "Supply expected_revision and 2–50 steps."
                )
            instance_id = (
                await anyio.to_thread.run_sync(client.resolve_instance, instance_id)
            ).instance_id
            scene = await rpc("scene.get_summary", {})
            rev = scene["revision"]
            if expected_revision is not None and expected_revision != rev:
                raise BridgeRPCError("STALE_TARGET", "Refresh scene summary before reviewing.")
            first, a = await observe()
            if not auto_correct:
                return finish("inspected")
            if not scene["pattern_count"] or scene["avatar_count"] != 1:
                report["skip_reason"] = "requires_patterns_and_one_avatar"
                return finish("skipped_unsafe")
            if a["warnings"]:
                report["skip_reason"] = "unreliable_or_detached_foreground"
                return finish("skipped_unsafe")
            if visibility:
                if a["visibility"]["status"] != "below_target" or not visibility.patterns:
                    report["skip_reason"] = "no_actionable_visibility_target"
                    return finish("inspected")
                assignments = reseat_targets(scene, visibility.patterns)
                rig = await rpc("arrangement.list", {})
                if rig["revision"] != rev:
                    raise BridgeRPCError("STALE_TARGET", "Rig changed before re-seating.")
                names = [
                    p.get("ArrangementName") if isinstance(p, dict) else p
                    for p in rig["arrangement_points"]
                ]
                if any(names.count(t["arrangement_name"]) != 1 for t in assignments):
                    raise BridgeRPCError("INVALID_PARAMETERS", "Missing or ambiguous anchor.")
                if first_layer_patterns is not None:
                    actual = [p["name"] for p in scene["patterns"]]
                    if (
                        not actual
                        or sorted(actual) != sorted(first_layer_patterns)
                        or len(set(actual)) != len(actual)
                        or len(actual) != scene["pattern_count"]
                    ):
                        raise BridgeRPCError(
                            "INVALID_PARAMETERS", "Refusing global reset with other pieces present."
                        )
                    anchors = {p["name"]: p["arrangement"] for p in scene["patterns"]}
                    try:
                        for t in assignments:
                            t["position_offset"] = [
                                int(anchors[t["pattern_name"]]["ArrangementOffset" + axis])
                                for axis in "XYZ"
                            ]
                    except (KeyError, ValueError, TypeError) as exc:
                        raise BridgeRPCError(
                            "INVALID_PARAMETERS", "No readable XYZ offsets."
                        ) from exc
                saved = await rpc(
                    "checkpoint.create",
                    dict(
                        label="pre_visibility_trial",
                        expected_revision=rev,
                        operation_id=op + "_save",
                    ),
                    True,
                )
                checkpoint = saved["checkpoint"]["checkpoint_id"]
                if not checkpoint or saved["checkpoint"]["source_revision"] != rev:
                    raise BridgeRPCError("STALE_TARGET", "Checkpoint source changed.")
                rev = saved["revision"]
                report["working_copy_active"] = saved["checkpoint"]["project_path_changed"]
                if report["working_copy_active"]:
                    report["save_notice"] = (
                        "Use Save As outside the runtime directory to keep changes."
                    )
                if first_layer_patterns is not None:
                    report["clearance_trials"] = []
                    for step in range(3):
                        if any(t["position_offset"][2] + clearance_step > 100 for t in assignments):
                            break
                        for t in assignments:
                            t["position_offset"][2] += clearance_step
                        placed = await rpc(
                            "arrangement.set",
                            dict(
                                assignments=assignments,
                                expected_revision=rev,
                                operation_id=f"{op}_move_{step}",
                            ),
                            True,
                        )
                        rev = placed["revision"]
                        reset = await rpc(
                            "arrangement.reset",
                            dict(
                                mode="reset",
                                create_checkpoint=False,
                                expected_revision=rev,
                                operation_id=f"{op}_reset_{step}",
                            ),
                            True,
                        )
                        rev = reset["revision"]
                        check = await rpc("scene.get_summary", {})
                        if check["revision"] != rev:
                            raise BridgeRPCError(
                                "STALE_TARGET", "Scene changed during clearance check."
                            )
                        observed = {
                            p["name"]: (p.get("arrangement") or {}) for p in check["patterns"]
                        }
                        confirmed = all(
                            str(observed.get(t["pattern_name"], {}).get("ArrangementOffsetZ"))
                            == str(t["position_offset"][2])
                            for t in assignments
                        )
                        report["clearance_trials"].append(
                            dict(
                                readback=confirmed,
                                offsets={
                                    t["pattern_name"]: t["position_offset"][2] for t in assignments
                                },
                            )
                        )
                        try:
                            _, stats = await observe()
                        except (
                            BridgeRPCError,
                            ValueError,
                            OSError,
                            Image.DecompressionBombError,
                        ) as exc:
                            if isinstance(exc, BridgeRPCError) and exc.error_type == "STALE_TARGET":
                                raise
                            return await restore_and_check()
                        if (
                            not confirmed
                            or stats["warnings"]
                            or stats["visibility"]["status"] == "unobservable"
                        ):
                            break
                        if (
                            stats["visibility"]["status"] == "visible"
                            and stats["visibility"]["coverage"] > a["visibility"]["coverage"]
                        ):
                            return finish("clearance_adjusted")
                    return await restore_and_check()
                placed = await rpc(
                    "arrangement.set",
                    dict(
                        assignments=assignments, expected_revision=rev, operation_id=op + "_reseat"
                    ),
                    True,
                )
                rev = placed["revision"]
                report["reseated"] = assignments
                if len(placed["assigned_patterns"]) != len(assignments):
                    return await restore_and_check()
            initial = first, a
            for i in range(2):
                result = await simulate(
                    **(
                        {"confirmed_placements": confirmed_placements}
                        if confirmed_placements is not None
                        else {}
                    ),
                    expected_revision=rev,
                    steps=interval_steps,
                    chunk_size=min(5, interval_steps),
                    create_checkpoint=i == 0 and not visibility,
                    operation_id=f"{op}_settle_{i}",
                    instance_id=instance_id,
                )
                if result.is_error or not result.structured_content:
                    # Timeout/cancellation can leave a running host job. Never race it with restore.
                    if checkpoint:
                        result.content.append(
                            json_text(
                                dict(
                                    checkpoint_id=checkpoint,
                                    suggestion="Verify job status and current revision before restoring.",
                                )
                            )
                        )
                    return result
                data = result.structured_content
                rev = data["revision"]
                if i == 0 and not visibility:
                    checkpoint = data["checkpoint_id"]
                    report["working_copy_active"] = data.get("working_copy_active", False)
                    if data.get("save_notice"):
                        report["save_notice"] = data["save_notice"]
                if not checkpoint or not rev:
                    raise BridgeRPCError(
                        "OUTCOME_UNKNOWN", "Missing simulation checkpoint or revision."
                    )
                try:
                    second, b = await observe()
                except (BridgeRPCError, ValueError, OSError, Image.DecompressionBombError) as exc:
                    if isinstance(exc, BridgeRPCError) and exc.error_type == "STALE_TARGET":
                        raise
                    report["capture_error"] = str(exc)
                    return await restore_and_check()
                change = compare(first, second, a, b)
                report["intervals"].append(change)
                if change["risks"]:
                    break
                if i == 1:
                    total = compare(initial[0], second, initial[1], b)
                    report["overall"] = total
                    if visibility:
                        start = initial[1]["visibility"]
                        end = b["visibility"]
                        if (
                            not total["risks"]
                            and end["status"] == "visible"
                            and end["coverage"] >= start["coverage"] + 0.1
                            and change["median_motion"] <= 0.12
                        ):
                            return finish("kept_reseat")
                    elif not total["risks"] and settling_improved(*report["intervals"]):
                        return finish("kept_settling")
                first, a = second, b
            return await restore_and_check()
        except BridgeRPCError as exc:
            if checkpoint:
                exc.data["review_checkpoint_id"] = checkpoint
            return error_result(exc)
        except (ValueError, OSError, Image.DecompressionBombError) as exc:
            return error_result(
                BridgeRPCError(
                    "PREVIEW_UNAVAILABLE", str(exc), data={"review_checkpoint_id": checkpoint}
                )
            )
