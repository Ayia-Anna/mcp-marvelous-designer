"""Validated stage planning and host-side incremental simulation."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from .checkpoint_ring import CheckpointRecord
from .errors import (
    ERR_ARRANGEMENT_REQUIRED,
    ERR_GEOMETRY_INVALID,
    ERR_PATTERN_NOT_FOUND,
    ERR_SIMULATION_ABORTED,
    ERR_STALE_TARGET,
    ERR_UNSUPPORTED_CAPABILITY,
    BridgeMethodError,
)
from .operations import ChunkedJob, OperationRecord


def validate_stages(params: dict[str, Any], p_api: Any, u_api: Any) -> list[dict[str, Any]]:
    raw = params.get("stages")
    if raw is None:
        raw = [
            {
                "steps": params.get("steps", 100),
                **{
                    key: params.get(key)
                    for key in ("quality", "particle_distance_mm", "layer_collision")
                },
            }
        ]
    if not isinstance(raw, list) or not raw or len(raw) > 500:
        raise BridgeMethodError(ERR_GEOMETRY_INVALID, "Expected 1..500 simulation stages.")
    for stage in raw:
        if (
            not isinstance(stage, dict)
            or type(stage.get("steps")) is not int
            or not 1 <= stage["steps"] <= 500
        ):
            raise BridgeMethodError(
                ERR_GEOMETRY_INVALID, "Stage steps must be an integer in [1,500]."
            )
        pd = stage.get("particle_distance_mm")
        if pd is not None and (
            type(pd) not in (float, int) or not 1 <= pd <= 200 or not math.isfinite(pd)
        ):
            raise BridgeMethodError(
                ERR_GEOMETRY_INVALID, "Stage particle distance must be in [1,200] mm."
            )
        quality = stage.get("quality")
        if quality is not None and (type(quality) is not int or quality not in range(4)):
            raise BridgeMethodError(ERR_GEOMETRY_INVALID, "Stage quality must be 0, 1, 2 or 3.")
        collision = stage.get("layer_collision")
        if collision is not None and type(collision) is not bool:
            raise BridgeMethodError(ERR_GEOMETRY_INVALID, "layer_collision must be boolean.")
        for value, api, name in (
            (pd, p_api, "SetParticleDistanceOfPattern"),
            (quality, u_api, "SetSimulationQuality"),
            (collision, u_api, "SetSimulationLayerBasedCollisionDetection"),
        ):
            if value is not None and not callable(getattr(api, name, None)):
                raise BridgeMethodError(
                    ERR_UNSUPPORTED_CAPABILITY, f"Required host method {name} unavailable."
                )
    return raw


class SimulationHandlersMixin:
    def _handle_sim_drape(self, params: dict[str, Any]) -> dict[str, Any]:
        u_api = self.host.get("utility_api")
        p_api = self.host.get("pattern_api")
        sim_fn = getattr(u_api, "Simulate", None) if u_api is not None else None
        if not callable(sim_fn):
            raise BridgeMethodError(
                ERR_UNSUPPORTED_CAPABILITY, "utility_api.Simulate is unavailable."
            )

        op_id = str(params.get("operation_id") or "").strip()
        if not op_id:
            raise BridgeMethodError(
                ERR_GEOMETRY_INVALID, "sim.drape requires a non-empty operation_id."
            )

        stages = validate_stages(params, p_api, u_api)
        total_steps = sum(int(s["steps"]) for s in stages)
        if total_steps > 500:
            raise BridgeMethodError(
                ERR_GEOMETRY_INVALID,
                f"Total simulation steps ({total_steps}) across stages exceeds 500-step safety cap.",
            )
        chunk_size = max(1, min(100, int(params.get("chunk_size", 20))))

        if self.operations.active_operation_id() != op_id:
            self._guard_not_busy()
        rec, is_dup = self.operations.register_or_get(
            op_id, "sim.drape", params, total_steps=total_steps
        )
        if is_dup:
            return rec.to_status_dict()

        try:
            avatars = self._collect_avatars_snapshot()
            patterns = self._collect_patterns_snapshot()
            fabrics = self._collect_fabrics_snapshot(patterns)
            seams = self._collect_seamlines_snapshot()
            cur_rev = self.compute_composite_revision(
                avatars=avatars, patterns=patterns, fabrics=fabrics, seamlines=seams
            )
            self._verify_expected_revision(params, current_revision=cur_rev, required=True)
            if not patterns:
                raise BridgeMethodError(
                    ERR_PATTERN_NOT_FOUND, "Cannot simulate an empty scene with 0 patterns."
                )

            # A confirmation attests to a checked 3D placement for this call only.
            confirmed = params.get("confirmed_placements", {})
            flat = bool(params.get("allow_unarranged_flat_sim", False))
            scene_names = Counter(p["name"] for p in patterns)
            if (
                not isinstance(confirmed, dict)
                or (confirmed and flat)
                or any(
                    not isinstance(name, str)
                    or not name.strip()
                    or scene_names[name] != 1
                    or mode not in ("manual", "supported", "attached", "wrapped")
                    for name, mode in confirmed.items()
                )
            ):
                raise BridgeMethodError(
                    ERR_ARRANGEMENT_REQUIRED,
                    "Confirm unique scene pattern names with manual, supported, attached or wrapped. Do not combine with flat simulation.",
                )
            if avatars and not flat and len(confirmed) < len(patterns):

                def point_name(item):
                    if isinstance(item, dict):
                        item = item.get("ArrangementName") or item.get("name") or item.get("Name")
                    return item if isinstance(item, str) and item.strip() else None

                list_points = getattr(p_api, "GetArrangementList", None)
                points = list_points() if callable(list_points) else []
                names = {point_name(p) for p in points} if isinstance(points, list) else set()
                names.discard(None)
                missing = [
                    p["name"]
                    for p in patterns
                    if p["name"] not in confirmed and point_name(p.get("arrangement")) not in names
                ]
                if missing:
                    raise BridgeMethodError(
                        ERR_ARRANGEMENT_REQUIRED,
                        f"Missing arrangement or checked 3D placement for {missing[:12]}.",
                        suggestion="Bind real points or inspect and confirm each manually placed piece via confirmed_placements.",
                    )

            chk_rec: CheckpointRecord | None = None
            if bool(params.get("create_checkpoint", True)):
                chk_rec = self.checkpoints.create_checkpoint(
                    label="pre_simulate_drape",
                    source_revision=cur_rev,
                    snapshot_counts=self._snapshot_counts(
                        avatars=avatars, patterns=patterns, fabrics=fabrics, seamlines=seams
                    ),
                )
            project = self._collect_project_meta()
        except BridgeMethodError as b_err:
            rec.status = "failed"
            rec.error = {
                "code": b_err.code,
                "error_type": b_err.error_type,
                "message": b_err.message,
            }
            raise

        except Exception as exc:
            rec.status = "failed"
            rec.error = {"error_type": "HOST_EXECUTION_ERROR", "message": str(exc)}
            raise

        # Mutable closure state for progressive multi-tick execution
        state = {
            "stage_idx": 0,
            "stage_done": 0,
            "stage_initialized": False,
            "touched": False,
        }

        stage_readbacks = []

        def _read_stage_mode(stage: dict[str, Any]) -> None:
            getter = getattr(u_api, "GetSimulationQuality", None)
            if not callable(getter):
                return
            quality, mode = getter()
            requested = stage.get("quality")
            stage_readbacks.append(
                {
                    "stage": state["stage_idx"] + 1,
                    "requested_quality": requested,
                    "host_quality": quality,
                    "host_mode": mode,
                }
            )
            if requested is not None and mode != int(requested == 3):
                raise RuntimeError(
                    f"Simulation mode mismatch: requested quality {requested}, got host quality {quality}, mode {mode}."
                )

        def _apply_stage_settings(stage: dict[str, Any]) -> None:
            if stage.get("particle_distance_mm") is not None:
                for p in patterns:
                    if (
                        p_api.SetParticleDistanceOfPattern(
                            p["index"], float(stage["particle_distance_mm"])
                        )
                        is False
                    ):
                        raise RuntimeError("Host rejected particle distance.")
            if stage.get("layer_collision") is not None:
                if (
                    u_api.SetSimulationLayerBasedCollisionDetection(stage["layer_collision"])
                    is False
                ):
                    raise RuntimeError("Host rejected layer collision.")
            if stage.get("quality") is not None:
                quality = stage["quality"]
                if u_api.SetSimulationQuality(quality, 1 if quality == 3 else 0) is False:
                    raise RuntimeError("Host rejected simulation quality.")

        def _step_fn(r: OperationRecord) -> bool:
            idx = state["stage_idx"]
            if idx >= len(stages):
                return False
            current = self._collect_project_meta()
            if (
                any(current[k] != project[k] for k in ("project_path", "project_name"))
                or self._get_pattern_count(p_api) != len(patterns)
                or any(p_api.GetPatternPieceName(p["index"]) != p["name"] for p in patterns)
            ):
                r.status = "failed"
                r.error = {
                    "code": ERR_STALE_TARGET[0],
                    "error_type": ERR_STALE_TARGET[1],
                    "message": "Project or pattern list changed during simulation.",
                }
                return False
            state["touched"] = True
            st = stages[idx]
            if not state["stage_initialized"]:
                _apply_stage_settings(st)
                _read_stage_mode(st)
                state["stage_initialized"] = True

            rem = int(st["steps"]) - state["stage_done"]
            run_n = min(chunk_size, rem)
            ok = sim_fn(run_n)
            if ok is False:
                r.status = "failed"
                r.error = {
                    "code": ERR_SIMULATION_ABORTED[0],
                    "error_type": "SIMULATION_FAILED",
                    "message": f"utility_api.Simulate({run_n}) returned False at step {r.completed_steps}.",
                }
                return False

            r.completed_steps += run_n
            state["stage_done"] += run_n
            if state["stage_done"] >= int(st["steps"]):
                state["stage_idx"] += 1
                state["stage_done"] = 0
                state["stage_initialized"] = False

            return state["stage_idx"] < len(stages)

        def _finalize_fn(r: OperationRecord) -> dict[str, Any]:
            if state["touched"]:
                self.write_seq += 1
            if r.status == "succeeded" and r.completed_steps == total_steps:
                self.capabilities.mark_verified(
                    "simulation_chunked",
                    f"Executed {r.completed_steps} progressive simulation steps.",
                )
            refresh_fn = getattr(u_api, "Refresh3DWindow", None)
            if callable(refresh_fn):
                try:
                    refresh_fn()
                except Exception:
                    pass
            try:
                post_rev = self.compute_composite_revision()
            except Exception as exc:
                post_rev = None
                if r.error is None:
                    r.status = "failed"
                    r.error = {"error_type": "FINALIZE_ERROR", "message": str(exc)}
                else:
                    r.error["finalize_error"] = str(exc)
            return {
                "instance_id": self.instance_id,
                "operation_id": r.operation_id,
                **self.checkpoints.working_copy_notice(),
                "final_status": r.status,
                "completed_steps": r.completed_steps,
                "total_steps": r.total_steps,
                "stage_readbacks": stage_readbacks,
                "stages_completed": state["stage_idx"],
                "total_stages": len(stages),
                "checkpoint_id": chk_rec.checkpoint_id if chk_rec else None,
                "cancel_reason": r.cancel_reason,
                "revision": post_rev,
            }

        self.operations.enqueue_chunked_job(
            ChunkedJob(record=rec, step_fn=_step_fn, finalize_fn=_finalize_fn)
        )
        return {
            "instance_id": self.instance_id,
            "operation_id": rec.operation_id,
            "status": rec.status,
            "completed_steps": rec.completed_steps,
            "total_steps": rec.total_steps,
            **self.checkpoints.working_copy_notice(),
            "chunk_size": chunk_size,
            "checkpoint_id": chk_rec.checkpoint_id if chk_rec else None,
        }
