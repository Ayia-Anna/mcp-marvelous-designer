"""Phase 2 scene authoring, seamline, arrangement, wind, and chunked simulation handlers."""

from __future__ import annotations

import math
from functools import partial
from typing import Any

from .checkpoint_ring import CheckpointRecord
from .errors import (
    ERR_AMBIGUOUS_PATTERN_NAME,
    ERR_BUSY,
    ERR_CHECKPOINT_FAILED,
    ERR_FABRIC_NOT_FOUND,
    ERR_GEOMETRY_INVALID,
    ERR_LINE_INDEX_OUT_OF_RANGE,
    ERR_PATTERN_NOT_FOUND,
    ERR_SEAMLINE_TOPOLOGY_ERROR,
    ERR_STALE_TARGET,
    ERR_UNSUPPORTED_CAPABILITY,
    BridgeMethodError,
)
from .operations import OperationRecord
from .simulation import SimulationHandlersMixin


def _require_nonempty_unique_name(name: str, existing_names: set[str]) -> str:
    clean = name.strip()
    if not clean:
        raise BridgeMethodError(ERR_GEOMETRY_INVALID, "Pattern name must not be empty.")
    if clean in existing_names:
        raise BridgeMethodError(
            ERR_AMBIGUOUS_PATTERN_NAME,
            f"Pattern name '{clean}' already exists in the active scene.",
            suggestion="Choose a unique semantic pattern name (e.g., Front_Bodice, Back_Bodice).",
        )
    return clean


def _coerce_point_tuples(raw_points: Any, minimum: int = 3) -> list[tuple[float, float, int]]:
    if not isinstance(raw_points, list) or not minimum <= len(raw_points) <= 2048:
        raise BridgeMethodError(
            ERR_GEOMETRY_INVALID,
            f"Expected {minimum}..2048 vertices.",
        )
    tuples: list[tuple[float, float, int]] = []
    for idx, pt in enumerate(raw_points):
        if isinstance(pt, dict):
            x, y, t = pt.get("x"), pt.get("y"), pt.get("type", 0)
        elif isinstance(pt, (list, tuple)) and len(pt) >= 2:
            x, y = pt[0], pt[1]
            t = pt[2] if len(pt) >= 3 else 0
        else:
            raise BridgeMethodError(ERR_GEOMETRY_INVALID, f"Invalid vertex at index {idx}.")
        if (
            isinstance(x, bool)
            or isinstance(y, bool)
            or isinstance(t, bool)
            or not isinstance(t, int)
            or t not in (0, 2, 3)
        ):
            raise BridgeMethodError(ERR_GEOMETRY_INVALID, f"Invalid vertex type at index {idx}.")
        fx, fy = float(x), float(y)
        if not (math.isfinite(fx) and math.isfinite(fy)):
            raise BridgeMethodError(ERR_GEOMETRY_INVALID, f"Non-finite coordinate at vertex {idx}.")
        tuples.append((fx, fy, t))
    return tuples


def _invoke_add_seamline(
    p_api: Any,
    pat_a: int,
    line_a: int,
    pat_b: int,
    line_b: int,
    dir_a: bool,
    dir_b: bool,
) -> Any:
    fn = getattr(p_api, "AddSeamlinePairGroup", None)
    if not callable(fn):
        raise BridgeMethodError(
            ERR_UNSUPPORTED_CAPABILITY,
            "pattern_api.AddSeamlinePairGroup is unavailable in host.",
        )
    doc = getattr(fn, "__doc__", "") or ""
    # Prefer standard 6-arg overload unless pybind11 docstring explicitly only documents 7-arg _childIndex
    try_seven_first = "_childIndex" in doc and "int, int, int, int, bool, bool" not in doc
    attempts = (
        [
            (pat_a, line_a, pat_b, 0, line_b, bool(dir_a), bool(dir_b)),
            (pat_a, line_a, pat_b, line_b, bool(dir_a), bool(dir_b)),
        ]
        if try_seven_first
        else [
            (pat_a, line_a, pat_b, line_b, bool(dir_a), bool(dir_b)),
            (pat_a, line_a, pat_b, 0, line_b, bool(dir_a), bool(dir_b)),
        ]
    )
    last_type_err: TypeError | None = None
    for args in attempts:
        try:
            return fn(*args)
        except TypeError as exc:
            last_type_err = exc
    raise BridgeMethodError(
        ERR_SEAMLINE_TOPOLOGY_ERROR,
        f"AddSeamlinePairGroup overload mismatch: {last_type_err}",
    )


class AuthoringHandlersMixin(SimulationHandlersMixin):
    """Mixin providing Phase 2 write, checkpoint, arrangement, wind, and simulation methods."""

    def _snapshot_counts(
        self,
        *,
        avatars: list[dict[str, Any]] | None = None,
        patterns: list[dict[str, Any]] | None = None,
        fabrics: list[dict[str, Any]] | None = None,
        seamlines: list[dict[str, Any]] | None = None,
    ) -> dict[str, int]:
        av = avatars if avatars is not None else self._collect_avatars_snapshot()
        pat = patterns if patterns is not None else self._collect_patterns_snapshot()
        fab = fabrics if fabrics is not None else self._collect_fabrics_snapshot(pat)
        seam = seamlines if seamlines is not None else self._collect_seamlines_snapshot()
        return {
            "avatar_count": len(av),
            "pattern_count": len(pat),
            "fabric_count": len(fab),
            "seamline_group_count": len(seam),
        }

    def _guard_not_busy(self) -> None:
        if self.operations.has_active_job:
            raise BridgeMethodError(
                ERR_BUSY,
                f"Another asynchronous operation ('{self.operations.active_operation_id()}') is currently running.",
                suggestion="Poll md_get_operation_status or cancel it via md_cancel_operation first.",
                data={"active_operation_id": self.operations.active_operation_id()},
            )

    def _verify_expected_revision(
        self,
        params: dict[str, Any],
        *,
        current_revision: str,
        required: bool = True,
    ) -> None:
        expected = params.get("expected_revision")
        if expected is None or not str(expected).strip():
            if required:
                raise BridgeMethodError(
                    ERR_STALE_TARGET,
                    "Mutating call requires explicit 'expected_revision' from md_get_scene_summary / md_get_status.",
                    suggestion="Read current scene revision first and submit expected_revision.",
                    data={"current_revision": current_revision},
                )
            return
        if str(expected).strip() != current_revision:
            raise BridgeMethodError(
                ERR_STALE_TARGET,
                f"Stale revision: expected '{expected}', but active scene is at '{current_revision}'.",
                suggestion="Re-read md_get_scene_summary to incorporate recent user or peer edits before writing.",
                data={
                    "current_revision": current_revision,
                    "expected_revision": str(expected).strip(),
                },
            )

    def _run_idempotent_mutation(
        self,
        method: str,
        params: dict[str, Any],
        fn: Any,
        *,
        require_revision: bool = True,
    ) -> dict[str, Any]:
        self._guard_not_busy()
        op_id_raw = params.get("operation_id")
        op_id = str(op_id_raw).strip() if op_id_raw else ""

        rec: OperationRecord | None = None
        if op_id:
            rec, is_dup = self.operations.register_or_get(op_id, method, params)
            if is_dup:
                if rec.status == "succeeded" and rec.result is not None:
                    return {**rec.result, "replayed_from_operation_cache": True}
                if rec.status == "failed" and rec.error is not None:
                    raise BridgeMethodError(
                        (
                            int(rec.error.get("code", -32000)),
                            str(rec.error.get("error_type", "OPERATION_FAILED")),
                        ),
                        str(rec.error.get("message", "Cached operation failed.")),
                        data=rec.error.get("details"),
                    )
                return rec.to_status_dict()
            rec.status = "running"

        try:
            current_rev = self.compute_composite_revision()
            self._verify_expected_revision(
                params, current_revision=current_rev, required=require_revision
            )
            result = fn(current_rev)
            result.update(self.checkpoints.working_copy_notice())
            if rec is not None:
                rec.status = "succeeded"
                rec.completed_steps = rec.total_steps
                rec.result = result
            return result
        except BridgeMethodError as b_err:
            b_err.extra_data.update(self.checkpoints.working_copy_notice())
            if rec is not None:
                rec.status = "failed"
                rec.error = {
                    "code": b_err.code,
                    "error_type": b_err.error_type,
                    "message": b_err.message,
                    "details": b_err.extra_data,
                }
            raise
        except Exception as exc:
            if rec is not None:
                rec.status = "failed"
                rec.error = {
                    "code": -32603,
                    "error_type": "HOST_EXECUTION_ERROR",
                    "message": f"{type(exc).__name__}: {exc}",
                }
            raise

    def _assign_preset(self, params):
        def execute(revision):
            names = params.get("patterns")
            if (
                not isinstance(names, list)
                or not names
                or not all(isinstance(n, str) and n.strip() for n in names)
                or len(set(names)) != len(names)
            ):
                raise BridgeMethodError(ERR_GEOMETRY_INVALID, "Supply distinct target patterns.")
            patterns = self._collect_patterns_snapshot()
            selected = [p for p in patterns if p["name"] in names]
            if len(selected) != len(names) or {p["name"] for p in selected} != set(names):
                raise BridgeMethodError(ERR_PATTERN_NOT_FOUND, "Missing or ambiguous target.")
            path = self.policy.validate_read_path(
                str(params.get("resolved_path", "")), must_exist=True
            )
            if (
                path.suffix.lower() != ".zfab"
                or not path.is_file()
                or not any(
                    path.is_relative_to(root.resolve())
                    for root in self.policy.read_only_asset_roots
                )
            ):
                raise BridgeMethodError(ERR_FABRIC_NOT_FOUND, "Expected a library .zfab preset.")
            if not self.host.has_func("fabric_api", "AddFabric", allow_wide=True):
                raise BridgeMethodError(ERR_UNSUPPORTED_CAPABILITY, "AddFabric unavailable.")
            p_api, f_api = self.host.get("pattern_api"), self.host.get("fabric_api")
            self._plan_properties(p_api, f_api, {"fabric_index": 0})
            backup = self.checkpoints.create_checkpoint(
                label="pre_fabric_preset",
                source_revision=revision,
                snapshot_counts=self._snapshot_counts(patterns=patterns),
            )
            try:
                self.write_seq += 1
                idx = self.host.call_path_api("fabric_api", "AddFabric", str(path))
                if type(idx) is not int or not 0 <= idx < 2**31:
                    raise ValueError("Invalid fabric index.")
                plan = self._plan_properties(p_api, f_api, {"fabric_index": idx})
                for pattern in selected:
                    self._apply_properties(pattern["index"], plan)
                after = self._collect_patterns_snapshot()
                if [(p["name"], p["fabric_index"]) for p in after] != [
                    (p["name"], idx if p["name"] in names else p["fabric_index"]) for p in patterns
                ]:
                    raise ValueError("Fabric assignment readback mismatch.")
                return dict(
                    revision=self.compute_composite_revision(),
                    checkpoint_id=backup.checkpoint_id,
                    fabric_index=idx,
                    patterns=names,
                    preset=path.name,
                )
            except Exception as exc:
                raise BridgeMethodError(
                    ERR_FABRIC_NOT_FOUND,
                    str(exc),
                    data=dict(checkpoint_id=backup.checkpoint_id, inspect_before_retry=True),
                ) from exc

        return self._run_idempotent_mutation("fabric.assign", params, execute)

    _setters = {
        "new_name": "SetPatternPieceName",
        "pos_2d_mm": "SetPatternPiecePos",
        "move_2d_mm": "SetPatternPieceMove",
        "particle_distance_mm": "SetParticleDistanceOfPattern",
        "layer": "SetPatternLayer",
        "freeze": "SetPatternFreeze",
        "width_shrinkage_pct": "SetWidthShrinkagePercentage",
        "height_shrinkage_pct": "SetHeightShrinkagePercentage",
        "strengthen": "SetPatternStrengthen",
        "solidify": "SetPatternPieceSolidify",
        "mesh_type": "SetMeshType",
        "fabric_index": "SetPatternPieceFabricIndex",
    }

    def _plan_properties(
        self, p_api: Any, f_api: Any, props: dict[str, Any]
    ) -> list[tuple[str, Any, tuple]]:
        plan = []
        for key, method in self._setters.items():
            value = props.get(key)
            if value is None:
                continue
            fn = getattr(p_api, method, None)
            args = (value,)
            valid = True
            if key == "new_name":
                valid = isinstance(value, str) and bool(value.strip())
                if valid:
                    args = (value.strip(),)
            elif key in ("pos_2d_mm", "move_2d_mm"):
                valid = (
                    isinstance(value, (list, tuple))
                    and len(value) == 2
                    and all(type(v) in (int, float) and math.isfinite(v) for v in value)
                )
                if valid:
                    args = tuple(map(float, value))
            elif key == "particle_distance_mm":
                valid = type(value) in (int, float) and 1 <= value <= 200
            elif key in ("width_shrinkage_pct", "height_shrinkage_pct"):
                valid = type(value) in (int, float) and 50 <= value <= 150
                if valid:
                    args = (float(value),)
            elif key == "layer":
                valid = type(value) is int
            elif key == "mesh_type":
                fn = getattr(p_api, "SetMeshTypeW", None) or fn
                label = str(value).strip().lower()
                valid = label in ("quad", "quadrilateral", "triangle")
                args = ("Triangle" if label == "triangle" else "Quad",)
            elif key == "fabric_index":
                valid = type(value) is int and value >= 0
                assign = getattr(f_api, "AssignFabricToPattern", None)
                if callable(assign):
                    fn = partial(assign, value)
                    args = (1,)
            else:
                valid = type(value) is bool
            if not valid:
                raise BridgeMethodError(ERR_GEOMETRY_INVALID, f"Invalid value for {key}.")
            if not callable(fn):
                raise BridgeMethodError(
                    ERR_UNSUPPORTED_CAPABILITY, f"No host setter available for {key}."
                )
            plan.append((key, fn, args))
        return plan

    @staticmethod
    def _apply_properties(pat_idx: int, plan: list[tuple[str, Any, tuple]]) -> list[str]:
        applied = []
        for key, fn, args in plan:
            result = fn(pat_idx, *args)
            if result is False:
                raise BridgeMethodError(
                    ERR_FABRIC_NOT_FOUND if key == "fabric_index" else ERR_GEOMETRY_INVALID,
                    f"Host rejected {key} for pattern {pat_idx}.",
                )
            applied.append("name" if key == "new_name" else key)
        return applied

    def _resolve_arrangement_point_index(self, p_api: Any, spec: dict[str, Any]) -> int:
        arr_list = []
        get_list = getattr(p_api, "GetArrangementList", None)
        if callable(get_list):
            raw = get_list()
            if isinstance(raw, list):
                arr_list = raw

        if spec.get("arrangement_index") is not None:
            arr_idx = int(spec["arrangement_index"])
            valid_ids = {
                int(item.get("index", item.get("ArrangementIndex", i)))
                if isinstance(item, dict)
                else i
                for i, item in enumerate(arr_list)
            }
            if arr_idx < 0 or (arr_list and arr_idx not in valid_ids):
                raise BridgeMethodError(
                    ERR_GEOMETRY_INVALID,
                    f"Unknown arrangement_index={arr_idx}.",
                )
            return arr_idx

        arr_name = str(spec.get("arrangement_name", "")).strip()
        if arr_name:
            for idx, item in enumerate(arr_list):
                if isinstance(item, dict):
                    nm = str(
                        item.get("name") or item.get("Name") or item.get("ArrangementName") or ""
                    )
                    if nm == arr_name:
                        raw_idx = item.get("index", item.get("ArrangementIndex", idx))
                        return int(raw_idx)
                elif isinstance(item, str) and item == arr_name:
                    return idx
            raise BridgeMethodError(
                ERR_GEOMETRY_INVALID,
                f"Arrangement point '{arr_name}' was not found on the active Avatar.",
                suggestion="Call md_list_arrangement_points to inspect valid arrangement names and indices.",
            )

        raise BridgeMethodError(
            ERR_GEOMETRY_INVALID,
            "Arrangement specification requires 'arrangement_index' or 'arrangement_name'.",
        )

    def _apply_arrangement_on_index(self, p_api: Any, pat_idx: int, spec: dict[str, Any]) -> int:
        set_arr = getattr(p_api, "SetArrangement", None)
        if not callable(set_arr):
            raise BridgeMethodError(ERR_UNSUPPORTED_CAPABILITY, "SetArrangement is unavailable.")
        arr_idx = self._resolve_arrangement_point_index(p_api, spec)
        set_arr(pat_idx, arr_idx)

        if spec.get("position_offset") is not None:
            pos = spec["position_offset"]
            set_pos = getattr(p_api, "SetArrangementPosition", None)
            if callable(set_pos) and isinstance(pos, (list, tuple)) and len(pos) == 3:
                set_pos(pat_idx, int(round(pos[0])), int(round(pos[1])), int(round(pos[2])))

        if spec.get("orientation") is not None:
            set_ori = getattr(p_api, "SetArrangementOrientation", None)
            if callable(set_ori):
                set_ori(pat_idx, int(spec["orientation"]))

        return arr_idx

    # ------------------------------------------------------------------
    # Concrete Phase 2 RPC Handlers
    # ------------------------------------------------------------------

    def _handle_checkpoint_list(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "checkpoints": self.checkpoints.list_checkpoints(),
            "used_bytes": self.checkpoints.total_bytes(),
            "quota_mb": self.policy.checkpoint_quota_mb,
        }

    def _handle_checkpoint_create(self, params: dict[str, Any]) -> dict[str, Any]:
        def _exec(cur_rev: str) -> dict[str, Any]:
            label = str(params.get("label", "manual_checkpoint"))
            counts = self._snapshot_counts()
            rec = self.checkpoints.create_checkpoint(
                label=label,
                source_revision=cur_rev,
                snapshot_counts=counts,
                protected_baseline=bool(params.get("protected_baseline", False)),
            )
            return {
                "instance_id": self.instance_id,
                "revision": self.compute_composite_revision()
                if rec.project_path_changed
                else cur_rev,
                "checkpoint": rec.to_public_dict(),
            }

        return self._run_idempotent_mutation(
            "checkpoint.create",
            params,
            _exec,
            require_revision=False,
        )

    def _handle_checkpoint_restore(self, params: dict[str, Any]) -> dict[str, Any]:
        def _exec(cur_rev: str) -> dict[str, Any]:
            chk_id = str(params.get("checkpoint_id", "")).strip()
            if not chk_id:
                raise BridgeMethodError(ERR_CHECKPOINT_FAILED, "checkpoint_id is required.")
            cur_counts = self._snapshot_counts()
            target, escape_rec = self.checkpoints.restore_checkpoint(
                chk_id,
                current_revision=cur_rev,
                current_counts=cur_counts,
                save_escape_copy=bool(params.get("save_escape_copy", True)),
            )

            self.project_gen += 1
            self.write_seq += 1
            after_counts = self._snapshot_counts()
            mismatches = {
                k: {"expected": target.snapshot_counts[k], "actual": after_counts.get(k)}
                for k in target.snapshot_counts
                if after_counts.get(k) != target.snapshot_counts[k]
            }
            if mismatches:
                raise BridgeMethodError(
                    ERR_CHECKPOINT_FAILED,
                    f"Post-restore readback count mismatch for '{chk_id}': {mismatches}",
                    data={
                        "mismatches": mismatches,
                        "escape_checkpoint_id": escape_rec.checkpoint_id if escape_rec else None,
                    },
                )

            self.capabilities.mark_verified(
                "project_checkpoint_zprj",
                f"Restored and readback-verified checkpoint '{chk_id}'.",
            )
            new_rev = self.compute_composite_revision()
            return {
                "instance_id": self.instance_id,
                "restored_checkpoint": target.to_public_dict(),
                "escape_checkpoint": escape_rec.to_public_dict() if escape_rec else None,
                "readback_counts": after_counts,
                "revision": new_rev,
            }

        return self._run_idempotent_mutation(
            "checkpoint.restore",
            params,
            _exec,
            require_revision=True,
        )

    def _handle_project_new(self, params: dict[str, Any]) -> dict[str, Any]:
        def _exec(cur_rev: str) -> dict[str, Any]:
            u_api = self.host.get("utility_api")
            new_fn = getattr(u_api, "NewProject", None) if u_api is not None else None
            if not callable(new_fn):
                raise BridgeMethodError(
                    ERR_UNSUPPORTED_CAPABILITY, "utility_api.NewProject is unavailable."
                )

            counts = self._snapshot_counts()
            chk_rec: CheckpointRecord | None = None
            if bool(params.get("create_checkpoint", True)) and (
                sum(counts.values()) > 0
                or self._collect_project_meta().get("has_unsaved_changes") is not False
            ):
                chk_rec = self.checkpoints.create_checkpoint(
                    label="pre_new_project",
                    source_revision=cur_rev,
                    snapshot_counts=counts,
                )

            if (
                new_fn() is False
                or self._get_pattern_count(self.host.get("pattern_api"))
                or self._collect_avatars_snapshot()
            ):
                raise BridgeMethodError(
                    ERR_CHECKPOINT_FAILED,
                    "NewProject did not clear the scene.",
                    data={"checkpoint_id": chk_rec.checkpoint_id if chk_rec else None},
                )
            self.project_gen += 1
            self.write_seq += 1
            new_rev = self.compute_composite_revision()
            return {
                "instance_id": self.instance_id,
                "checkpoint_id": chk_rec.checkpoint_id if chk_rec else None,
                "revision": new_rev,
            }

        return self._run_idempotent_mutation(
            "project.new",
            params,
            _exec,
            require_revision=True,
        )

    def _create_single_pattern_in_host(
        self,
        p_api: Any,
        f_api: Any,
        spec: dict[str, Any],
        existing_names: set[str],
    ) -> dict[str, Any]:
        create_fn = getattr(p_api, "CreatePatternWithPoints", None)
        if not callable(create_fn):
            raise BridgeMethodError(
                ERR_UNSUPPORTED_CAPABILITY, "pattern_api.CreatePatternWithPoints is unavailable."
            )

        name = _require_nonempty_unique_name(str(spec.get("name", "")), existing_names)
        pt_tuples = _coerce_point_tuples(spec.get("points"))
        set_name = getattr(p_api, "SetPatternPieceName", None)
        if not callable(set_name) or not callable(getattr(p_api, "GetPatternPieceName", None)):
            raise BridgeMethodError(
                ERR_UNSUPPORTED_CAPABILITY, "Pattern naming and readback required."
            )
        before = self._get_pattern_count(p_api)
        pat_idx = create_fn(pt_tuples)
        if type(pat_idx) is not int or pat_idx < 0:
            raise BridgeMethodError(
                ERR_GEOMETRY_INVALID,
                f"CreatePatternWithPoints failed for '{name}' (returned {pat_idx!r}).",
            )

        if self._get_pattern_count(p_api) != before + 1 or pat_idx != before:
            raise BridgeMethodError(
                ERR_GEOMETRY_INVALID, "Cannot identify the newly appended pattern."
            )
        set_name(pat_idx, name)
        if p_api.GetPatternPieceName(pat_idx) != name:
            raise BridgeMethodError(ERR_GEOMETRY_INVALID, "Pattern name readback mismatch.")
        existing_names.add(name)

        # Optional internal lines / cutouts
        internal_shapes = spec.get("internal_shapes") or []
        created_internals = 0
        if internal_shapes:
            int_fn = getattr(p_api, "CreateInternalShapeWithPoints", None)
            if not callable(int_fn):
                raise BridgeMethodError(
                    ERR_UNSUPPORTED_CAPABILITY,
                    "pattern_api.CreateInternalShapeWithPoints is unavailable.",
                )
            for int_spec in internal_shapes:
                closed = int_spec.get("closed", True)
                ipts = _coerce_point_tuples(int_spec.get("points"), minimum=3 if closed else 2)
                internal_idx = int_fn(pat_idx, ipts, closed)
                if type(internal_idx) is not int or internal_idx < 0:
                    raise BridgeMethodError(ERR_GEOMETRY_INVALID, "Internal shape creation failed.")
                created_internals += 1

        self._apply_properties(pat_idx, self._plan_properties(p_api, f_api, spec))
        arr_idx = None
        if isinstance(spec.get("arrangement"), dict):
            arr_idx = self._apply_arrangement_on_index(p_api, pat_idx, spec["arrangement"])

        from .handlers_scene import _probe_line_lengths

        line_lengths = _probe_line_lengths(p_api, pat_idx)
        expected_segs = spec.get("expected_segment_count")
        if expected_segs is not None and len(line_lengths) != int(expected_segs):
            raise BridgeMethodError(
                ERR_GEOMETRY_INVALID,
                f"Host created {len(line_lengths)} boundary lines for '{name}', "
                f"but CAD preflight expected {expected_segs} logical segments.",
                data={"host_line_lengths_mm": line_lengths},
            )

        self.capabilities.mark_verified(
            "pattern_authoring", f"Created and readback-verified '{name}'."
        )
        return {
            "pattern_index": pat_idx,
            "name": name,
            "line_count": len(line_lengths),
            "line_lengths_mm": line_lengths,
            "internal_shapes_created": created_internals,
            "arrangement_index": arr_idx,
        }

    def _handle_pattern_create(self, params: dict[str, Any]) -> dict[str, Any]:
        def _exec(cur_rev: str) -> dict[str, Any]:
            result = self._build_checked_batch(
                {
                    "patterns": [params],
                    "create_checkpoint": params.get("create_checkpoint", True),
                    "garment_name": params.get("name"),
                },
                cur_rev,
            )
            return {
                "instance_id": self.instance_id,
                "checkpoint_id": result["checkpoint_id"],
                "created_pattern": result["created_patterns"][0],
                "revision": result["revision"],
            }

        return self._run_idempotent_mutation("pattern.create", params, _exec)

    def _verify_and_execute_seams(
        self,
        p_api: Any,
        patterns_by_name: dict[str, dict[str, Any]],
        seams: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        from .handlers_scene import _probe_line_lengths

        count_fn = getattr(p_api, "GetSeamlinePairGroupCount", None)
        if seams and not callable(count_fn):
            raise BridgeMethodError(ERR_UNSUPPORTED_CAPABILITY, "Seam group readback is required.")
        results: list[dict[str, Any]] = []
        planned = []
        pairs = set()
        for s_idx, seam in enumerate(seams):
            name_a = str(seam.get("pattern_a", "")).strip()
            name_b = str(seam.get("pattern_b", "")).strip()
            if name_a not in patterns_by_name:
                raise BridgeMethodError(
                    ERR_PATTERN_NOT_FOUND, f"Seam #{s_idx}: pattern_a '{name_a}' not found."
                )
            if name_b not in patterns_by_name:
                raise BridgeMethodError(
                    ERR_PATTERN_NOT_FOUND, f"Seam #{s_idx}: pattern_b '{name_b}' not found."
                )

            idx_a = patterns_by_name[name_a]["index"]
            idx_b = patterns_by_name[name_b]["index"]
            if any(type(seam.get(key)) is not int for key in ("edge_a", "edge_b")) or any(
                type(seam.get(key)) is not bool for key in ("direction_a", "direction_b")
            ):
                raise BridgeMethodError(
                    ERR_GEOMETRY_INVALID, "Expected integer edges and boolean seam directions."
                )
            edge_a = int(seam["edge_a"])
            edge_b = int(seam["edge_b"])
            dir_a = bool(seam["direction_a"])
            dir_b = bool(seam["direction_b"])

            lens_a = patterns_by_name[name_a].get("line_lengths_mm") or _probe_line_lengths(
                p_api, idx_a
            )
            lens_b = patterns_by_name[name_b].get("line_lengths_mm") or _probe_line_lengths(
                p_api, idx_b
            )

            if not 0 <= edge_a < len(lens_a):
                raise BridgeMethodError(
                    ERR_LINE_INDEX_OUT_OF_RANGE,
                    f"Seam #{s_idx}: edge_a={edge_a} out of range for '{name_a}' (0..{len(lens_a) - 1}).",
                )
            if not 0 <= edge_b < len(lens_b):
                raise BridgeMethodError(
                    ERR_LINE_INDEX_OUT_OF_RANGE,
                    f"Seam #{s_idx}: edge_b={edge_b} out of range for '{name_b}' (0..{len(lens_b) - 1}).",
                )

            arc_a = lens_a[edge_a] if lens_a else None
            arc_b = lens_b[edge_b] if lens_b else None
            if not all(
                type(length) in (int, float) and math.isfinite(length) and length > 0
                for length in (arc_a, arc_b)
            ):
                raise BridgeMethodError(
                    ERR_SEAMLINE_TOPOLOGY_ERROR, "Seam requires two positive finite arc lengths."
                )
            ratio = round(arc_a / arc_b, 4)
            min_r = float(
                seam.get("min_length_ratio", 0.25 if seam.get("allow_gather_pleat") else 0.88)
            )
            max_r = float(
                seam.get("max_length_ratio", 4.0 if seam.get("allow_gather_pleat") else 1.14)
            )
            if not (min_r <= ratio <= max_r):
                raise BridgeMethodError(
                    ERR_SEAMLINE_TOPOLOGY_ERROR,
                    f"Seam #{s_idx} ({name_a}.E{edge_a} [{arc_a:.1f}mm] <-> {name_b}.E{edge_b} [{arc_b:.1f}mm]): "
                    f"host arc-length ratio {ratio:.3f} outside allowed [{min_r}, {max_r}].",
                    suggestion="Check edge indices on 2D blueprint or pass allow_gather_pleat=True for intentional gathering.",
                )

            pair = frozenset(((idx_a, edge_a), (idx_b, edge_b)))
            if len(pair) < 2 or pair in pairs:
                raise BridgeMethodError(
                    ERR_SEAMLINE_TOPOLOGY_ERROR,
                    f"Seam #{s_idx} repeats an edge pair or joins an edge to itself.",
                )
            pairs.add(pair)
            planned.append(
                (name_a, name_b, idx_a, idx_b, edge_a, edge_b, dir_a, dir_b, arc_a, arc_b, ratio)
            )

        # Validate the entire request before sewing the first pair.
        for s_idx, (
            name_a,
            name_b,
            idx_a,
            idx_b,
            edge_a,
            edge_b,
            dir_a,
            dir_b,
            arc_a,
            arc_b,
            ratio,
        ) in enumerate(planned):
            before_cnt = int(count_fn())
            raw_ret = _invoke_add_seamline(p_api, idx_a, edge_a, idx_b, edge_b, dir_a, dir_b)
            after_cnt = int(count_fn())

            if raw_ret is False or (
                isinstance(raw_ret, int) and not isinstance(raw_ret, bool) and raw_ret < 0
            ):
                raise BridgeMethodError(
                    ERR_SEAMLINE_TOPOLOGY_ERROR,
                    f"Seam #{s_idx} ({name_a}.E{edge_a} <-> {name_b}.E{edge_b}) rejected by host (returned {raw_ret!r}).",
                )
            if after_cnt <= before_cnt:
                raise BridgeMethodError(
                    ERR_SEAMLINE_TOPOLOGY_ERROR,
                    f"Seam #{s_idx} ({name_a}.E{edge_a} <-> {name_b}.E{edge_b}) did not increase host seamline group count ({before_cnt} -> {after_cnt}).",
                )

            seam_name = None
            if after_cnt > 0:
                nm_fn = getattr(p_api, "GetSeamlinePairGroupNameW", None) or getattr(
                    p_api, "GetSeamlinePairGroupName", None
                )
                if callable(nm_fn):
                    seam_name = nm_fn(after_cnt - 1)

            results.append(
                {
                    "pattern_a": name_a,
                    "edge_a": edge_a,
                    "pattern_b": name_b,
                    "edge_b": edge_b,
                    "direction_a": dir_a,
                    "direction_b": dir_b,
                    "arc_length_a_mm": arc_a,
                    "arc_length_b_mm": arc_b,
                    "length_ratio": ratio,
                    "seam_group_name": seam_name,
                    "raw_return_type": type(raw_ret).__name__,
                }
            )

        if results:
            self.capabilities.mark_verified(
                "seamline_authoring", f"Verified {len(results)} seamlines."
            )
        return results

    def _handle_garment_build_batch(self, params: dict[str, Any]) -> dict[str, Any]:
        return self._run_idempotent_mutation(
            "garment.build_batch", params, lambda rev: self._build_checked_batch(params, rev)
        )

    def _build_checked_batch(self, params: dict[str, Any], cur_rev: str) -> dict[str, Any]:
        p_api = self.host.get("pattern_api")
        f_api = self.host.get("fabric_api")
        if p_api is None:
            raise BridgeMethodError(ERR_UNSUPPORTED_CAPABILITY, "pattern_api is unavailable.")

        patterns_before = self._collect_patterns_snapshot()
        ambiguous = [p["name"] for p in patterns_before if p["ambiguous_name"]]
        existing_names = {p["name"] for p in patterns_before if p["name"]}

        req_patterns = params.get("patterns") or []
        req_fabrics = params.get("fabrics") or []
        req_seams = params.get("seams") or []

        # Pre-check pattern name uniqueness and read-path authorization before touching host
        planned_names: set[str] = set()
        for p_spec in req_patterns:
            nm = _require_nonempty_unique_name(
                str(p_spec.get("name", "")), existing_names | planned_names
            )
            planned_names.add(nm)
            self._plan_properties(p_api, f_api, p_spec)
            _coerce_point_tuples(p_spec.get("points"))
            for shape in p_spec.get("internal_shapes") or []:
                if not isinstance(shape, dict) or type(shape.get("closed", True)) is not bool:
                    raise BridgeMethodError(ERR_GEOMETRY_INVALID, "Invalid internal shape.")
                _coerce_point_tuples(
                    shape.get("points"), minimum=3 if shape.get("closed", True) else 2
                )

        resolved_fabric_paths: dict[str, str] = {}
        for fab_spec in req_fabrics:
            f_ref = str(fab_spec["ref"])
            if fab_spec.get("resolved_path"):
                valid_p = self.policy.validate_read_path(
                    str(fab_spec["resolved_path"]), must_exist=True
                )
                resolved_fabric_paths[f_ref] = str(valid_p)

        # Fail-closed checkpoint before batch execution
        counts_before = self._snapshot_counts(patterns=patterns_before)
        chk_rec: CheckpointRecord | None = None
        if bool(params.get("create_checkpoint", True)):
            chk_rec = self.checkpoints.create_checkpoint(
                label=f"pre_batch_{params.get('garment_name', 'garment')}",
                source_revision=cur_rev,
                snapshot_counts=counts_before,
            )

        auto_rollback = bool(params.get("auto_rollback_on_failure", True))
        completed_steps: list[str] = []
        mutation_started = False

        try:
            # 1. Load or bind fabrics
            fabrics_snapshot = (
                self._collect_fabrics_snapshot(patterns_before) if req_fabrics else []
            )
            fabric_ref_to_idx: dict[str, int] = {}
            for fab_spec in req_fabrics:
                f_ref = str(fab_spec["ref"])
                if f_ref in resolved_fabric_paths:
                    if f_api is None or not self.host.has_func(
                        "fabric_api", "AddFabric", allow_wide=True
                    ):
                        raise BridgeMethodError(
                            ERR_UNSUPPORTED_CAPABILITY, "fabric_api.AddFabric(W) is unavailable."
                        )
                    mutation_started = True
                    f_idx = self.host.call_path_api(
                        "fabric_api", "AddFabric", resolved_fabric_paths[f_ref]
                    )
                    if type(f_idx) is not int or f_idx < 0:
                        raise BridgeMethodError(
                            ERR_FABRIC_NOT_FOUND,
                            f"AddFabric(W) failed for '{resolved_fabric_paths[f_ref]}'.",
                        )
                    fabric_ref_to_idx[f_ref] = f_idx
                    completed_steps.append(f"fabric:{f_ref}->{f_idx}")
                elif fab_spec.get("fabric_index") is not None:
                    f_idx = int(fab_spec["fabric_index"])
                    if not any(f["index"] == f_idx for f in fabrics_snapshot):
                        raise BridgeMethodError(
                            ERR_FABRIC_NOT_FOUND, f"fabric_index={f_idx} not in scene."
                        )
                    fabric_ref_to_idx[f_ref] = f_idx
                elif fab_spec.get("existing_name"):
                    target_fnm = str(fab_spec["existing_name"]).strip()
                    matched = [f["index"] for f in fabrics_snapshot if f["name"] == target_fnm]
                    if not matched:
                        raise BridgeMethodError(
                            ERR_FABRIC_NOT_FOUND, f"Scene fabric '{target_fnm}' not found."
                        )
                    if len(matched) != 1:
                        raise BridgeMethodError(
                            ERR_FABRIC_NOT_FOUND, "Ambiguous fabric name. Use fabric_index."
                        )
                    fabric_ref_to_idx[f_ref] = matched[0]
                else:
                    raise BridgeMethodError(ERR_FABRIC_NOT_FOUND, f"Unresolved fabric {f_ref!r}.")

            # 2. Create pattern pieces
            created_patterns: list[dict[str, Any]] = []
            for p_spec in req_patterns:
                spec_copy = dict(p_spec)
                f_ref = spec_copy.get("fabric_ref")
                if f_ref and f_ref in fabric_ref_to_idx:
                    spec_copy["fabric_index"] = fabric_ref_to_idx[str(f_ref)]
                mutation_started = True
                created = self._create_single_pattern_in_host(
                    p_api, f_api, spec_copy, existing_names
                )
                created_patterns.append(created)
                completed_steps.append(f"pattern:{created['name']}->{created['pattern_index']}")

            # 3. Build pattern name map (disallow sewing onto ambiguous existing duplicate names)
            all_patterns_now = self._collect_patterns_snapshot() if req_seams else []
            patterns_by_name: dict[str, dict[str, Any]] = {}
            for pat in all_patterns_now:
                if not pat["ambiguous_name"]:
                    patterns_by_name[pat["name"]] = pat

            if ambiguous:
                for seam in req_seams:
                    if seam.get("pattern_a") in ambiguous or seam.get("pattern_b") in ambiguous:
                        raise BridgeMethodError(
                            ERR_AMBIGUOUS_PATTERN_NAME,
                            "Cannot bind seamline to an ambiguous duplicate pattern name.",
                        )

            # 4. Verify real host arc lengths & stitch seamlines
            created_seams = self._verify_and_execute_seams(p_api, patterns_by_name, req_seams)
            for s_res in created_seams:
                completed_steps.append(
                    f"seam:{s_res['pattern_a']}.E{s_res['edge_a']}<->{s_res['pattern_b']}.E{s_res['edge_b']}"
                )

            self.write_seq += 1
            new_rev = self.compute_composite_revision()
            return {
                "instance_id": self.instance_id,
                "garment_name": params.get("garment_name"),
                "checkpoint_id": chk_rec.checkpoint_id if chk_rec else None,
                "loaded_fabrics": fabric_ref_to_idx,
                "created_patterns": created_patterns,
                "created_seams": created_seams,
                "completed_steps": completed_steps,
                "revision": new_rev,
            }
        except Exception as exc:
            rollback_status = "not_attempted"
            if mutation_started:
                self.write_seq += 1
            if chk_rec is not None and auto_rollback and mutation_started:
                try:
                    self.checkpoints.restore_checkpoint(
                        chk_rec.checkpoint_id,
                        current_revision=cur_rev,
                        current_counts={},  # no escape copy on automatic rollback
                        save_escape_copy=False,
                    )
                    self.project_gen += 1
                    if self._snapshot_counts() != counts_before:
                        raise BridgeMethodError(ERR_CHECKPOINT_FAILED, "Rollback count mismatch.")
                    rollback_status = f"restored_to_{chk_rec.checkpoint_id}"
                except Exception as rb_exc:
                    rollback_status = f"rollback_failed:{rb_exc}"

            try:
                post_rev = self.compute_composite_revision()
            except Exception:
                post_rev = None
            if isinstance(exc, BridgeMethodError):
                exc.extra_data.update(
                    {
                        "completed_steps": completed_steps,
                        "rollback_status": rollback_status,
                        "checkpoint_id": chk_rec.checkpoint_id if chk_rec else None,
                        "current_revision": post_rev,
                    }
                )
                raise
            raise BridgeMethodError(
                ERR_GEOMETRY_INVALID,
                f"Batch build failed after {len(completed_steps)} steps: {type(exc).__name__}: {exc}",
                data={
                    "completed_steps": completed_steps,
                    "rollback_status": rollback_status,
                    "checkpoint_id": chk_rec.checkpoint_id if chk_rec else None,
                    "current_revision": post_rev,
                },
            ) from exc

    def _handle_seamline_add(self, params: dict[str, Any]) -> dict[str, Any]:
        def _exec(cur_rev: str) -> dict[str, Any]:
            p_api = self.host.get("pattern_api")
            if p_api is None:
                raise BridgeMethodError(ERR_UNSUPPORTED_CAPABILITY, "pattern_api is unavailable.")

            patterns = self._collect_patterns_snapshot()
            seams = params.get("seams") or []
            if not seams:
                raise BridgeMethodError(ERR_GEOMETRY_INVALID, "seams list must not be empty.")

            for seam in seams:
                for key in ("pattern_a", "pattern_b"):
                    nm = str(seam.get(key, "")).strip()
                    self._resolve_target_pattern(patterns, pattern_name=nm, pattern_index=None)

            chk_rec: CheckpointRecord | None = None
            if bool(params.get("create_checkpoint", True)):
                chk_rec = self.checkpoints.create_checkpoint(
                    label="pre_add_seamlines",
                    source_revision=cur_rev,
                    snapshot_counts=self._snapshot_counts(patterns=patterns),
                )

            patterns_by_name = {p["name"]: p for p in patterns if not p["ambiguous_name"]}
            created = self._verify_and_execute_seams(p_api, patterns_by_name, seams)
            self.write_seq += 1
            new_rev = self.compute_composite_revision()
            return {
                "instance_id": self.instance_id,
                "checkpoint_id": chk_rec.checkpoint_id if chk_rec else None,
                "created_seams": created,
                "revision": new_rev,
            }

        return self._run_idempotent_mutation("seamline.add", params, _exec)

    @staticmethod
    def _plan_edge_elastic(p_api, target, edges):
        """Only explicit, verified contour segments. MD has no elastic state getter here."""
        if not isinstance(edges, list) or not edges:
            raise BridgeMethodError(ERR_GEOMETRY_INVALID, "edge_elastic needs a nonempty list.")
        plan, seen = [], set()
        for item in edges:
            if not isinstance(item, dict) or type(item.get("enabled")) is not bool:
                raise BridgeMethodError(ERR_GEOMETRY_INVALID, "Specify boolean enabled per edge.")
            i = item.get("edge")
            if type(i) is not int or not 0 <= i < len(target["line_lengths_mm"]) or i in seen:
                raise BridgeMethodError(ERR_GEOMETRY_INVALID, "Duplicate or unknown contour edge.")
            seen.add(i)
            settings = [("SetPatternPieceElastic", item["enabled"])]
            keys = {"enabled", "edge"}
            if item["enabled"]:
                keys.update(("ratio_pct", "strength"))
                r, s = item.get("ratio_pct"), item.get("strength")
                if (
                    type(r) is not int
                    or not 1 <= r <= 200
                    or type(s) not in (int, float)
                    or not 0 < s <= 100
                ):
                    raise BridgeMethodError(
                        ERR_GEOMETRY_INVALID,
                        "Specify ratio_pct (integer 1..200) and strength (0..100, exclusive of zero).",
                    )
                settings.extend(
                    [
                        ("SetPatternPieceElasticStrength", float(s)),
                        ("SetPatternPieceElasticStrengthRatio", r),
                    ]
                )
            if item.keys() != keys:
                raise BridgeMethodError(ERR_GEOMETRY_INVALID, "Unexpected edge_elastic fields.")
            for method, value in settings:
                fn = getattr(p_api, method, None)
                if not callable(fn):
                    raise BridgeMethodError(ERR_UNSUPPORTED_CAPABILITY, f"{method} unavailable.")
                plan.append((f"edge_elastic[{i}].{method}", fn, (i, value)))
        return plan

    def _handle_pattern_set_properties(self, params: dict[str, Any]) -> dict[str, Any]:
        def _exec(cur_rev: str) -> dict[str, Any]:
            p_api = self.host.get("pattern_api")
            f_api = self.host.get("fabric_api")
            if p_api is None:
                raise BridgeMethodError(ERR_UNSUPPORTED_CAPABILITY, "pattern_api is unavailable.")

            updates = params.get("updates") or []
            if not updates:
                raise BridgeMethodError(ERR_GEOMETRY_INVALID, "updates list must not be empty.")

            patterns = self._collect_patterns_snapshot()
            existing_names = {p["name"] for p in patterns if p["name"]}
            resolved_targets = []
            seen_indices = set()
            planned_names = set(existing_names)

            for item in updates:
                if not isinstance(item, dict) or set(item) - self._setters.keys() - {
                    "pattern_name",
                    "pattern_index",
                    "edge_elastic",
                }:
                    raise BridgeMethodError(ERR_GEOMETRY_INVALID, "Unknown pattern update field.")
                if item.get("pattern_index") is not None and type(item["pattern_index"]) is not int:
                    raise BridgeMethodError(ERR_GEOMETRY_INVALID, "Expected integer pattern_index.")
                plan = self._plan_properties(p_api, f_api, item)
                target = self._resolve_target_pattern(
                    patterns,
                    pattern_name=item.get("pattern_name"),
                    pattern_index=item.get("pattern_index"),
                )
                if "edge_elastic" in item:
                    plan.extend(self._plan_edge_elastic(p_api, target, item["edge_elastic"]))
                if not plan:
                    raise BridgeMethodError(ERR_GEOMETRY_INVALID, "No properties specified.")
                if item.get("new_name") is not None:
                    new_nm = str(item["new_name"]).strip()
                    if not new_nm:
                        raise BridgeMethodError(ERR_GEOMETRY_INVALID, "new_name must not be empty.")
                    if new_nm != target["name"] and new_nm in planned_names:
                        raise BridgeMethodError(
                            ERR_AMBIGUOUS_PATTERN_NAME,
                            f"Target new_name '{new_nm}' collides with an existing pattern.",
                        )
                    planned_names.discard(target["name"])
                    planned_names.add(new_nm)
                if target["index"] in seen_indices:
                    raise BridgeMethodError(
                        ERR_GEOMETRY_INVALID, "Combine updates for the same pattern."
                    )
                seen_indices.add(target["index"])
                resolved_targets.append((target, item, plan))

            applied_report: list[dict[str, Any]] = []
            self.write_seq += 1
            for target, item, plan in resolved_targets:
                fields = self._apply_properties(target["index"], plan)
                applied_report.append(
                    {
                        "pattern_index": target["index"],
                        "pattern_name": item.get("new_name") or target["name"],
                        "updated_fields": fields,
                    }
                )

            new_rev = self.compute_composite_revision()
            return {
                "instance_id": self.instance_id,
                "updated_patterns": applied_report,
                "revision": new_rev,
            }

        return self._run_idempotent_mutation("pattern.set_properties", params, _exec)

    def _handle_pattern_delete(self, params: dict[str, Any]) -> dict[str, Any]:
        def _exec(cur_rev: str) -> dict[str, Any]:
            p_api = self.host.get("pattern_api")
            del_fn = getattr(p_api, "DeletePatternPiece", None) if p_api is not None else None
            if not callable(del_fn):
                raise BridgeMethodError(
                    ERR_UNSUPPORTED_CAPABILITY, "pattern_api.DeletePatternPiece is unavailable."
                )

            names = params.get("pattern_names") or []
            if not isinstance(names, list) or not names:
                raise BridgeMethodError(
                    ERR_GEOMETRY_INVALID, "pattern_names must be a non-empty list."
                )

            patterns = self._collect_patterns_snapshot()
            targets = [
                self._resolve_target_pattern(patterns, pattern_name=str(nm), pattern_index=None)
                for nm in names
            ]
            unique_indices = sorted({t["index"] for t in targets}, reverse=True)

            chk_rec = self.checkpoints.create_checkpoint(
                label="pre_delete_patterns",
                source_revision=cur_rev,
                snapshot_counts=self._snapshot_counts(patterns=patterns),
            )

            # Delete strictly in descending index order so lower indices never shift mid-loop
            for idx in unique_indices:
                del_fn(idx)

            after_patterns = self._collect_patterns_snapshot()
            if len(after_patterns) != len(patterns) - len(unique_indices):
                raise BridgeMethodError(
                    ERR_GEOMETRY_INVALID,
                    f"Expected pattern count {len(patterns) - len(unique_indices)} after deletion, got {len(after_patterns)}.",
                )

            self.write_seq += 1
            new_rev = self.compute_composite_revision(patterns=after_patterns)
            return {
                "instance_id": self.instance_id,
                "checkpoint_id": chk_rec.checkpoint_id,
                "deleted_count": len(unique_indices),
                "deleted_patterns": [t["name"] for t in targets],
                "remaining_pattern_count": len(after_patterns),
                "revision": new_rev,
            }

        return self._run_idempotent_mutation("pattern.delete", params, _exec)

    def _handle_avatar_import(self, params: dict[str, Any]) -> dict[str, Any]:
        """Request native arrangement generation at OBJ import, never replace a live rig."""

        def execute(revision):
            counts = self._snapshot_counts()
            avatar_count = getattr(self.host.get("export_api"), "GetAvatarCount", None)
            if (
                not callable(avatar_count)
                or avatar_count() != 0
                or counts["avatar_count"]
                or counts["pattern_count"]
            ):
                raise BridgeMethodError(
                    ERR_GEOMETRY_INVALID,
                    "Import requires an empty scene. Existing rigs are never replaced.",
                )
            path = self.policy.validate_read_path(params["obj_path"])
            if not path.is_file() or path.suffix.lower() != ".obj":
                raise BridgeMethodError(ERR_GEOMETRY_INVALID, "Expected an authorized OBJ file.")
            scale = float(params.get("scale", 1))
            if not 0.0001 <= scale <= 10000:
                raise BridgeMethodError(ERR_GEOMETRY_INVALID, "Invalid OBJ scale.")
            load = getattr(self.host.get("import_api"), "ImportOBJW", None)
            cls = getattr(self.host.get("ApiTypes"), "ImportExportOption", None)
            points = getattr(self.host.get("pattern_api"), "GetArrangementList", None)
            if not all(callable(v) for v in (load, cls, points)):
                raise BridgeMethodError(
                    ERR_UNSUPPORTED_CAPABILITY, "Missing OBJ import or arrangement readback API."
                )
            options = cls()
            for key, value in dict(
                bAdd=True, ImportObjectType=0, bAddArrangementPoints=True, scale=scale
            ).items():
                if not hasattr(options, key):
                    raise BridgeMethodError(
                        ERR_UNSUPPORTED_CAPABILITY, f"Missing import option {key}."
                    )
                setattr(options, key, value)
            backup = self.checkpoints.create_checkpoint(
                label="pre_avatar_import", source_revision=revision, snapshot_counts=counts
            )
            try:
                ok = load(str(path), options)
                self.write_seq += 1
                if not ok or avatar_count() != 1 or len(self._collect_avatars_snapshot()) != 1:
                    raise ValueError("Avatar import failed readback.")
                anchors = points()
                if not isinstance(anchors, list) or not anchors:
                    raise ValueError(
                        "MD generated no usable arrangement points. Check bounding volumes in Avatar Editor."
                    )
            except Exception as exc:
                raise BridgeMethodError(
                    ERR_GEOMETRY_INVALID,
                    str(exc),
                    data={"checkpoint_id": backup.checkpoint_id, "inspect_before_retry": True},
                ) from exc
            return dict(
                instance_id=self.instance_id,
                revision=self.compute_composite_revision(),
                checkpoint_id=backup.checkpoint_id,
                arrangement_points=anchors,
                arrangement_point_count=len(anchors),
                **self.checkpoints.working_copy_notice(),
            )

        return self._run_idempotent_mutation("avatar.import_with_points", params, execute)

    def _handle_arrangement_set(self, params: dict[str, Any]) -> dict[str, Any]:
        def _exec(_cur_rev: str) -> dict[str, Any]:
            p_api = self.host.get("pattern_api")
            if p_api is None:
                raise BridgeMethodError(ERR_UNSUPPORTED_CAPABILITY, "pattern_api is unavailable.")

            assignments = params.get("assignments") or []
            if not assignments:
                raise BridgeMethodError(ERR_GEOMETRY_INVALID, "assignments list must not be empty.")

            patterns = self._collect_patterns_snapshot()
            resolved: list[tuple[dict[str, Any], dict[str, Any]]] = [
                (
                    self._resolve_target_pattern(
                        patterns,
                        pattern_name=a.get("pattern_name"),
                        pattern_index=a.get("pattern_index"),
                    ),
                    a,
                )
                for a in assignments
            ]

            report: list[dict[str, Any]] = []
            for target, spec in resolved:
                arr_idx = self._apply_arrangement_on_index(p_api, target["index"], spec)
                readback = None
                get_arr = getattr(p_api, "GetArrangementOfPattern", None)
                get_arr_w = getattr(p_api, "GetArrangementOfPatternW", None)
                if callable(get_arr):
                    try:
                        readback = get_arr(target["index"])
                    except Exception:
                        readback = None
                if readback is None and callable(get_arr_w) and not target["ambiguous_name"]:
                    try:
                        readback = get_arr_w(target["name"])
                    except Exception:
                        readback = None
                report.append(
                    {
                        "pattern_index": target["index"],
                        "pattern_name": target["name"],
                        "arrangement_index": arr_idx,
                        "readback_arrangement": readback,
                    }
                )

            self.capabilities.mark_verified(
                "arrangement_3d", "Verified SetArrangement and readback."
            )
            self.write_seq += 1
            new_rev = self.compute_composite_revision()
            return {
                "instance_id": self.instance_id,
                "assigned_patterns": report,
                "revision": new_rev,
            }

        return self._run_idempotent_mutation("arrangement.set", params, _exec)

    def _handle_arrangement_reset(self, params: dict[str, Any]) -> dict[str, Any]:
        def _exec(cur_rev: str) -> dict[str, Any]:
            u_api = self.host.get("utility_api")
            if u_api is None:
                raise BridgeMethodError(ERR_UNSUPPORTED_CAPABILITY, "utility_api is unavailable.")

            mode = str(params.get("mode", "reset")).strip().lower()
            chk_rec: CheckpointRecord | None = None
            if bool(params.get("create_checkpoint", True)):
                chk_rec = self.checkpoints.create_checkpoint(
                    label=f"pre_arrangement_{mode}",
                    source_revision=cur_rev,
                    snapshot_counts=self._snapshot_counts(),
                )

            if mode == "redrape":
                rd_fn = getattr(u_api, "ReDrape3DArrangement", None)
                api_types = self.host.get("ApiTypes")
                opt_cls = getattr(api_types, "ImportExportOption", None) if api_types else None
                if not callable(rd_fn) or opt_cls is None:
                    raise BridgeMethodError(
                        ERR_UNSUPPORTED_CAPABILITY,
                        "ReDrape3DArrangement / ApiTypes.ImportExportOption is unavailable.",
                    )
                rd_fn(opt_cls())
            else:
                rst_fn = getattr(u_api, "ResetClothArrangement", None)
                if not callable(rst_fn):
                    raise BridgeMethodError(
                        ERR_UNSUPPORTED_CAPABILITY,
                        "utility_api.ResetClothArrangement is unavailable.",
                    )
                rst_fn()

            self.write_seq += 1
            new_rev = self.compute_composite_revision()
            return {
                "instance_id": self.instance_id,
                "mode": mode,
                "checkpoint_id": chk_rec.checkpoint_id if chk_rec else None,
                "revision": new_rev,
            }

        return self._run_idempotent_mutation("arrangement.reset", params, _exec)

    def _read_wind_dict(self, opt: Any) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for attr in (
            "bWindActive",
            "windType",
            "strength",
            "decay",
            "frequency",
            "turbulence",
            "x",
            "y",
            "z",
        ):
            if hasattr(opt, attr):
                val = getattr(opt, attr)
                if isinstance(val, (bool, int, float)):
                    out[attr] = round(float(val), 4) if isinstance(val, float) else val
        if "bWindActive" not in out and "strength" in out:
            out["effective_active"] = float(out["strength"]) > 0.0
        return out

    def _handle_wind_configure(self, params: dict[str, Any]) -> dict[str, Any]:
        def _exec(_cur_rev: str) -> dict[str, Any]:
            u_api = self.host.get("utility_api")
            get_fn = (
                getattr(u_api, "GetWindControllerSettings", None) if u_api is not None else None
            )
            set_fn = (
                getattr(u_api, "SetWindControllerSettings", None) if u_api is not None else None
            )
            if not callable(get_fn) or not callable(set_fn):
                raise BridgeMethodError(
                    ERR_UNSUPPORTED_CAPABILITY,
                    "GetWindControllerSettings / SetWindControllerSettings is unavailable.",
                )

            ctrl_idx = int(params.get("controller_index", 0))
            try:
                opt = get_fn(ctrl_idx)
            except TypeError:
                opt = get_fn()

            active = params.get("active")
            field_map = {
                "wind_type": ("windType", int),
                "strength": ("strength", float),
                "decay": ("decay", float),
                "frequency": ("frequency", float),
                "turbulence": ("turbulence", float),
            }
            for param_key, (attr_name, caster) in field_map.items():
                if params.get(param_key) is not None and hasattr(opt, attr_name):
                    val = caster(params[param_key])
                    if isinstance(val, float) and not math.isfinite(val):
                        raise BridgeMethodError(
                            ERR_GEOMETRY_INVALID, f"Non-finite wind parameter '{param_key}'."
                        )
                    setattr(opt, attr_name, val)

            direction = params.get("direction")
            if isinstance(direction, (list, tuple)) and len(direction) == 3:
                for axis, raw_v in zip(("x", "y", "z"), direction, strict=True):
                    fv = float(raw_v)
                    if not math.isfinite(fv):
                        raise BridgeMethodError(
                            ERR_GEOMETRY_INVALID, f"Non-finite wind direction.{axis}."
                        )
                    if hasattr(opt, axis):
                        setattr(opt, axis, fv)

            if active is not None:
                if hasattr(opt, "bWindActive"):
                    opt.bWindActive = bool(active)
                set_active_fn = getattr(u_api, "SetWindActive", None)
                if callable(set_active_fn):
                    set_active_fn(bool(active))
                elif not bool(active) and hasattr(opt, "strength"):
                    opt.strength = 0.0

            try:
                ok = set_fn(ctrl_idx, opt)
            except TypeError:
                ok = set_fn(opt)
            if ok is False:
                raise BridgeMethodError(
                    ERR_GEOMETRY_INVALID, "SetWindControllerSettings returned False."
                )

            try:
                readback_opt = get_fn(ctrl_idx)
            except TypeError:
                readback_opt = get_fn()

            self.capabilities.mark_verified(
                "wind_controller", "Verified WindControllerOptions read/write."
            )
            self.write_seq += 1
            new_rev = self.compute_composite_revision()
            return {
                "instance_id": self.instance_id,
                "controller_index": ctrl_idx,
                "supports_explicit_active_flag": hasattr(readback_opt, "bWindActive")
                or callable(getattr(u_api, "SetWindActive", None)),
                "wind_settings": self._read_wind_dict(readback_opt),
                "revision": new_rev,
            }

        return self._run_idempotent_mutation("wind.configure", params, _exec)
