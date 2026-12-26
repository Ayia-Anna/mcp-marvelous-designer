"""Read-only scene inspection, composite revision hashing, and view capture handlers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
import uuid
from pathlib import Path
from typing import Any

from .camera import STANDARD_CAMERA_VIEWS, capture_views
from .capability_probe import (
    CapabilityMatrix,
    HostModules,
    tier_at_least,
)
from .checkpoint_ring import CheckpointRingManager
from .errors import (
    ERR_AMBIGUOUS_PATTERN_NAME,
    ERR_FABRIC_NOT_FOUND,
    ERR_OPERATION_ID_CONFLICT,
    ERR_PATTERN_NOT_FOUND,
    ERR_PERMISSION_DENIED,
    ERR_PREVIEW_UNAVAILABLE,
    ERR_UNSUPPORTED_CAPABILITY,
    BridgeMethodError,
)
from .handlers_authoring import AuthoringHandlersMixin
from .operations import OperationConflictError, OperationManager
from .policy import PolicyViolationError, SecurityPolicy
from .spatial import SpatialMixin

MUTATING_METHODS = frozenset(
    {
        "view.capture",
        "surface.capture",
        "garment.sheet",
        "operation.cancel",
        "project.new",
        "project.open",
        "project.save",
        "checkpoint.create",
        "checkpoint.restore",
        "pattern.create",
        "pattern.set_properties",
        "pattern.delete",
        "garment.build_batch",
        "seamline.add",
        "fabric.add",
        "fabric.assign",
        "fabric.build_material",
        "arrangement.set",
        "avatar.import_with_points",
        "arrangement.reset",
        "wind.configure",
        "sim.drape",
        "export.garment",
    }
)


def _safe_call(fn: Any, *args: Any, default: Any = None) -> Any:
    if not callable(fn):
        return default
    try:
        return fn(*args)
    except Exception:
        return default


def _try_parse_json(raw: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.startswith(("{", "[")):
            try:
                return json.loads(stripped)
            except Exception:
                return raw
    return raw


def _probe_line_lengths(p_api: Any, pattern_index: int, max_lines: int = 1024) -> list[float]:
    """Probe valid line indices for a pattern via GetLineLength when explicit line count is absent."""
    get_len = getattr(p_api, "GetLineLength", None)
    if not callable(get_len):
        return []
    lengths: list[float] = []
    for line_idx in range(max_lines):
        try:
            val = get_len(pattern_index, line_idx)
        except Exception:
            break
        if val is None:
            break
        if not isinstance(val, (float, int)) or not math.isfinite(val):
            break
        fval = float(val)
        # MD C++ returns negative or 0.0 when line_idx is out of range
        if fval <= 0.0:
            break
        lengths.append(round(fval, 4))
    return lengths


class SceneBridgeDispatcher(AuthoringHandlersMixin, SpatialMixin):
    """Executes internal JSON-RPC methods on Marvelous Designer's main GUI thread."""

    def __init__(
        self,
        *,
        instance_id: str,
        instance_gen: int,
        host: HostModules,
        capabilities: CapabilityMatrix,
        policy: SecurityPolicy,
        operations: OperationManager,
        checkpoints: CheckpointRingManager | None = None,
        pump_diagnostics_fn: Any = None,
    ) -> None:
        self.instance_id = instance_id
        self.instance_gen = instance_gen
        self.host = host
        self.capabilities = capabilities
        self.policy = policy
        self.operations = operations
        self.checkpoints = checkpoints or CheckpointRingManager(
            host=host,
            capabilities=capabilities,
            policy=policy,
            runtime_dir=operations.runtime_dir,
        )
        self._pump_diagnostics_fn = pump_diagnostics_fn

        self.project_gen: int = 1
        self.write_seq: int = 0
        self.started_at: float = time.time()
        self.requests_handled: int = 0
        self._handlers = {
            "bridge.ping": self._handle_ping,
            "bridge.get_status": self._handle_get_status,
            "operation.status": self._handle_operation_status,
            "operation.cancel": self._handle_operation_cancel,
            "scene.get_summary": self._handle_scene_summary,
            "pattern.inspect": self._handle_pattern_inspect,
            "seamline.list": self._handle_seamline_list,
            "fabric.list": self._handle_fabric_list,
            "fabric.assign": self._assign_preset,
            "arrangement.list": self._handle_arrangement_list,
            "view.capture": self._handle_view_capture,
            "surface.capture": self._surface_capture,
            "garment.sheet": self._sheet_import,
            # Phase 2 authoring, checkpoint, arrangement, wind & simulation RPCs
            "checkpoint.list": self._handle_checkpoint_list,
            "checkpoint.create": self._handle_checkpoint_create,
            "checkpoint.restore": self._handle_checkpoint_restore,
            "project.new": self._handle_project_new,
            "pattern.create": self._handle_pattern_create,
            "pattern.set_properties": self._handle_pattern_set_properties,
            "pattern.delete": self._handle_pattern_delete,
            "garment.build_batch": self._handle_garment_build_batch,
            "seamline.add": self._handle_seamline_add,
            "avatar.import_with_points": self._handle_avatar_import,
            "arrangement.set": self._handle_arrangement_set,
            "arrangement.reset": self._handle_arrangement_reset,
            "wind.configure": self._handle_wind_configure,
            "sim.drape": self._handle_sim_drape,
        }

    def is_mutating(self, method: str) -> bool:
        return method in MUTATING_METHODS

    def dispatch(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self.requests_handled += 1
        handler = self._handlers.get(method)
        if handler is None:
            raise BridgeMethodError(
                ERR_UNSUPPORTED_CAPABILITY,
                f"Unknown or unimplemented bridge method '{method}'.",
                suggestion="Call md_get_status to inspect supported Phase 1 capabilities.",
            )
        try:
            return handler(params)
        except BridgeMethodError:
            raise
        except PolicyViolationError as exc:
            raise BridgeMethodError(
                ERR_PERMISSION_DENIED,
                str(exc),
                suggestion="Check ~/.md_mcp/policy.json authorized read/write roots.",
            ) from exc
        except OperationConflictError as exc:
            raise BridgeMethodError(
                ERR_OPERATION_ID_CONFLICT,
                str(exc),
                suggestion="Use a fresh operation_id for distinct requests.",
            ) from exc

    def _get_pattern_count(self, p_api: Any) -> int:
        for fn_name in ("GetPatternCount", "GetPatternSize", "PatternCount"):
            val = _safe_call(getattr(p_api, fn_name, None))
            if type(val) is int and val >= 0:
                return val
        raise BridgeMethodError(ERR_UNSUPPORTED_CAPABILITY, "Unable to read pattern count.")

    def _collect_patterns_snapshot(self) -> list[dict[str, Any]]:
        p_api = self.host.get("pattern_api")
        f_api = self.host.get("fabric_api")
        count = self._get_pattern_count(p_api)
        all_bboxes = _safe_call(getattr(p_api, "GetBoundingBoxOfPattern", None))
        # MD 2025.1 puts {"PatternCount": "..."} before the actual rows.
        # Use the host index even if the rows arrive out of order.
        indexed_boxes = {}
        if isinstance(all_bboxes, list):
            for row in all_bboxes:
                if isinstance(row, dict) and str(row.get("PatternIndex", "")).isdecimal():
                    indexed_boxes[int(row["PatternIndex"])] = row
            if not indexed_boxes and len(all_bboxes) == count:
                indexed_boxes = dict(enumerate(all_bboxes))
        raw_names: list[str] = []
        for idx in range(count):
            nm = _safe_call(getattr(p_api, "GetPatternPieceName", None), idx, default="")
            raw_names.append(str(nm) if nm is not None else "")

        name_counts: dict[str, int] = {}
        for nm in raw_names:
            name_counts[nm] = name_counts.get(nm, 0) + 1

        patterns: list[dict[str, Any]] = []
        for idx in range(count):
            nm = raw_names[idx]
            ambiguous = (not nm.strip()) or (name_counts.get(nm, 0) > 1)
            area = _safe_call(getattr(p_api, "GetPatternPieceArea", None), idx)
            pd_val = _safe_call(getattr(p_api, "GetParticleDistanceOfPattern", None), idx)
            if pd_val is None and not ambiguous:
                pd_val = _safe_call(getattr(p_api, "GetParticleDistanceOfPatternW", None), nm)
            layer = _safe_call(getattr(p_api, "GetPatternLayer", None), idx)
            solidify = _safe_call(getattr(p_api, "IsPatternPieceSolidify", None), idx)

            fab_idx = None
            if f_api is not None and callable(getattr(f_api, "GetFabricIndexForPattern", None)):
                fab_idx = _safe_call(f_api.GetFabricIndexForPattern, idx)
            if fab_idx is None:
                fab_idx = _safe_call(getattr(p_api, "GetPatternPieceFabricIndex", None), idx)

            bbox = indexed_boxes.get(idx)
            if bbox is None:
                bbox = _safe_call(getattr(p_api, "GetBoundingBoxOfPattern", None), idx)

            arr_info = _safe_call(getattr(p_api, "GetArrangementOfPattern", None), idx)
            if arr_info is None and not ambiguous:
                arr_info = _safe_call(getattr(p_api, "GetArrangementOfPatternW", None), nm)
            line_lengths = _probe_line_lengths(p_api, idx)
            seams_in_pat = _safe_call(
                getattr(p_api, "GetSeamlinePairGroupListInPattern", None), idx, default=[]
            )

            patterns.append(
                {
                    "index": idx,
                    "name": nm,
                    "ambiguous_name": ambiguous,
                    "area_mm2": round(float(area), 3) if isinstance(area, (int, float)) else None,
                    "bounding_box": bbox,
                    "line_count": len(line_lengths),
                    "line_probe_limit_reached": len(line_lengths) == 1024,
                    "line_lengths_mm": line_lengths,
                    "shrinkage": _safe_call(getattr(p_api, "GetShrinkagePercentage", None), idx),
                    "particle_distance_mm": float(pd_val)
                    if isinstance(pd_val, (int, float))
                    else None,
                    "layer": int(layer) if isinstance(layer, int) else None,
                    "solidify": bool(solidify) if isinstance(solidify, bool) else None,
                    "fabric_index": int(fab_idx) if isinstance(fab_idx, int) else None,
                    "arrangement": arr_info,
                    "seamline_groups": list(seams_in_pat)
                    if isinstance(seams_in_pat, (list, tuple))
                    else [],
                }
            )
        return patterns

    def _collect_fabrics_snapshot(self, patterns: list[dict[str, Any]]) -> list[dict[str, Any]]:
        f_api = self.host.get("fabric_api")
        if f_api is None:
            return []
        count_fn = getattr(f_api, "GetFabricCount", None)
        f_count = _safe_call(count_fn, True)
        if f_count is None:
            f_count = _safe_call(count_fn)
        if type(f_count) is not int or f_count < 0:
            raise BridgeMethodError(ERR_UNSUPPORTED_CAPABILITY, "Unable to read fabric count.")

        fabrics: list[dict[str, Any]] = []
        # MD 2025.1 may count only assigned fabrics, skipping an unused default
        # at index 0. Do not use the count as an upper bound on assigned IDs.
        assigned = {
            p["fabric_index"]
            for p in patterns
            if type(p.get("fabric_index")) is int and 0 <= p["fabric_index"] < 2**31
        }
        indices = assigned if len(assigned) == f_count else assigned.union(range(f_count))
        for idx in sorted(indices):
            name = _safe_call(getattr(f_api, "GetFabricNameW", None), idx)
            if name is None:
                name = _safe_call(
                    getattr(f_api, "GetFabricName", None), idx, default=f"Fabric_{idx}"
                )
            base_map = _safe_call(getattr(f_api, "GetBaseTextureMapImageFilePathW", None), idx)
            if base_map is None:
                base_map = _safe_call(getattr(f_api, "GetBaseTextureMapImageFilePath", None), idx)
            normal_map = _safe_call(getattr(f_api, "GetNormalMapImageFilePathW", None), idx)
            if normal_map is None:
                normal_map = _safe_call(getattr(f_api, "GetNormalMapImageFilePath", None), idx)
            rough_map = _safe_call(getattr(f_api, "GetRoughnessMapImageFilePathW", None), idx)
            if rough_map is None:
                rough_map = _safe_call(getattr(f_api, "GetRoughnessMapImageFilePath", None), idx)
            material_fn = getattr(f_api, "GetMaterialType", None)
            mat_type = _safe_call(material_fn, idx, 0)  # front face
            if mat_type is None:
                mat_type = _safe_call(material_fn, idx)

            fabrics.append(
                {
                    "index": idx,
                    "name": str(name),
                    "material_type": mat_type,
                    "maps": {
                        "base_color": base_map or None,
                        "normal": normal_map or None,
                        "roughness": rough_map or None,
                    },
                }
            )
        return fabrics

    def _collect_seamlines_snapshot(self) -> list[dict[str, Any]]:
        p_api = self.host.get("pattern_api")
        if p_api is None:
            return []
        s_count = _safe_call(getattr(p_api, "GetSeamlinePairGroupCount", None), default=0)
        if not isinstance(s_count, int) or s_count < 0:
            s_count = 0

        groups: list[dict[str, Any]] = []
        for idx in range(s_count):
            nm = _safe_call(getattr(p_api, "GetSeamlinePairGroupNameW", None), idx)
            if nm is None:
                nm = _safe_call(
                    getattr(p_api, "GetSeamlinePairGroupName", None), idx, default=f"Seam_{idx}"
                )
            groups.append({"index": idx, "name": str(nm)})
        return groups

    def _collect_avatars_snapshot(self) -> list[dict[str, Any]]:
        e_api = self.host.get("export_api")
        if e_api is None:
            return []
        names = _safe_call(getattr(e_api, "GetAvatarNameListW", None))
        if names is None:
            names = _safe_call(getattr(e_api, "GetAvatarNameList", None), default=[])
        genders = _safe_call(getattr(e_api, "GetAvatarGenderList", None), default=[])
        avatars: list[dict[str, Any]] = []
        if isinstance(names, (list, tuple)):
            for idx, nm in enumerate(names):
                gender = (
                    genders[idx]
                    if isinstance(genders, (list, tuple)) and idx < len(genders)
                    else None
                )
                avatars.append({"index": idx, "name": str(nm), "gender": gender})
        return avatars

    def _collect_project_meta(self) -> dict[str, Any]:
        u_api = self.host.get("utility_api")
        proj_name = None
        proj_path = None
        unsaved = None
        if u_api is not None:
            proj_name = _safe_call(getattr(u_api, "GetProjectNameW", None))
            if proj_name is None:
                proj_name = _safe_call(getattr(u_api, "GetProjectName", None))
            proj_path = self.host.current_project_path()
            if proj_path is None and proj_name == "NULL":
                proj_name = None
            unsaved = _safe_call(getattr(u_api, "CheckZPRJForUnsavedChanges", None))
        return {
            "project_name": str(proj_name) if proj_name else "Untitled",
            "project_path": str(proj_path) if proj_path else None,
            "has_unsaved_changes": bool(unsaved) if isinstance(unsaved, bool) else None,
        }

    def compute_composite_revision(
        self,
        *,
        project_meta: dict[str, Any] | None = None,
        avatars: list[dict[str, Any]] | None = None,
        patterns: list[dict[str, Any]] | None = None,
        fabrics: list[dict[str, Any]] | None = None,
        seamlines: list[dict[str, Any]] | None = None,
    ) -> str:
        p_meta = project_meta if project_meta is not None else self._collect_project_meta()
        av_list = avatars if avatars is not None else self._collect_avatars_snapshot()
        pat_list = patterns if patterns is not None else self._collect_patterns_snapshot()
        fab_list = fabrics if fabrics is not None else self._collect_fabrics_snapshot(pat_list)
        seam_list = seamlines if seamlines is not None else self._collect_seamlines_snapshot()

        observable = {
            "instance_id": self.instance_id,
            "project_name": p_meta.get("project_name"),
            "project_path": p_meta.get("project_path"),
            "avatars": av_list,
            "patterns": pat_list,
            "fabrics": fab_list,
            "seamlines": seam_list,
        }
        canonical = json.dumps(
            observable, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        digest12 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
        return f"g{self.instance_gen}:p{self.project_gen}:s{self.write_seq}:{digest12}"

    def _resolve_target_pattern(
        self,
        patterns: list[dict[str, Any]],
        *,
        pattern_name: str | None,
        pattern_index: int | None,
    ) -> dict[str, Any]:
        if pattern_name is not None and pattern_name.strip():
            target_nm = pattern_name.strip()
            matches = [p for p in patterns if p["name"] == target_nm]
            if not matches:
                raise BridgeMethodError(
                    ERR_PATTERN_NOT_FOUND,
                    f"Pattern '{target_nm}' was not found in the active scene.",
                    suggestion="Call md_get_scene_summary to inspect current pattern names and indices.",
                )
            if len(matches) > 1 and pattern_index is None:
                raise BridgeMethodError(
                    ERR_AMBIGUOUS_PATTERN_NAME,
                    f"Multiple patterns share the name '{target_nm}' (indices {[m['index'] for m in matches]}).",
                    suggestion="Pass explicit pattern_index alongside pattern_name to disambiguate.",
                )
            if pattern_index is not None:
                exact = [m for m in matches if m["index"] == pattern_index]
                if not exact:
                    raise BridgeMethodError(
                        ERR_PATTERN_NOT_FOUND,
                        f"Pattern '{target_nm}' does not match pattern_index={pattern_index}.",
                        suggestion="Refresh scene state via md_get_scene_summary.",
                    )
                return exact[0]
            return matches[0]

        if pattern_index is not None:
            if 0 <= pattern_index < len(patterns):
                return patterns[pattern_index]
            raise BridgeMethodError(
                ERR_PATTERN_NOT_FOUND,
                f"pattern_index={pattern_index} is out of range (pattern_count={len(patterns)}).",
                suggestion="Call md_get_scene_summary to inspect valid indices.",
            )

        raise BridgeMethodError(
            ERR_PATTERN_NOT_FOUND,
            "Either pattern_name or pattern_index must be specified.",
        )

    def _export_pattern_json_temp(self) -> Any | None:
        """Read 2D pattern topology via ExportPatternJSON on MD 2025.x if supported."""
        cap = self.capabilities.capabilities.get("pattern_json_2025", {})
        if not tier_at_least(cap.get("tier", ""), "RUNTIME_VISIBLE"):
            return None
        p_api = self.host.get("pattern_api")
        if p_api is None:
            return None
        fn = getattr(p_api, "ExportPatternJSON", None)
        if not callable(fn):
            return None

        inst_dir = self.operations.runtime_dir
        tmp_json = inst_dir / f"pattern_readback_{uuid.uuid4().hex[:10]}.json"
        try:
            res = fn(str(tmp_json))
            if res is False or not tmp_json.is_file() or tmp_json.stat().st_size == 0:
                return None
            parsed = json.loads(tmp_json.read_text(encoding="utf-8", errors="replace"))
            self.capabilities.mark_verified(
                "pattern_json_2025", "Verified ExportPatternJSON readback."
            )
            return parsed
        except Exception:
            return None
        finally:
            try:
                if tmp_json.exists():
                    tmp_json.unlink()
            except OSError:
                pass

    def _handle_ping(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {
            "pong": True,
            "instance_id": self.instance_id,
            "instance_gen": self.instance_gen,
            "timestamp": time.time(),
        }

    def _handle_get_status(self, _params: dict[str, Any]) -> dict[str, Any]:
        proj_meta = self._collect_project_meta()
        revision_error = None
        try:
            rev = self.compute_composite_revision(project_meta=proj_meta)
        except BridgeMethodError as exc:
            rev = None
            revision_error = exc.message
        pump_info = self._pump_diagnostics_fn() if callable(self._pump_diagnostics_fn) else None
        return {
            "instance_id": self.instance_id,
            "instance_gen": self.instance_gen,
            "pid": os.getpid(),
            "uptime_sec": round(time.time() - self.started_at, 2),
            "requests_handled": self.requests_handled,
            "project": proj_meta,
            "revision": rev,
            "revision_error": revision_error,
            "revision_blind_spots": [
                "Pure 3D cloth vertex micro-drags without pattern/seam/arrangement/property changes are not hashed by default to avoid O(V) main-thread stalls."
            ],
            "active_operation_id": self.operations.active_operation_id(),
            "checkpoints": self.checkpoints.list_checkpoints(),
            "capability_matrix": self.capabilities.to_dict(),
            # Discovery only. Never run global fastening actions as a probe.
            "button_api_symbols": {
                key: callable(getattr(self.host.get("utility_api"), key, None))
                for key in (
                    "CreateButtonholesForButtonHeads",
                    "FastenButtons",
                    "UnfastenAllButtons",
                    "GetButtonPairInfoAsJson",
                )
            },
            "timer_pump": pump_info,
            "policy": self.policy.to_public_summary(),
        }

    def _handle_operation_status(self, params: dict[str, Any]) -> dict[str, Any]:
        op_id = str(params.get("operation_id", "")).strip()
        if not op_id:
            return {
                "active_operation_id": self.operations.active_operation_id(),
                "has_active_job": self.operations.has_active_job,
            }
        return self.operations.get_status(op_id)

    def _handle_operation_cancel(self, params: dict[str, Any]) -> dict[str, Any]:
        op_id_raw = params.get("operation_id")
        op_id = str(op_id_raw).strip() if op_id_raw else None
        return self.operations.request_cancel(op_id, reason="ipc_cancel_request")

    def _handle_scene_summary(self, _params: dict[str, Any]) -> dict[str, Any]:
        proj_meta = self._collect_project_meta()
        avatars = self._collect_avatars_snapshot()
        patterns = self._collect_patterns_snapshot()
        fabrics = self._collect_fabrics_snapshot(patterns)
        seamlines = self._collect_seamlines_snapshot()
        if self.host.get("pattern_api") is not None:
            self.capabilities.mark_verified(
                "scene_summary_read", "Verified live scene summary readback."
            )
        rev = self.compute_composite_revision(
            project_meta=proj_meta,
            avatars=avatars,
            patterns=patterns,
            fabrics=fabrics,
            seamlines=seamlines,
        )
        ambiguous_names = sorted({p["name"] for p in patterns if p["ambiguous_name"]})
        return {
            "instance_id": self.instance_id,
            "revision": rev,
            "project": proj_meta,
            "avatar_count": len(avatars),
            "avatars": avatars,
            "pattern_count": len(patterns),
            "ambiguous_pattern_names": ambiguous_names,
            "patterns": patterns,
            "fabric_count": len(fabrics),
            "fabrics": fabrics,
            "seamline_group_count": len(seamlines),
            "seamline_groups": seamlines,
        }

    def _handle_pattern_inspect(self, params: dict[str, Any]) -> dict[str, Any]:
        patterns = self._collect_patterns_snapshot()
        pat_name = params.get("pattern_name")
        pat_idx = params.get("pattern_index")
        target = self._resolve_target_pattern(
            patterns,
            pattern_name=str(pat_name) if pat_name is not None else None,
            pattern_index=int(pat_idx) if pat_idx is not None else None,
        )
        idx = target["index"]
        p_api = self.host.get("pattern_api")

        pat_info_raw = None
        pat_input_raw = None
        if p_api is not None:
            pat_info_raw = _safe_call(getattr(p_api, "GetPatternInformationW", None), idx)
            if pat_info_raw is None:
                pat_info_raw = _safe_call(getattr(p_api, "GetPatternInformation", None), idx)
            pat_input_raw = _safe_call(getattr(p_api, "GetPatternInputInformationW", None), idx)
            if pat_input_raw is None:
                pat_input_raw = _safe_call(getattr(p_api, "GetPatternInputInformation", None), idx)
            if pat_info_raw is not None or target["line_lengths_mm"]:
                self.capabilities.mark_verified(
                    "pattern_info_readback", "Verified pattern detail readback."
                )

        edges = [
            {"line_index": e_idx, "arc_length_mm": length}
            for e_idx, length in enumerate(target["line_lengths_mm"])
        ]

        rev = self.compute_composite_revision(patterns=patterns)
        return {
            "instance_id": self.instance_id,
            "revision": rev,
            "pattern": target,
            "edges": edges,
            "host_pattern_information": _try_parse_json(pat_info_raw),
            "host_pattern_input_information": _try_parse_json(pat_input_raw),
        }

    def _handle_seamline_list(self, params: dict[str, Any]) -> dict[str, Any]:
        patterns = self._collect_patterns_snapshot()
        seamlines = self._collect_seamlines_snapshot()
        pat_name = params.get("pattern_name")
        pat_idx = params.get("pattern_index")
        filtered_for_pattern: dict[str, Any] | None = None
        if pat_name is not None or pat_idx is not None:
            target = self._resolve_target_pattern(
                patterns,
                pattern_name=str(pat_name) if pat_name is not None else None,
                pattern_index=int(pat_idx) if pat_idx is not None else None,
            )
            filtered_for_pattern = {
                "pattern_index": target["index"],
                "pattern_name": target["name"],
                "seamline_groups": target["seamline_groups"],
            }

        rev = self.compute_composite_revision(patterns=patterns, seamlines=seamlines)
        matches = seamlines
        if filtered_for_pattern is not None:
            ids = set(filtered_for_pattern["seamline_groups"])
            matches = [
                group for group in seamlines if group["index"] in ids or group["name"] in ids
            ]
        return {
            "instance_id": self.instance_id,
            "revision": rev,
            "total_seamline_groups": len(seamlines),
            "seamline_groups": matches,
            "pattern_filter": filtered_for_pattern,
        }

    def _handle_fabric_list(self, params: dict[str, Any]) -> dict[str, Any]:
        patterns = self._collect_patterns_snapshot()
        fabrics = self._collect_fabrics_snapshot(patterns)
        rev = self.compute_composite_revision(patterns=patterns, fabrics=fabrics)
        total_fabrics = len(fabrics)
        assigned_map: dict[int, list[str]] = {}
        for pat in patterns:
            f_idx = pat.get("fabric_index")
            if isinstance(f_idx, int):
                assigned_map.setdefault(f_idx, []).append(pat["name"] or f"Pattern_{pat['index']}")

        for fab in fabrics:
            fab["assigned_patterns"] = assigned_map.get(fab["index"], [])

        if params.get("fabric_index") is not None:
            req_idx = int(params["fabric_index"])
            matched = [f for f in fabrics if f["index"] == req_idx]
            if not matched:
                raise BridgeMethodError(
                    ERR_FABRIC_NOT_FOUND,
                    f"fabric_index={req_idx} does not exist (fabric_count={len(fabrics)}).",
                )
            fabrics = matched

        if params.get("include_details"):
            api = self.host.get("fabric_api")
            for fabric in fabrics:
                details = {}
                for base in ("GetFabricInfo", "GetFabricInformation"):
                    for suffix in ("W", ""):
                        value = _safe_call(getattr(api, base + suffix, None), fabric["index"])
                        if value is not None and value != "":
                            details[base] = _try_parse_json(value)
                            break
                fabric["host_details"] = details or None

        return {
            "instance_id": self.instance_id,
            "revision": rev,
            "scene_fabric_count": total_fabrics,
            "scene_fabrics": fabrics,
            "asset_roots": [str(root) for root in self.policy.read_only_asset_roots]
            if params.get("include_builtin_presets")
            else [],
        }

    def _handle_arrangement_list(self, _params: dict[str, Any]) -> dict[str, Any]:
        p_api = self.host.get("pattern_api")
        arr_points: Any = []
        if p_api is not None and callable(getattr(p_api, "GetArrangementList", None)):
            arr_points = _safe_call(p_api.GetArrangementList)
            if isinstance(arr_points, list):
                self.capabilities.mark_verified(
                    "arrangement_3d", "Verified GetArrangementList readback."
                )
        patterns = self._collect_patterns_snapshot()
        pattern_arrangements = [
            {
                "pattern_index": p["index"],
                "pattern_name": p["name"],
                "arrangement": p["arrangement"],
            }
            for p in patterns
        ]
        rev = self.compute_composite_revision(patterns=patterns)
        return {
            "instance_id": self.instance_id,
            "revision": rev,
            "arrangement_point_count": len(arr_points) if isinstance(arr_points, list) else 0,
            "arrangement_points": arr_points if isinstance(arr_points, list) else [],
            "pattern_arrangements": pattern_arrangements,
        }

    def _handle_view_capture(self, params: dict[str, Any]) -> dict[str, Any]:
        include_2d = bool(params.get("include_2d", True))
        include_3d = bool(params.get("include_3d", True))
        req_views = params.get("views_3d", list(STANDARD_CAMERA_VIEWS))
        if not isinstance(req_views, list) or not 1 <= len(req_views) <= 4:
            raise BridgeMethodError(ERR_PREVIEW_UNAVAILABLE, "Expected one to four views.")
        view_names = [str(name).lower() for name in req_views]
        if (
            len(set(view_names)) != len(view_names)
            or set(view_names) - STANDARD_CAMERA_VIEWS.keys()
        ):
            raise BridgeMethodError(ERR_PREVIEW_UNAVAILABLE, "Unknown or duplicate view name.")
        inst_dir = self.operations.runtime_dir
        capture_id = params.get("capture_id")
        if capture_id is not None:
            if not isinstance(capture_id, str) or not capture_id.isalnum() or len(capture_id) != 32:
                raise PolicyViolationError("Invalid capture identifier.")
            base_runtime = inst_dir.resolve()
            cand_dir = inst_dir / f"capture_{capture_id}"
            if (
                cand_dir.is_symlink()
                or not cand_dir.is_dir()
                or cand_dir.resolve().parent != base_runtime
            ):
                raise PolicyViolationError("Missing private capture folder.")
            inst_dir = cand_dir.resolve()
        patterns = self._collect_patterns_snapshot()
        seamlines = self._collect_seamlines_snapshot()
        p_api = self.host.get("pattern_api")

        payload_2d: dict[str, Any] | None = None
        if include_2d:
            pattern_json = self._export_pattern_json_temp()
            per_pattern_info: list[dict[str, Any]] = []
            for pat in patterns:
                idx = pat["index"]
                p_info = None
                p_input = None
                if p_api is not None:
                    p_info = _safe_call(getattr(p_api, "GetPatternInformationW", None), idx)
                    if p_info is None:
                        p_info = _safe_call(getattr(p_api, "GetPatternInformation", None), idx)
                    p_input = _safe_call(getattr(p_api, "GetPatternInputInformationW", None), idx)
                    if p_input is None:
                        p_input = _safe_call(
                            getattr(p_api, "GetPatternInputInformation", None), idx
                        )
                per_pattern_info.append(
                    {
                        "summary": pat,
                        "pattern_information": _try_parse_json(p_info),
                        "pattern_input_information": _try_parse_json(p_input),
                    }
                )

            # Check MD 2026.1+ ExportSnapshot2D as well if present
            native_2d_path: str | None = None
            e_api = self.host.get("export_api")
            snap2d_fn = getattr(e_api, "ExportSnapshot2D", None) if e_api is not None else None
            if callable(snap2d_fn):
                target_2d = inst_dir / f"snap2d_{uuid.uuid4().hex[:8]}.png"
                res2d = _safe_call(snap2d_fn, str(target_2d), 0)
                if isinstance(res2d, list) and res2d:
                    cand = Path(str(res2d[0]))
                    if (
                        cand.resolve().parent == inst_dir
                        and cand.is_file()
                        and cand.stat().st_size > 0
                    ):
                        native_2d_path = str(cand)
                        self.capabilities.mark_verified(
                            "view_2d_snapshot_2026", "Verified ExportSnapshot2D."
                        )

            payload_2d = {
                "export_pattern_json": pattern_json,
                "patterns_readback": per_pattern_info,
                "native_snapshot_2d_path": native_2d_path,
            }

        views_3d: dict[str, dict[str, Any]] = {}
        camera_switched = False
        if include_3d:
            views_3d, camera_switched = capture_views(
                self.host, self.capabilities, inst_dir, view_names
            )

        rev = self.compute_composite_revision(patterns=patterns, seamlines=seamlines)
        return {
            "instance_id": self.instance_id,
            "revision": rev,
            "camera_temporarily_switched_and_restored": camera_switched,
            "data_2d": payload_2d,
            "views_3d": views_3d,
        }
