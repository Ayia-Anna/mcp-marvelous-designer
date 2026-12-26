"""Host-side mesh capture and checkpointed imports of privately staged OBJ sheets."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from .errors import (
    ERR_GEOMETRY_INVALID,
    ERR_STALE_TARGET,
    ERR_UNSUPPORTED_CAPABILITY,
    BridgeMethodError,
)
from .operations import ChunkedJob
from .sheet_geometry import MAX_BATCH_BYTES, MAX_OBJ_BYTES, MAX_SHEETS, sheet_obj


def _manifest_files(root, key, entries, target):
    """Use a fixed path scheme. Copy the exact inspected bytes into a host-owned directory."""
    if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{32}", key):
        raise ValueError("Invalid private transfer ID.")
    folder = root / ("sheets_" + key)
    if folder.is_symlink() or folder.resolve() != folder or not folder.is_dir():
        raise ValueError("Invalid private transfer directory.")
    total = 0
    files = []
    for i, entry in enumerate(entries):
        size = entry.get("size")
        if (
            set(entry) != {"name", "size", "sha256"}
            or type(size) is not int
            or not 0 < size <= MAX_OBJ_BYTES
        ):
            raise ValueError("Invalid sheet manifest entry.")
        total += size
        if total > MAX_BATCH_BYTES:
            raise ValueError("Split the ring into smaller batches.")
        path = folder / f"{i}.obj"
        if (
            path.is_symlink()
            or path.resolve() != path
            or not path.is_file()
            or path.stat().st_nlink != 1
            or path.stat().st_size != size
        ):
            raise ValueError("Invalid staged sheet.")
        with path.open("rb") as stream:
            blob = stream.read(size + 1)
        if len(blob) != size or hashlib.sha256(blob).hexdigest() != entry["sha256"]:
            raise ValueError("Sheet changed after preparation.")
        # Only the server serializer's numeric v, vt and f subset. No material,
        # inclusion or external resources can be requested from the OBJ.
        if (
            not blob.startswith(b"o Sheet\nv ")
            or not blob.endswith(b"\n")
            or blob[8:].translate(None, b"0123456789 .-\n/vtf")
            or b"\nvt " not in blob
            or b"\nf " not in blob
        ):
            raise ValueError("Unexpected OBJ contents.")
        checked = target / f"{i}.obj"
        with checked.open("xb") as stream:
            stream.write(blob)
        files.append(checked)
    return files


def _validate_names(entries, patterns):
    if not isinstance(entries, list) or not 1 <= len(entries) <= MAX_SHEETS:
        raise ValueError(f"Supply 1..{MAX_SHEETS} staged sheets.")
    names = {p["name"] for p in patterns}
    for entry in entries:
        name = entry.get("name") if isinstance(entry, dict) else None
        if (
            not isinstance(name, str)
            or not name
            or name.strip() != name
            or not name.isprintable()
            or len(name) > 96
            or name in names
        ):
            raise ValueError("Use unique short sheet names.")
        names.add(name)


class SpatialMixin:
    def _surface_capture(self, params):
        self._guard_not_busy()
        source = params.get("source")
        key = params.get("capture_id")
        if (
            source not in ("avatar", "garment")
            or not isinstance(key, str)
            or not re.fullmatch("[0-9a-f]{32}", key)
        ):
            raise BridgeMethodError(ERR_GEOMETRY_INVALID, "Expected capture ID and surface source.")
        rev = self.compute_composite_revision()
        self._verify_expected_revision(params, current_revision=rev, required=True)
        export = getattr(self.host.get("export_api"), "ExportOBJW", None)
        cls = getattr(self.host.get("ApiTypes"), "ImportExportOption", None)
        if not callable(export) or not callable(cls):
            raise BridgeMethodError(ERR_UNSUPPORTED_CAPABILITY, "OBJ export unavailable.")
        opt = cls()
        opt.bExportAvatar = source == "avatar"
        opt.bExportGarment = source == "garment"
        opt.bExportFabric = False
        opt.bThin = True
        opt.bSingleObject = True
        opt.scale = 1.0
        root = self.operations.runtime_dir
        folder = root / ("surface_" + key)
        # A read retry after a lost response must take a new sample, even if
        # the host revision did not change during a 3D-only drag.
        if folder.exists() and "retry_capture_id" in params:
            key = params["retry_capture_id"]
            if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{32}", key):
                raise BridgeMethodError(ERR_GEOMETRY_INVALID, "Invalid retry capture ID.")
            folder = root / ("surface_" + key)
        folder.mkdir(exist_ok=False)
        path = folder / "surface.obj"
        result = export(str(path), opt)
        if not result or not path.is_file() or path.is_symlink() or not path.stat().st_size:
            raise BridgeMethodError(
                ERR_GEOMETRY_INVALID, "No surface OBJ. Check source visibility and export support."
            )
        return dict(revision=rev, source=source, capture_id=key, size=path.stat().st_size)

    def _sheet_loader(self):
        load = getattr(self.host.get("import_api"), "ImportOBJW", None)
        cls = getattr(self.host.get("ApiTypes"), "ImportExportOption", None)
        api = self.host.get("pattern_api")
        if not all(
            callable(fn)
            for fn in (
                load,
                cls,
                getattr(api, "SetPatternPieceName", None),
                getattr(api, "GetPatternPieceName", None),
            )
        ):
            raise BridgeMethodError(ERR_UNSUPPORTED_CAPABILITY, "Garment import unavailable.")

        def append(path, name, index):
            opt = cls()
            opt.bAdd = True
            opt.ImportObjectType = 2
            opt.bTrace2DPatternsUVMap = True
            opt.bAutoTranslate = False
            opt.scale = 1.0
            # Some versions return False after a successful trace. Verify
            # exactly one appended pattern, name, area and topology instead.
            ok = load(str(path), opt)
            if self._get_pattern_count(api) != index + 1:
                raise ValueError("Expected exactly one new pattern per sheet.")
            api.SetPatternPieceName(index, name)
            if api.GetPatternPieceName(index) != name:
                raise ValueError("Sheet name readback failed.")
            return bool(ok)

        return append

    def _sheet_results(self, patterns, counts, entries, outcomes):
        after = self._collect_patterns_snapshot()
        expected = [p["name"] for p in patterns] + [item["name"] for item in entries]
        if (
            len(self._collect_avatars_snapshot()) != counts["avatar_count"]
            or [p["name"] for p in after] != expected
        ):
            raise ValueError("OBJ import changed the scene unexpectedly.")
        results = []
        for piece, ok in zip(after[len(patterns) :], outcomes, strict=True):
            if piece["line_count"] < 3 or not 0 < (piece.get("area_mm2") or 0) < math.inf:
                raise ValueError("Invalid traced pattern area or outline.")
            results.append(
                dict(
                    pattern_name=piece["name"],
                    host_return=ok,
                    pattern_area_mm2=piece["area_mm2"],
                    edge_lengths_mm=piece["line_lengths_mm"],
                    verified_3d=False,
                )
            )
        return results

    def _sheet_import(self, params):
        """Compatibility path for older servers sending a single XYZUV grid."""

        def execute(revision):
            patterns = self._collect_patterns_snapshot()
            append = self._sheet_loader()
            entries = [dict(name=params.get("name"))]
            try:
                _validate_names(entries, patterns)
                obj = sheet_obj(params)
            except ValueError as exc:
                raise BridgeMethodError(ERR_GEOMETRY_INVALID, str(exc)) from exc
            counts = self._snapshot_counts(patterns=patterns)
            with TemporaryDirectory(dir=self.operations.runtime_dir) as tmp:
                path = Path(tmp) / "sheet.obj"
                path.write_text(obj, encoding="ascii")
                backup = self.checkpoints.create_checkpoint(
                    label="pre_spatial_sheet", source_revision=revision, snapshot_counts=counts
                )
                try:
                    self.write_seq += 1
                    ok = append(path, params["name"], len(patterns))
                    result = self._sheet_results(patterns, counts, entries, [ok])[0]
                    return dict(
                        **result,
                        revision=self.compute_composite_revision(),
                        checkpoint_id=backup.checkpoint_id,
                    )
                except Exception as exc:
                    raise BridgeMethodError(
                        ERR_GEOMETRY_INVALID, str(exc), data=self._rollback_after_failure(backup)
                    ) from exc

        return self._run_idempotent_mutation("garment.sheet", params, execute)

    def _sheet_batch_import(self, params):
        """One checkpoint per group. Trace at most one native sheet in each timer tick."""
        op = params.get("operation_id")
        if not isinstance(op, str) or not op.strip():
            raise BridgeMethodError(ERR_GEOMETRY_INVALID, "Missing sheet operation ID.")
        entries = params.get("sheets")
        try:
            _validate_names(entries, [])
        except ValueError as exc:
            raise BridgeMethodError(ERR_GEOMETRY_INVALID, str(exc)) from exc
        self._guard_not_busy()
        # Transfer location is ephemeral, content hashes carry the identity.
        rec, duplicate = self.operations.register_or_get(
            op,
            "garment.sheet_batch",
            {k: v for k, v in params.items() if k != "transfer_id"},
            total_steps=len(entries),
        )
        if duplicate:
            return rec.to_status_dict()
        tmp = None
        try:
            revision = self.compute_composite_revision()
            self._verify_expected_revision(params, current_revision=revision, required=True)
            patterns = self._collect_patterns_snapshot()
            _validate_names(entries, patterns)
            append = self._sheet_loader()
            counts = self._snapshot_counts(patterns=patterns)
            root = self.operations.runtime_dir
            tmp = TemporaryDirectory(dir=root, ignore_cleanup_errors=True)
            files = _manifest_files(root, params.get("transfer_id"), entries, Path(tmp.name))
            backup = self.checkpoints.create_checkpoint(
                label="pre_spatial_sheet", source_revision=revision, snapshot_counts=counts
            )
            expected = self.compute_composite_revision()
            outcomes = []
            touched = False
            stale = False

            def advance(r):
                nonlocal expected, touched, stale
                if self.compute_composite_revision() != expected:
                    stale = True
                    r.status = "failed"
                    r.error = dict(
                        code=ERR_STALE_TARGET[0],
                        error_type=ERR_STALE_TARGET[1],
                        message="Scene changed between sheet imports.",
                    )
                    return False
                i = r.completed_steps
                if not touched:
                    self.write_seq += 1
                    touched = True
                outcomes.append(append(files[i], entries[i]["name"], len(patterns) + i))
                r.completed_steps += 1
                expected = self.compute_composite_revision()
                return r.completed_steps < len(entries)

            def finish(r):
                try:
                    result = dict(checkpoint_id=backup.checkpoint_id)
                    if r.status == "succeeded":
                        try:
                            result.update(
                                sheets=self._sheet_results(patterns, counts, entries, outcomes),
                                revision=expected,
                            )
                        except Exception as exc:
                            r.status = "failed"
                            r.error = dict(error_type="GEOMETRY_INVALID", message=str(exc))
                    if r.status != "succeeded" and touched:
                        # Do not overwrite an intervening user's project or edits.
                        if stale or (
                            r.status == "cancelled"
                            and self.compute_composite_revision() != expected
                        ):
                            result.update(
                                rollback_status="skipped_scene_changed", inspect_before_retry=True
                            )
                        else:
                            result.update(self._rollback_after_failure(backup))
                    return dict(**result, **self.checkpoints.working_copy_notice())
                finally:
                    tmp.cleanup()

            self.operations.enqueue_chunked_job(
                ChunkedJob(record=rec, step_fn=advance, finalize_fn=finish)
            )
            return rec.to_status_dict()
        except Exception as exc:
            if tmp is not None:
                tmp.cleanup()
            err = (
                exc
                if isinstance(exc, BridgeMethodError)
                else BridgeMethodError(ERR_GEOMETRY_INVALID, str(exc))
            )
            rec.status = "failed"
            rec.error = dict(
                error_type=err.error_type,
                message=err.message,
                code=err.code,
                details=err.extra_data,
            )
            if err is exc:
                raise
            raise err from exc
