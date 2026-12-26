"""Host-side surface capture and bounded, single-sheet OBJ garment import."""

from __future__ import annotations

import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from .errors import ERR_GEOMETRY_INVALID, ERR_UNSUPPORTED_CAPABILITY, BridgeMethodError


def sheet_obj(params):
    """One structured grid, row-major, with independent flat UV coordinates in mm."""
    rows = params.get("rows")
    if not isinstance(rows, list) or not 2 <= len(rows) <= 4096 or not isinstance(rows[0], list):
        raise ValueError("Expected rows of XYZUV points.")
    n = len(rows[0])
    if not 2 <= n <= 512 or len(rows) * n > 60000:
        raise ValueError("Grid exceeds supported size.")
    lines = ["o Sheet"]
    tex = []
    faces = []
    for i, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != n:
            raise ValueError("Ragged sheet.")
        for j, p in enumerate(row):
            if (
                not isinstance(p, list)
                or len(p) != 5
                or not all(type(c) in (int, float) and -50000 < c < 50000 for c in p)
            ):
                raise ValueError("Invalid XYZUV point.")
            x, y, z, u, v = p
            lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
            tex.append(f"vt {u / 1000:.9f} {v / 1000:.9f}")
            if not i or not j:
                continue
            d = i * n + j + 1
            for tri in ((d - n - 1, d - n, d), (d - n - 1, d, d - 1)):
                a, b, c = [rows[(idx - 1) // n][(idx - 1) % n] for idx in tri]
                uv = (b[3] - a[3]) * (c[4] - a[4]) - (b[4] - a[4]) * (c[3] - a[3])
                ab = [b[k] - a[k] for k in range(3)]
                ac = [c[k] - a[k] for k in range(3)]
                cross = math.hypot(
                    *(ab[k] * ac[(k + 1) % 3] - ab[(k + 1) % 3] * ac[k] for k in range(3))
                )
                if min(cross, uv) < 0.001:
                    raise ValueError("Collapsed triangle or invalid UV winding.")
                faces.append("f " + " ".join(f"{idx}/{idx}" for idx in tri))
    return "\n".join(lines + tex + faces) + "\n"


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
        folder = self.operations.runtime_dir / ("surface_" + key)
        folder.mkdir(exist_ok=False)
        path = folder / "surface.obj"
        result = export(str(path), opt)
        if not result or not path.is_file() or path.is_symlink() or not path.stat().st_size:
            raise BridgeMethodError(
                ERR_GEOMETRY_INVALID, "No surface OBJ. Check source visibility and export support."
            )
        return dict(revision=rev, source=source, size=path.stat().st_size)

    def _sheet_import(self, params):
        def execute(revision):
            name = params.get("name")
            patterns = self._collect_patterns_snapshot()
            if (
                not isinstance(name, str)
                or not name.strip()
                or len(name) > 96
                or not name.isprintable()
                or any(p["name"] == name for p in patterns)
            ):
                raise BridgeMethodError(ERR_GEOMETRY_INVALID, "Use a unique sheet name.")
            load = getattr(self.host.get("import_api"), "ImportOBJW", None)
            cls = getattr(self.host.get("ApiTypes"), "ImportExportOption", None)
            api = self.host.get("pattern_api")
            if not all(
                callable(fn) for fn in (load, cls, getattr(api, "SetPatternPieceName", None))
            ):
                raise BridgeMethodError(ERR_UNSUPPORTED_CAPABILITY, "Garment import unavailable.")
            try:
                obj = sheet_obj(params)
            except ValueError as exc:
                raise BridgeMethodError(ERR_GEOMETRY_INVALID, str(exc)) from exc
            opt = cls()
            opt.bAdd = True
            opt.ImportObjectType = 2
            opt.bTrace2DPatternsUVMap = True
            opt.bAutoTranslate = False
            opt.scale = 1.0
            counts = self._snapshot_counts(patterns=patterns)
            with TemporaryDirectory(dir=self.operations.runtime_dir) as tmp:
                path = Path(tmp) / "sheet.obj"
                path.write_text(obj, encoding="ascii")
                backup = self.checkpoints.create_checkpoint(
                    label="pre_spatial_sheet", source_revision=revision, snapshot_counts=counts
                )
                try:
                    self.write_seq += 1
                    ok = load(str(path), opt)
                    after = self._collect_patterns_snapshot()
                    avatars = self._collect_avatars_snapshot()
                    if (
                        len(avatars) != counts["avatar_count"]
                        or len(after) != len(patterns) + 1
                        or after[-1]["line_count"] < 3
                        or not 0 < (after[-1].get("area_mm2") or 0) < math.inf
                        or [p["name"] for p in after[:-1]] != [p["name"] for p in patterns]
                    ):
                        raise ValueError(
                            f"OBJ garment readback failed: result={ok}, patterns={len(after)}, avatars={len(avatars)}."
                        )
                    # MD 2025.1.107 returns False even after a successful OBJ-to-garment import.
                    # Require a single valid appended pattern and verify its identity by readback.
                    api.SetPatternPieceName(len(patterns), name)
                    if api.GetPatternPieceName(len(patterns)) != name:
                        raise ValueError("Sheet name readback failed.")
                    return dict(
                        revision=self.compute_composite_revision(),
                        checkpoint_id=backup.checkpoint_id,
                        pattern_name=name,
                        host_return=bool(ok),
                        pattern_area_mm2=after[-1]["area_mm2"],
                        edge_lengths_mm=after[-1]["line_lengths_mm"],
                        verified_3d=False,
                    )
                except Exception as exc:
                    raise BridgeMethodError(
                        ERR_GEOMETRY_INVALID,
                        str(exc),
                        data=dict(checkpoint_id=backup.checkpoint_id, inspect_before_retry=True),
                    ) from exc

        return self._run_idempotent_mutation("garment.sheet", params, execute)
