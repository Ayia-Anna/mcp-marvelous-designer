"""Runtime capability probing and wide-character (*W) API dispatch adapter.

Tracks four explicit maturity levels per capability:
- STATIC_SYMBOL: Found only in docs/binary scan, not present at runtime.
- RUNTIME_VISIBLE: Module imported and callable attribute exists at runtime.
- CALL_SUCCEEDED: Invoked cleanly at runtime without exception or modal hang.
- READBACK_VERIFIED: Effect verified via independent readback or output artifact.
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass, field
from typing import Any

TIER_UNAVAILABLE = "UNAVAILABLE"
TIER_STATIC_SYMBOL = "STATIC_SYMBOL"
TIER_RUNTIME_VISIBLE = "RUNTIME_VISIBLE"
TIER_CALL_SUCCEEDED = "CALL_SUCCEEDED"
TIER_READBACK_VERIFIED = "READBACK_VERIFIED"

_TIER_ORDER = {
    TIER_UNAVAILABLE: 0,
    TIER_STATIC_SYMBOL: 1,
    TIER_RUNTIME_VISIBLE: 2,
    TIER_CALL_SUCCEEDED: 3,
    TIER_READBACK_VERIFIED: 4,
}

MD_MODULE_NAMES = (
    "import_api",
    "export_api",
    "pattern_api",
    "fabric_api",
    "utility_api",
    "ApiTypes",
    "gui_api",
    "rest_api",
)


def tier_at_least(current: str, minimum: str) -> bool:
    return _TIER_ORDER.get(current, 0) >= _TIER_ORDER.get(minimum, 0)


@dataclass
class HostModules:
    """Container for Marvelous Designer embedded Python API modules (or test doubles)."""

    modules: dict[str, Any] = field(default_factory=dict)
    import_errors: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load_from_host(cls) -> HostModules:
        mods: dict[str, Any] = {}
        errs: dict[str, str] = {}
        for name in MD_MODULE_NAMES:
            try:
                mods[name] = importlib.import_module(name)
            except Exception as exc:
                errs[name] = f"{type(exc).__name__}: {exc}"
        return cls(modules=mods, import_errors=errs)

    def get(self, name: str) -> Any | None:
        return self.modules.get(name)

    def current_project_path(self) -> str | None:
        """MD 2025.1 reports a literal NULL for a new, unnamed document."""
        api = self.get("utility_api")
        for name in ("GetProjectFilePathW", "GetProjectFilePath"):
            getter = getattr(api, name, None)
            if not callable(getter):
                continue
            try:
                value = getter()
            except Exception:
                continue
            if value is not None:
                return str(value) if value and value != "NULL" else None
        return None

    def has_func(self, mod_name: str, func_name: str, *, allow_wide: bool = True) -> bool:
        mod = self.modules.get(mod_name)
        if mod is None:
            return False
        if allow_wide and callable(getattr(mod, f"{func_name}W", None)):
            return True
        return callable(getattr(mod, func_name, None))

    def resolve_func(
        self, mod_name: str, base_name: str, *, prefer_wide: bool = True
    ) -> tuple[Any, str]:
        mod = self.modules.get(mod_name)
        if mod is None:
            raise AttributeError(f"Host module '{mod_name}' is not available.")
        candidates = (
            (f"{base_name}W", base_name)
            if (prefer_wide and os.name == "nt")
            else (base_name, f"{base_name}W")
        )
        for cand in candidates:
            fn = getattr(mod, cand, None)
            if callable(fn):
                return fn, cand
        raise AttributeError(f"Neither '{base_name}W' nor '{base_name}' exists on '{mod_name}'.")

    def call_path_api(self, mod_name: str, base_name: str, path: str, *extra_args: Any) -> Any:
        """Normalize file path and prefer wide-character (*W) API overload on Windows."""
        norm_path = os.path.abspath(path)
        fn, resolved_name = self.resolve_func(mod_name, base_name, prefer_wide=True)
        # Special guard: ExportZPrjW in MD 2025.1 only accepts (path, bCreateThumbnail), not (path,)
        if resolved_name == "ExportZPrjW" and len(extra_args) == 0:
            extra_args = (False,)
        return fn(norm_path, *extra_args)


@dataclass
class CapabilityMatrix:
    host_version: str = "unknown"
    major_version: int | None = None
    minor_version: int | None = None
    patch_version: int | None = None
    available_modules: list[str] = field(default_factory=list)
    missing_modules: dict[str, str] = field(default_factory=dict)
    capabilities: dict[str, dict[str, Any]] = field(default_factory=dict)

    def set_tier(
        self, key: str, tier: str, *, detail: str = "", functions: list[str] | None = None
    ) -> None:
        existing = self.capabilities.get(key)
        if existing and _TIER_ORDER.get(existing.get("tier", ""), 0) > _TIER_ORDER.get(tier, 0):
            return
        self.capabilities[key] = {
            "tier": tier,
            "detail": detail,
            "functions": functions or (existing.get("functions", []) if existing else []),
        }

    def mark_verified(self, key: str, detail: str = "") -> None:
        entry = self.capabilities.setdefault(
            key, {"tier": TIER_UNAVAILABLE, "detail": "", "functions": []}
        )
        entry["tier"] = TIER_READBACK_VERIFIED
        if detail:
            entry["detail"] = detail

    def mark_call_succeeded(self, key: str, detail: str = "") -> None:
        entry = self.capabilities.setdefault(
            key, {"tier": TIER_UNAVAILABLE, "detail": "", "functions": []}
        )
        if _TIER_ORDER.get(entry["tier"], 0) < _TIER_ORDER[TIER_CALL_SUCCEEDED]:
            entry["tier"] = TIER_CALL_SUCCEEDED
        if detail:
            entry["detail"] = detail

    def to_dict(self) -> dict[str, Any]:
        return {
            "host_version": self.host_version,
            "version_tuple": [self.major_version, self.minor_version, self.patch_version],
            "available_modules": list(self.available_modules),
            "missing_modules": dict(self.missing_modules),
            "capabilities": dict(self.capabilities),
        }


def probe_capabilities(host: HostModules) -> CapabilityMatrix:
    """Perform non-destructive runtime capability inspection on loaded MD modules."""
    matrix = CapabilityMatrix(
        available_modules=sorted(host.modules.keys()),
        missing_modules=dict(host.import_errors),
    )

    u_api = host.get("utility_api")
    if u_api is not None:
        try:
            maj = (
                u_api.GetMajorVersion()
                if callable(getattr(u_api, "GetMajorVersion", None))
                else None
            )
            mnr = (
                u_api.GetMinorVersion()
                if callable(getattr(u_api, "GetMinorVersion", None))
                else None
            )
            pat = (
                u_api.GetPatchVersion()
                if callable(getattr(u_api, "GetPatchVersion", None))
                else None
            )
            matrix.major_version = int(maj) if maj is not None else None
            matrix.minor_version = int(mnr) if mnr is not None else None
            matrix.patch_version = int(pat) if pat is not None else None
            if maj is not None:
                parts = [str(maj)]
                if mnr is not None:
                    parts.append(str(mnr))
                if pat is not None:
                    parts.append(str(pat))
                matrix.host_version = ".".join(parts)
        except Exception:
            pass

    feature_specs: list[tuple[str, str, list[tuple[str, str]]]] = [
        (
            "project_checkpoint_zprj",
            "Full .zprj project checkpoint save and restore",
            [("export_api", "ExportZPrj"), ("import_api", "ImportZprj")],
        ),
        (
            "scene_summary_read",
            "Read-only pattern, avatar, fabric, and seamline enumeration",
            [("pattern_api", "GetPatternPieceName"), ("fabric_api", "GetFabricCount")],
        ),
        (
            "pattern_info_readback",
            "In-memory pattern geometry and line length readback",
            [("pattern_api", "GetPatternInformation"), ("pattern_api", "GetLineLength")],
        ),
        (
            "pattern_json_2025",
            "MD 2025.x ExportPatternJSON / ImportPatternJSON (deprecated in 2026.1+)",
            [("pattern_api", "ExportPatternJSON"), ("pattern_api", "ImportPatternJSON")],
        ),
        (
            "pattern_cpx_2026",
            "MD 2026.1+ binary ExportPatternCPX / ImportPatternCPX",
            [("pattern_api", "ExportPatternCPX"), ("pattern_api", "ImportPatternCPX")],
        ),
        (
            "pattern_authoring",
            "2D pattern creation from points and property editing",
            [
                ("pattern_api", "CreatePatternWithPoints"),
                ("pattern_api", "SetParticleDistanceOfPattern"),
            ],
        ),
        (
            "seamline_authoring",
            "Whole-edge seamline pair group creation and readback",
            [("pattern_api", "AddSeamlinePairGroup"), ("pattern_api", "GetSeamlinePairGroupCount")],
        ),
        (
            "arrangement_3d",
            "Avatar 3D arrangement point listing and pattern placement",
            [("pattern_api", "GetArrangementList"), ("pattern_api", "SetArrangement")],
        ),
        (
            "fabric_pbr_maps",
            "Fabric loading (.zfab) and PBR texture channel assignment",
            [("fabric_api", "AddFabric"), ("fabric_api", "SetBaseTextureMapImageGivenFilePath")],
        ),
        (
            "substance_sbsar",
            "Direct Substance .sbsar import and preset/resolution control",
            [("fabric_api", "ImportSubstanceFile"), ("fabric_api", "SetSubstancePreset")],
        ),
        (
            "simulation_chunked",
            "Stepped cloth physics simulation and arrangement reset",
            [("utility_api", "Simulate"), ("utility_api", "ResetClothArrangement")],
        ),
        (
            "wind_controller",
            "Wind controller settings via WindControllerOptions",
            [
                ("utility_api", "GetWindControllerSettings"),
                ("utility_api", "SetWindControllerSettings"),
            ],
        ),
        (
            "view_3d_thumbnail_cam",
            "MD 2025.1 silent 3D camera viewpoint switch + ExportThumbnail3D",
            [("utility_api", "SetCamViewPoint"), ("export_api", "ExportThumbnail3D")],
        ),
        (
            "view_3d_std_2026",
            "MD 2026.1+ direct ExportStdViewImage / ExportTurntableImages",
            [("export_api", "ExportStdViewImage")],
        ),
        (
            "view_2d_snapshot_2026",
            "MD 2026.1+ direct ExportSnapshot2D",
            [("export_api", "ExportSnapshot2D")],
        ),
        (
            "export_3d_formats",
            "Silent 3D mesh export (OBJ, FBX, USD, Alembic, glTF)",
            [("export_api", "ExportOBJ"), ("export_api", "ExportFBX"), ("export_api", "ExportUSD")],
        ),
        (
            "gui_api_panel",
            "Native dockable panel via gui_api (not yet shipped in MD 2025.1 / 2026.1)",
            [("gui_api", "CreateDockPanel")],
        ),
    ]

    for key, desc, reqs in feature_specs:
        matched_fns: list[str] = []
        all_found = True
        for mod_name, fn_name in reqs:
            if host.has_func(mod_name, fn_name, allow_wide=True):
                _, resolved = host.resolve_func(mod_name, fn_name, prefer_wide=True)
                matched_fns.append(f"{mod_name}.{resolved}")
            else:
                all_found = False

        # Note: MD 2026.1 deprecates ExportPatternJSON (always returns False) when ExportPatternCPX exists
        if (
            key == "pattern_json_2025"
            and all_found
            and host.has_func("pattern_api", "ExportPatternCPX")
        ):
            matrix.set_tier(
                key,
                TIER_UNAVAILABLE,
                detail="Deprecated in MD 2026.1+ (ExportPatternCPX detected; JSON API returns False).",
                functions=matched_fns,
            )
            continue

        if all_found:
            matrix.set_tier(key, TIER_RUNTIME_VISIBLE, detail=desc, functions=matched_fns)
        else:
            matrix.set_tier(
                key, TIER_UNAVAILABLE, detail=f"Missing required runtime functions for: {desc}"
            )

    return matrix
