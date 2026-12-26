"""Native standard-view and reversible thumbnail capture adapters."""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from typing import Any

from .capability_probe import CapabilityMatrix, HostModules
from .errors import ERR_PREVIEW_UNAVAILABLE, BridgeMethodError

# Standard MD camera viewpoint indices: Front=2, Right=4, Back=8, Left=6
STANDARD_CAMERA_VIEWS: dict[str, int] = {
    "front": 2,
    "right": 4,
    "back": 8,
    "left": 6,
}


def _capture_metadata(path: Path, folder: Path, index: int, source: str) -> dict[str, Any]:
    if (
        path.resolve().parent != folder
        or path.is_symlink()
        or not path.is_file()
        or path.stat().st_size == 0
    ):
        raise BridgeMethodError(
            ERR_PREVIEW_UNAVAILABLE, f"{source} returned no valid private image."
        )
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest, "camera_index": index, "source": source}


def capture_views(
    host: HostModules, capabilities: CapabilityMatrix, inst_dir: Path, view_names: list[str]
) -> tuple[dict[str, dict[str, Any]], bool]:
    """Capture silent 3D views into private runtime dir and restore original camera."""
    e_api = host.get("export_api")
    u_api = host.get("utility_api")
    if e_api is None:
        raise BridgeMethodError(ERR_PREVIEW_UNAVAILABLE, "export_api is unavailable in host.")

    captured: dict[str, dict[str, Any]] = {}
    std_fn = getattr(e_api, "ExportStdViewImage", None)
    if callable(std_fn):
        for name in view_names:
            index = STANDARD_CAMERA_VIEWS[name]
            # Some versions reuse the same filename for different views.
            folder = inst_dir / f"std_{name}_{uuid.uuid4().hex}"
            folder.mkdir()
            try:
                result = std_fn(index, str(folder), 0, 1024, 1024, True)
            except TypeError:
                result = std_fn(index, str(folder), 0, 1024, 1024)
            path = Path(result or "")
            if not path.is_absolute():
                path = folder / path
            captured[name] = _capture_metadata(path, folder, index, "ExportStdViewImage")
        capabilities.mark_call_succeeded("view_3d_std_2026", "Standard view files exported.")
        return captured, False

    # Path 2: MD 2025.1 SetCamViewPoint(2,4,8,6) + Refresh3DWindow + ExportThumbnail3DW
    if u_api is None or not callable(getattr(u_api, "SetCamViewPoint", None)):
        raise BridgeMethodError(
            ERR_PREVIEW_UNAVAILABLE,
            "Neither ExportStdViewImage nor utility_api.SetCamViewPoint is available for silent 3D capture.",
        )
    if not host.has_func("export_api", "ExportThumbnail3D", allow_wide=True):
        raise BridgeMethodError(
            ERR_PREVIEW_UNAVAILABLE,
            "export_api.ExportThumbnail3D(W) is unavailable for silent 3D capture.",
        )

    get_vp = getattr(u_api, "GetViewPoint", None)
    set_vp = getattr(u_api, "SetViewPoint", None)
    refresh_fn = getattr(u_api, "Refresh3DWindow", None)
    orig_vp = get_vp() if callable(get_vp) else None

    if orig_vp is None or not callable(set_vp):
        raise BridgeMethodError(ERR_PREVIEW_UNAVAILABLE, "Cannot safely restore the camera.")
    try:
        for name in view_names:
            index = STANDARD_CAMERA_VIEWS[name]
            u_api.SetCamViewPoint(index)
            if callable(refresh_fn):
                refresh_fn()
            target = inst_dir / f"view3d_{name}_{uuid.uuid4().hex}.png"
            result = host.call_path_api("export_api", "ExportThumbnail3D", str(target))
            path = Path(result) if isinstance(result, str) and result else target
            captured[name] = _capture_metadata(path, inst_dir, index, "ExportThumbnail3D")
    finally:
        try:
            if set_vp(orig_vp) is False:
                raise RuntimeError("SetViewPoint returned False")
            if callable(refresh_fn):
                refresh_fn()
        except Exception as exc:
            raise BridgeMethodError(
                ERR_PREVIEW_UNAVAILABLE, f"Camera restoration failed: {exc}"
            ) from exc

    unique_hashes = {item["sha256"] for item in captured.values()}
    if len(captured) > 1 and len(unique_hashes) == len(captured):
        capabilities.mark_verified(
            "view_3d_thumbnail_cam",
            f"Verified {len(unique_hashes)}/{len(captured)} distinct 3D camera thumbnails.",
        )
    else:
        capabilities.mark_call_succeeded(
            "view_3d_thumbnail_cam",
            "ExportThumbnail3D succeeded (single angle or identical empty viewport hashes).",
        )
    return captured, True
