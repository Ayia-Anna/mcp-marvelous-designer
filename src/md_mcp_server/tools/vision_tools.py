"""Phase 1 multi-modal 2D pattern blueprint and 3D quad-view MCP tool."""

from __future__ import annotations

import base64
import io
import math
import shutil
import uuid
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult
from PIL import Image

from ..config import ServerConfig
from ..ipc_client import BridgeClientManager
from ..protocol import BridgeRPCError
from ..vision import (
    build_patterns_from_host_2d,
    compose_3d_contact_sheet_png,
    render_2d_blueprint_png,
)
from .common import error_result, multi_image_and_text_result


def register_vision_tools(
    mcp: MCPServer,
    client: BridgeClientManager,
    config: ServerConfig,
) -> None:
    @mcp.tool(
        name="md_capture_views",
        description=(
            "Capture multi-modal visual feedback from Marvelous Designer as PNG ImageContent: "
            "(1) a 2D Garment CAD Blueprint labeled with pattern names, E0..En edge indices, "
            "directional arrows, arc lengths (mm), provenance, native_folds with endpoint proximity "
            "and native_seams with Turned state and internal shape references when available. "
            "Straight native folds below/at/above 180 degrees appear yellow/gray/blue; and/or "
            "(2) a 3D multi-angle Contact Sheet (standard views: front=2, right=4, back=8, left=6). "
            "Note on side effects: on MD 2025.1, capturing 3D views temporarily switches the 3D "
            "viewport camera and restores the original viewpoint afterward. The first 3D angle is recaptured "
            "at the same revision to exclude transient material display on opening. Never captures desktop screen."
        ),
    )
    def md_capture_views(
        include_2d_blueprint: bool = True,
        include_3d_contact_sheet: bool = True,
        views_3d: list[str] | None = None,
        max_size: int | None = None,
        instance_id: str | None = None,
    ) -> CallToolResult:
        if not include_2d_blueprint and not include_3d_contact_sheet:
            return error_result(
                BridgeRPCError(
                    "INVALID_PARAMETERS",
                    "At least one of include_2d_blueprint or include_3d_contact_sheet must be True.",
                )
            )

        target_size = max(256, min(2048, int(max_size or config.view_max_size)))
        try:
            instance = client.resolve_instance(instance_id)
            capture_id = uuid.uuid4().hex
            folder = config.runtime_dir(instance.instance_id) / f"capture_{capture_id}"
            folder.mkdir()
            try:
                raw = _capture_slices(
                    client,
                    instance.instance_id,
                    capture_id,
                    include_2d_blueprint,
                    include_3d_contact_sheet,
                    views_3d,
                )
                return _render_capture(raw, folder, target_size)
            finally:
                # Delete only the directory we created, never paths supplied by the host.
                shutil.rmtree(folder, ignore_errors=True)
        except BridgeRPCError as err:
            return error_result(err)
        except (ValueError, OSError, Image.DecompressionBombError) as exc:
            return error_result(BridgeRPCError("PREVIEW_UNAVAILABLE", str(exc)))


def _capture_slices(
    client: BridgeClientManager,
    instance_id: str,
    capture_id: str,
    include_2d: bool,
    include_3d: bool,
    requested: list[str] | None,
) -> dict[str, Any]:
    """Yield to MD between exports. Never combine images from different revisions."""
    standard = ("front", "right", "back", "left")
    views = list(standard) if requested is None else [name.lower() for name in requested]
    if include_3d and (
        not views or len(set(views)) != len(views) or set(views).difference(standard)
    ):
        raise ValueError("Expected one to four distinct standard view names.")
    slices = ([None] if include_2d else []) + (views if include_3d else [])
    # The first render after opening a project can show a temporary material on
    # the frontmost panel even after waiting. Refresh that angle after the others.
    if include_3d:
        slices.append(views[0])
    merged = {
        "instance_id": instance_id,
        "views_3d": {},
        "capture_slice_ms": [],
        "refreshed_view": views[0] if include_3d else None,
    }
    for name in slices:
        part = client.call(
            "view.capture",
            {
                "capture_id": capture_id,
                "include_2d": name is None,
                "include_3d": name is not None,
                "views_3d": [name] if name else ["front"],
            },
            instance_id=instance_id,
            is_mutating=True,
        )
        if part["revision"] != merged.setdefault("revision", part["revision"]):
            raise BridgeRPCError("STALE_TARGET", "Scene changed during capture. Refresh and retry.")
        merged["capture_slice_ms"].append(part.get("elapsed_ms"))
        if name is None:
            merged["data_2d"] = part["data_2d"]
        else:
            merged["views_3d"][name] = part["views_3d"][name]
            if part.get("camera_temporarily_switched_and_restored"):
                merged["camera_temporarily_switched_and_restored"] = True
    return merged


def _endpoints(lines):
    if not isinstance(lines, list) or not lines:
        return None
    try:
        points = []
        for line, index in ((lines[0], 0), (lines[-1], -1)):
            raw = line["PointList"][index]["Position"]
            xy = (raw["x"], raw["y"])
            if not all(type(v) in (int, float) and math.isfinite(v) for v in xy):
                return None
            points.append(xy)
        return points
    except (KeyError, IndexError, TypeError, OverflowError):
        return None


def _split_points(pat):
    contour = pat.get("ShapeInfo")
    lines = contour.get("LineList") if isinstance(contour, dict) else None
    if not isinstance(lines, list):
        return set()
    points = set()
    for line in lines:
        pair = _endpoints([line])
        if not pair:
            return set()
        points.update(pair)
    return points


def fold_readback(data: dict) -> dict:
    """Keep native values distinct from generated crease targets and geometric relief."""
    packet = data.get("export_pattern_json")
    patterns = packet.get("PatternList") if isinstance(packet, dict) else None
    if not isinstance(patterns, list):
        return {"available": False}
    entries = []
    total = 0
    missing = 0
    for pat in patterns:
        if not isinstance(pat, dict) or not isinstance(pat.get("InternalLineList"), list):
            missing += 1
            continue
        splits = _split_points(pat)
        for i, guide in enumerate(pat["InternalLineList"]):
            info = guide.get("FoldData") if isinstance(guide, dict) else None
            if not isinstance(info, dict) or not all(
                type(info.get(k)) in (int, float) and 0 <= info[k] <= limit
                for k, limit in (("iAngle", 360), ("iStrength", 20))
            ):
                missing += 1
                continue
            total += 1
            if len(entries) >= 512:
                continue
            entry = dict(
                pattern=pat.get("Name"),
                internal_index=i,
                angle_deg=info["iAngle"],
                strength=info["iStrength"],
                render_folded=info.get("bRenderFolded"),
            )
            pair = _endpoints(guide.get("LineList"))
            if pair and guide.get("IsClosed") is False:
                entry["endpoints_mm"] = pair
                if splits:
                    entry["at_boundary_splits"] = [
                        p in splits or any(math.dist(p, corner) <= 0.05 for corner in splits)
                        for p in pair
                    ]
            entries.append(entry)
    return dict(
        available=True,
        missing=missing,
        total=total,
        lines=entries,
        truncated=total > len(entries),
    )


def seam_readback(data: dict) -> dict:
    """Show actual Turned flags independently of angles, pairing and intended joins."""
    packet = data.get("export_pattern_json")
    groups = packet.get("SeamLinePairGroupList") if isinstance(packet, dict) else None
    if not isinstance(groups, list):
        return {"available": False}

    shapes = {}
    patterns = packet.get("PatternList")
    for piece in patterns if isinstance(patterns, list) else []:
        if not isinstance(piece, dict):
            continue
        lines = piece.get("InternalLineList")
        for i, shape in enumerate([piece, *(lines if isinstance(lines, list) else [])]):
            key = shape.get("ID") if isinstance(shape, dict) else None
            if isinstance(key, str) and key:
                ref = {"pattern": piece.get("Name")}
                if i:
                    ref["internal_index"] = i - 1
                shapes[key] = ref if key not in shapes else None

    def target(side):
        key = side.get("ShapeID") if isinstance(side, dict) else None
        return shapes.get(key) if isinstance(key, str) else None

    rows = []
    missing = turned = 0
    for index, raw in enumerate(groups):
        group = raw if isinstance(raw, dict) else {}
        state = group.get("bIsTurned")
        if type(state) is not bool:
            state = None
            missing += 1
        turned += int(state is True)
        if index >= 256:
            continue
        pairs = group.get("PairList")
        row = dict(index=index, name=group.get("Name"), turned=state)
        if isinstance(pairs, list):
            row["pair_count"] = len(pairs)
            if len(pairs) == 1 and isinstance(pairs[0], dict):
                row["first"] = target(pairs[0].get("First"))
                row["second"] = target(pairs[0].get("Second"))
        rows.append(row)
    return dict(
        available=True,
        total=len(groups),
        turned=turned,
        missing=missing,
        groups=rows,
        truncated=len(groups) > len(rows),
    )


def _render_capture(
    raw: dict[str, Any], folder: Path, target_size: int, *, frames: dict | None = None
) -> CallToolResult:
    def private_image(path: str) -> Path:
        image = Path(path).resolve()
        if not image.is_relative_to(folder):
            raise ValueError("Image is outside the current capture directory.")
        return image

    images_b64: list[str] = []
    meta: dict[str, Any] = {
        "instance_id": raw.get("instance_id"),
        "revision": raw.get("revision"),
        "capture_slice_ms": raw.get("capture_slice_ms"),
        "refreshed_view": raw.get("refreshed_view"),
        "camera_temporarily_switched_and_restored": bool(
            raw.get("camera_temporarily_switched_and_restored", False)
        ),
    }
    if isinstance(raw.get("data_2d"), dict):
        data_2d = raw["data_2d"]
        bp_patterns, provenance = build_patterns_from_host_2d(data_2d)
        bp_b64, bp_meta = render_2d_blueprint_png(
            bp_patterns,
            provenance=provenance,
            max_size=target_size,
        )
        images_b64.append(bp_b64)
        meta["blueprint_2d"] = bp_meta
        meta["native_folds"] = fold_readback(data_2d)
        meta["native_seams"] = seam_readback(data_2d)
        # Also clean up optional 2026.1+ native snapshot file if present
        nat_path_str = data_2d.get("native_snapshot_2d_path")
        if nat_path_str and provenance != "host_readback":
            with Image.open(private_image(nat_path_str)) as image:
                image.thumbnail((target_size, target_size))
                stream = io.BytesIO()
                image.convert("RGB").save(stream, "PNG")
                images_b64.append(base64.b64encode(stream.getvalue()).decode("ascii"))
                meta["native_snapshot_2d_included"] = True
    views_dict = raw.get("views_3d")
    if views_dict:
        for view in views_dict.values():
            view["path"] = str(private_image(view["path"]))
        if frames is not None:
            for name, view in views_dict.items():
                with Image.open(view["path"]) as src:
                    src.thumbnail((320, 320))
                    if min(src.size) < 64:
                        raise ValueError("Insufficient frame resolution.")
                    frames[name] = src.convert("RGB")
        sheet_b64, sheet_meta = compose_3d_contact_sheet_png(
            views_dict,
            max_size=target_size,
            cleanup_temp_files=False,
        )
        meta["contact_sheet_3d"] = sheet_meta
        if sheet_b64 is not None:
            images_b64.append(sheet_b64)
    if not images_b64:
        raise ValueError("The host returned no usable preview images.")
    return multi_image_and_text_result(images_b64, meta)
