"""3D multi-view Contact Sheet composer and frame-distinctness verifier."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

QUAD_ORDER = ("front", "right", "back", "left")


def compose_3d_contact_sheet_png(
    views_3d: dict[str, dict[str, Any]],
    *,
    max_size: int = 1024,
    cleanup_temp_files: bool = False,
) -> tuple[str | None, dict[str, Any]]:
    """Compose up to 4 standard 3D camera views into a labeled 2x2 Contact Sheet PNG."""
    if not views_3d:
        return None, {
            "view_count": 0,
            "all_views_distinct": False,
            "warnings": ["No 3D views returned."],
        }

    ordered_keys = [k for k in QUAD_ORDER if k in views_3d] + [
        k for k in views_3d.keys() if k not in QUAD_ORDER
    ]

    loaded_tiles: list[tuple[str, Image.Image, str]] = []
    hashes: list[str] = []
    warnings: list[str] = []

    try:
        for v_name in ordered_keys[:4]:
            meta = views_3d[v_name]
            p = Path(str(meta.get("path", "")))
            sha = str(meta.get("sha256", ""))
            if not p.is_file():
                warnings.append(f"Missing 3D view file for '{v_name}': {p}")
                continue
            with Image.open(p) as src_im:
                tile_im = src_im.convert("RGB")
            loaded_tiles.append((v_name, tile_im, sha))
            if sha:
                hashes.append(sha)
    finally:
        if cleanup_temp_files:
            for meta in views_3d.values():
                p_str = meta.get("path")
                if p_str:
                    try:
                        p = Path(str(p_str))
                        if p.is_file():
                            p.unlink()
                    except OSError:
                        pass

    if not loaded_tiles:
        return None, {
            "view_count": 0,
            "all_views_distinct": False,
            "warnings": warnings or ["Failed to decode any 3D view images."],
        }

    unique_hash_count = len(set(hashes)) if hashes else len(loaded_tiles)
    all_distinct = (len(loaded_tiles) <= 1) or (unique_hash_count == len(loaded_tiles))
    if len(loaded_tiles) > 1 and unique_hash_count == 1:
        warnings.append(
            "All captured 3D views have identical SHA-256 hashes. "
            "The 3D viewport may be empty or ExportThumbnail3D returned a cached frame."
        )

    sheet_side = max(256, min(2048, int(max_size)))
    if len(loaded_tiles) == 1:
        cols, rows = 1, 1
    elif len(loaded_tiles) == 2:
        cols, rows = 2, 1
    else:
        cols, rows = 2, 2

    tile_w = sheet_side // cols
    tile_h = sheet_side // rows
    sheet_w = tile_w * cols
    sheet_h = tile_h * rows

    sheet = Image.new("RGB", (sheet_w, sheet_h), (20, 24, 32))
    draw = ImageDraw.Draw(sheet)

    for idx, (v_name, tile_im, _sha) in enumerate(loaded_tiles):
        c = idx % cols
        r = idx // cols
        x0 = c * tile_w
        y0 = r * tile_h

        fitted = ImageOps.pad(tile_im, (tile_w - 4, tile_h - 28), color=(26, 30, 40))
        sheet.paste(fitted, (x0 + 2, y0 + 26))
        draw.rectangle(
            [(x0, y0), (x0 + tile_w - 1, y0 + tile_h - 1)], outline=(58, 70, 92), width=1
        )
        draw.rectangle([(x0 + 1, y0 + 1), (x0 + tile_w - 2, y0 + 24)], fill=(30, 38, 54))
        cam_idx = views_3d[v_name].get("camera_index")
        cam_tag = f" (cam={cam_idx})" if cam_idx is not None else ""
        draw.text((x0 + 10, y0 + 6), f"SCENE WORLD: {v_name.upper()}{cam_tag}", fill=(235, 242, 255))

    buf = io.BytesIO()
    sheet.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return b64, {
        "width": sheet_w,
        "height": sheet_h,
        "view_count": len(loaded_tiles),
        "views": [t[0] for t in loaded_tiles],
        "unique_hash_count": unique_hash_count,
        "all_views_distinct": all_distinct,
        "warnings": warnings,
    }
