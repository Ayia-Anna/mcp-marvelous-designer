"""Vector-to-PNG 2D Garment CAD Blueprint renderer using Pillow.

Strictly distinguishes data provenance on the rendered banner:
- `[Host Readback 2D Blueprint]` when full vertex coordinates came from host readback.
- `[Schematic Edge Summary - Host Returned Lengths/BBox Only]` when host only returned
  arc lengths and bounding boxes without vertex coordinates.
- `[DSL Design Preview - Verify Against Host Readback]` when rendering preflight DSL input.
"""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass, field
from typing import Any

from PIL import Image, ImageDraw


@dataclass
class BlueprintEdge:
    index: int
    start: tuple[float, float]
    end: tuple[float, float]
    midpoints: list[tuple[float, float]] = field(default_factory=list)
    arc_length_mm: float | None = None
    has_seam: bool = False


@dataclass
class BlueprintPattern:
    name: str
    index: int
    outline: list[tuple[float, float]]
    edges: list[BlueprintEdge]
    layer: int | None = None
    particle_distance_mm: float | None = None
    has_seam_groups: bool = False
    guides: list[list[tuple[float, float]]] = field(default_factory=list)
    fold_segments: list[tuple[tuple[float, float], tuple[float, float], float]] = field(
        default_factory=list
    )


def _extract_xy_list(node: Any) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    if not isinstance(node, list):
        return pts
    for item in node:
        if isinstance(item, dict):
            x = item.get("x", item.get("X", item.get("posX")))
            y = item.get("y", item.get("Y", item.get("posY")))
            if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                pts.append((float(x), float(y)))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            if isinstance(item[0], (int, float)) and isinstance(item[1], (int, float)):
                pts.append((float(item[0]), float(item[1])))
    return pts


def _extract_vertices_from_dict(info: Any) -> list[tuple[float, float]]:
    """Extract 2D contour coordinates from MD ExportPatternJSON / GetPatternInformation payloads."""
    if isinstance(info, list):
        direct = _extract_xy_list(info)
        if len(direct) >= 3:
            return direct
    if not isinstance(info, dict):
        return []

    for key in (
        "points",
        "Points",
        "vertices",
        "Vertices",
        "pointList",
        "PointList",
        "outline",
        "Outline",
        "Boundary",
        "boundary",
    ):
        cand = info.get(key)
        pts = _extract_xy_list(cand)
        if len(pts) >= 3:
            return pts

    # Nested LineList / Lines format in MD Pattern JSON
    for line_key in ("lineList", "LineList", "lines", "Lines", "segments"):
        lines = info.get(line_key)
        if isinstance(lines, list) and lines:
            chain: list[tuple[float, float]] = []
            for ln in lines:
                if not isinstance(ln, dict):
                    continue
                for pt_key in ("points", "Points", "pointList", "PointList"):
                    lpts = _extract_xy_list(ln.get(pt_key))
                    if lpts:
                        if (
                            chain
                            and math.hypot(chain[-1][0] - lpts[0][0], chain[-1][1] - lpts[0][1])
                            < 1e-3
                        ):
                            chain.extend(lpts[1:])
                        else:
                            chain.extend(lpts)
                        break
                else:
                    st = ln.get("start", ln.get("Start"))
                    if isinstance(st, dict):
                        pts = _extract_xy_list([st])
                        chain.extend(pts)
            if len(chain) >= 3:
                if math.hypot(chain[0][0] - chain[-1][0], chain[0][1] - chain[-1][1]) < 1e-3:
                    chain = chain[:-1]
                if len(chain) >= 3:
                    return chain
    return []


def _build_schematic_polygon(
    idx: int,
    summary: dict[str, Any],
) -> tuple[list[tuple[float, float]], list[BlueprintEdge]]:
    """Construct a non-overlapping schematic polygon when host only provides bbox/lengths."""
    lengths: list[float] = summary.get("line_lengths_mm") or []
    bbox_raw = summary.get("bounding_box")
    w = 240.0
    h = 320.0
    if isinstance(bbox_raw, dict):
        bw = bbox_raw.get("width", bbox_raw.get("Width"))
        bh = bbox_raw.get("height", bbox_raw.get("Height"))
        if isinstance(bw, (int, float)) and float(bw) > 1.0:
            w = float(bw)
        elif isinstance(bw, str):
            try:
                w = max(20.0, float(bw))
            except ValueError:
                pass
        if isinstance(bh, (int, float)) and float(bh) > 1.0:
            h = float(bh)
        elif isinstance(bh, str):
            try:
                h = max(20.0, float(bh))
            except ValueError:
                pass

    col = idx % 3
    row = idx // 3
    ox = col * (w + 140.0)
    oy = row * (h + 140.0)

    n_edges = max(3, len(lengths)) if lengths else 4
    if n_edges == 4:
        pts = [(ox, oy), (ox + w, oy), (ox + w, oy + h), (ox, oy + h)]
    else:
        cx, cy = ox + 0.5 * w, oy + 0.5 * h
        rx, ry = 0.5 * w, 0.5 * h
        pts = [
            (
                cx + rx * math.cos(2.0 * math.pi * k / n_edges - 0.75 * math.pi),
                cy + ry * math.sin(2.0 * math.pi * k / n_edges - 0.75 * math.pi),
            )
            for k in range(n_edges)
        ]

    edges: list[BlueprintEdge] = []
    for k in range(len(lengths)):
        p1 = pts[k]
        p2 = pts[(k + 1) % len(pts)]
        elen = lengths[k] if k < len(lengths) else None
        edges.append(
            BlueprintEdge(
                index=k,
                start=p1,
                end=p2,
                arc_length_mm=elen,
            )
        )
    return pts, edges


def _shape_edges(pattern: Any, lengths: list[float]) -> list[BlueprintEdge]:
    """Preserve the edge boundaries from 2025.1 ShapeInfo, including polyline points."""
    if not isinstance(pattern, dict) or not isinstance(pattern.get("ShapeInfo"), dict):
        return []
    lines = pattern["ShapeInfo"].get("LineList")
    if not isinstance(lines, list) or len(lines) != len(lengths) or len(lines) < 3:
        return []
    edges = []
    for index, line in enumerate(lines):
        points = line.get("PointList") if isinstance(line, dict) else None
        if not isinstance(points, list) or len(points) < 2:
            return []
        chain = _extract_xy_list([p.get("Position") for p in points if isinstance(p, dict)])
        if len(chain) != len(points) or not all(math.isfinite(v) for pt in chain for v in pt):
            return []
        # Serialized positions have less precision than GetLineLength.
        if math.dist(chain[0], chain[-1]) > lengths[index] + 0.05:
            return []
        edges.append(BlueprintEdge(index, chain[0], chain[-1], chain[1:-1], lengths[index]))
    if any(math.dist(edge.start, edges[i - 1].end) > 0.05 for i, edge in enumerate(edges)):
        return []
    return edges


def _fold_segments(pattern):
    """Draw verified straight segments only. Do not connect spline endpoints by a chord."""
    guides = pattern.get("InternalLineList")
    if not isinstance(guides, list):
        return
    for guide in guides:
        if not isinstance(guide, dict) or guide.get("IsClosed") is not False:
            continue
        info = guide.get("FoldData")
        angle = info.get("iAngle") if isinstance(info, dict) else None
        lines = guide.get("LineList")
        if type(angle) not in (float, int) or not 0 <= angle <= 360 or not isinstance(lines, list):
            continue
        for line in lines:
            pts = line.get("PointList") if isinstance(line, dict) else None
            if not isinstance(pts, list) or len(pts) != 2:
                continue
            pair = _extract_xy_list(
                [
                    p.get("Position")
                    for p in pts
                    if isinstance(p, dict) and p.get("PointType") == "Straight"
                ]
            )
            if len(pair) == 2 and all(math.isfinite(v) for p in pair for v in p):
                yield pair[0], pair[1], angle


def build_patterns_from_host_2d(data_2d: dict[str, Any]) -> tuple[list[BlueprintPattern], str]:
    """Convert internal `view.capture` `data_2d` payload into drawable patterns + provenance mode."""
    readback_list = data_2d.get("patterns_readback") or []
    export_json = data_2d.get("export_pattern_json")

    json_patterns: list[Any] = []
    if isinstance(export_json, dict):
        for k in ("patternList", "PatternList", "patterns", "Patterns"):
            if isinstance(export_json.get(k), list):
                json_patterns = export_json[k]
                break
    elif isinstance(export_json, list):
        json_patterns = export_json

    out: list[BlueprintPattern] = []
    all_have_real_coords = True

    for idx, item in enumerate(readback_list):
        summary = item.get("summary") or {}
        name = str(summary.get("name") or f"Pattern_{idx}")
        lengths: list[float] = summary.get("line_lengths_mm") or []
        has_seams = bool(summary.get("seamline_groups"))

        exported = json_patterns[idx] if idx < len(json_patterns) else None
        if isinstance(exported, dict) and exported.get("Name", name) != name:
            exported = None
        native_edges = _shape_edges(exported, lengths)
        coords = _extract_vertices_from_dict(item.get("pattern_information"))
        if not coords:
            coords = _extract_vertices_from_dict(item.get("pattern_input_information"))
        if not coords and exported is not None:
            coords = _extract_vertices_from_dict(exported)

        if len(coords) > 1 and coords[0] == coords[-1]:
            coords.pop()
        # Extra control points cannot be partitioned into host edges by equal spacing.
        if native_edges:
            edges = native_edges
            coords = [pt for edge in edges for pt in (edge.start, *edge.midpoints)]
        elif len(coords) >= 3 and len(coords) == len(lengths):
            edges = [
                BlueprintEdge(
                    index=k,
                    start=point,
                    end=coords[(k + 1) % len(coords)],
                    arc_length_mm=lengths[k],
                )
                for k, point in enumerate(coords)
            ]
        else:
            all_have_real_coords = False
            coords, edges = _build_schematic_polygon(idx, summary)

        out.append(
            BlueprintPattern(
                name=name,
                index=int(summary.get("index", idx)),
                outline=coords,
                edges=edges,
                layer=summary.get("layer"),
                particle_distance_mm=summary.get("particle_distance_mm"),
                has_seam_groups=has_seams,
                fold_segments=list(_fold_segments(exported)) if native_edges else [],
            )
        )

    if not out:
        return [], "empty"
    provenance = "host_readback" if all_have_real_coords else "schematic_summary"
    return out, provenance


def _draw_direction_arrow(
    draw: ImageDraw.ImageDraw,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: tuple[int, int, int],
) -> None:
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    seg_len = math.hypot(dx, dy)
    if seg_len < 24.0:
        return
    ux, uy = dx / seg_len, dy / seg_len
    tip_x = p1[0] + 0.62 * dx
    tip_y = p1[1] + 0.62 * dy
    head = 7.0
    left = (tip_x - head * ux - 0.55 * head * uy, tip_y - head * uy + 0.55 * head * ux)
    right = (tip_x - head * ux + 0.55 * head * uy, tip_y - head * uy - 0.55 * head * ux)
    draw.polygon([(tip_x, tip_y), left, right], fill=color)


def render_2d_blueprint_png(
    patterns: list[BlueprintPattern],
    *,
    provenance: str = "host_readback",
    max_size: int = 1024,
) -> tuple[str, dict[str, Any]]:
    """Render an annotated 2D CAD pattern blueprint to base64 PNG + metadata."""
    canvas_w = max(256, min(2048, int(max_size)))
    canvas_h = int(round(canvas_w * 0.75))
    header_h = 44
    margin = 56

    bg_color = (18, 22, 30)
    grid_color = (30, 37, 49)
    img = Image.new("RGB", (canvas_w, canvas_h), bg_color)
    draw = ImageDraw.Draw(img)

    # Background CAD grid
    for gx in range(0, canvas_w, 64):
        draw.line([(gx, header_h), (gx, canvas_h)], fill=grid_color, width=1)
    for gy in range(header_h, canvas_h, 64):
        draw.line([(0, gy), (canvas_w, gy)], fill=grid_color, width=1)

    banners = {
        "host_readback": (
            "[Host Readback 2D Blueprint] Host points, inferred edge order (mm)",
            (24, 68, 52),
        ),
        "schematic_summary": (
            "[Schematic Edge Summary - Host Returned Lengths/BBox Only] Verify E0..En arc lengths",
            (88, 62, 20),
        ),
        "dsl_preview": (
            "[DSL Design Preview - Verify Against Host Readback] Preflight 2D geometry",
            (32, 58, 96),
        ),
        "empty": ("[Empty 2D Pattern Workspace] No patterns in active project", (55, 60, 72)),
    }
    banner_text, banner_bg = banners.get(provenance, banners["host_readback"])
    draw.rectangle([(0, 0), (canvas_w, header_h)], fill=banner_bg)
    draw.text((14, 14), banner_text, fill=(240, 246, 255))

    if not patterns:
        draw.text(
            (canvas_w // 2 - 110, canvas_h // 2),
            "0 patterns in current scene",
            fill=(160, 172, 192),
        )
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        return base64.b64encode(buf.getvalue()).decode("ascii"), {
            "width": canvas_w,
            "height": canvas_h,
            "provenance": "empty",
            "pattern_count": 0,
        }

    all_x = [pt[0] for pat in patterns for pt in pat.outline]
    all_y = [pt[1] for pat in patterns for pt in pat.outline]
    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    span_x = max(10.0, max_x - min_x)
    span_y = max(10.0, max_y - min_y)

    avail_w = canvas_w - 2 * margin
    avail_h = (canvas_h - header_h) - 2 * margin
    scale = min(avail_w / span_x, avail_h / span_y)

    offset_x = margin + 0.5 * (avail_w - span_x * scale)
    offset_y = header_h + margin + 0.5 * (avail_h - span_y * scale)

    def to_px(pt: tuple[float, float]) -> tuple[float, float]:
        # 2D CAD Y-up -> image Y-down
        px = offset_x + (pt[0] - min_x) * scale
        py = offset_y + (max_y - pt[1]) * scale
        return (px, py)

    preview = provenance == "dsl_preview"
    dense = sum(len(p.edges) for p in patterns) > 64
    label_boxes = []
    if dense:
        for pattern in patterns:
            xs, ys = zip(*(to_px(pt) for pt in pattern.outline), strict=True)
            label_boxes.append((sum(xs) / len(xs), sum(ys) / len(ys)))
    for pat in patterns:
        poly_px = [to_px(p) for p in pat.outline]
        if len(poly_px) >= 3:
            draw.polygon(poly_px, fill=(35, 45, 62), outline=(100, 130, 175))

        for guide in pat.guides:
            draw.line([to_px(pt) for pt in guide], fill=(219, 158, 255), width=1)
        for start, end, angle in pat.fold_segments:
            color = (
                (255, 206, 80)
                if angle < 180
                else (118, 217, 252)
                if angle > 180
                else (155, 159, 176)
            )
            draw.line([to_px(start), to_px(end)], fill=color, width=1 if angle == 180 else 2)
        for edge in pat.edges:
            chain_world = [edge.start, *edge.midpoints, edge.end]
            chain_px = [to_px(p) for p in chain_world]
            line_col = (82, 224, 156) if edge.has_seam else (120, 185, 255)
            draw.line(chain_px, fill=line_col, width=2)
            edge_span = math.dist(chain_px[0], chain_px[-1])
            if not dense and not preview:
                _draw_direction_arrow(draw, chain_px[0], chain_px[-1], line_col)
            if preview and edge_span < 42:
                continue
            if dense and edge_span < 48:
                continue

            mid_idx = len(chain_px) // 2
            if len(chain_px) == 2:
                mx = 0.5 * (chain_px[0][0] + chain_px[1][0])
                my = 0.5 * (chain_px[0][1] + chain_px[1][1])
            else:
                mx, my = chain_px[mid_idx]

            label = f"E{edge.index}"
            horizontal = abs(chain_px[0][0] - chain_px[-1][0]) > abs(
                chain_px[0][1] - chain_px[-1][1]
            )
            if (
                not dense
                and (not preview or horizontal)
                and (not horizontal or edge_span > 90)
                and edge.arc_length_mm is not None
            ):
                label += f" ({int(round(edge.arc_length_mm))}mm)"
            tw = max(28, len(label) * 6 + 8)
            box = [(mx - tw / 2, my - 9), (mx + tw / 2, my + 9)]
            if dense or preview:
                if any(abs(mx - x) < 36 and abs(my - y) < 21 for x, y in label_boxes):
                    continue
                label_boxes.append((mx, my))
            draw.rectangle(box, fill=(14, 18, 26), outline=line_col, width=1)
            draw.text((mx - tw / 2 + 4, my - 6), label, fill=(235, 245, 255))

        # Draw corner dots
        for p in [] if dense else [to_px(e.start) for e in pat.edges]:
            draw.ellipse([(p[0] - 3, p[1] - 3), (p[0] + 3, p[1] + 3)], fill=(255, 210, 102))

        cx = sum(p[0] for p in poly_px) / len(poly_px)
        cy = sum(p[1] for p in poly_px) / len(poly_px)
        tags: list[str] = [f"#{pat.index}"]
        if pat.layer is not None:
            tags.append(f"L{pat.layer}")
        if pat.particle_distance_mm is not None:
            tags.append(f"{int(round(pat.particle_distance_mm))}mm")
        title = f"#{pat.index}" if dense else f"[{pat.name}] ({', '.join(tags)})"
        if preview:
            xs, ys = zip(*poly_px, strict=True)
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            title = (
                pat.name if len(pat.name) * 6 + 18 < max(xs) - min(xs) else pat.name.split("_")[-1]
            )
            if max(xs) - min(xs) < len(title) * 6 + 18:
                title = f"#{pat.index}"
            if max(ys) - min(ys) < 62:
                cy = max(ys) + 22
        tw = len(title) * 6 + 10
        draw.rectangle(
            [(cx - tw / 2, cy - 10), (cx + tw / 2, cy + 10)],
            fill=(25, 32, 46),
            outline=(255, 210, 102),
        )
        draw.text((cx - tw / 2 + 5, cy - 6), title, fill=(255, 232, 165))

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return b64, {
        "width": canvas_w,
        "height": canvas_h,
        "provenance": provenance,
        "pattern_count": len(patterns),
        "edge_count": sum(len(p.edges) for p in patterns),
        "label_mode": "selected_edges" if dense else "all_edges",
        "world_bounds_mm": {
            "min_x": round(min_x, 2),
            "min_y": round(min_y, 2),
            "max_x": round(max_x, 2),
            "max_y": round(max_y, 2),
        },
    }
