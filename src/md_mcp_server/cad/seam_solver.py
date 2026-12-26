"""2D seamline length-ratio verification and unambiguous endpoint pairing solver.

- Rejects flat-seam arc-length mismatch outside `[0.88, 1.14]` unless
  `allow_gather_pleat=True` (which permits `[0.25, 4.0]`).
- Supports explicit endpoint pairings (`start_to_end`, `start_to_start`, or explicit
  booleans `direction_a`/`direction_b`) and assisted `auto_2d_antiparallel` (only when
  2D edge chords are nearly parallel/anti-parallel with `|cos(theta)| >= 0.85`; refuses
  blind guessing on rotated/diagonal edges).
- Preserves physical endpoint correspondence when either pattern contour was flipped
  from CW -> CCW by inverting `direction` alongside `k_new = (M - 1) - k_old`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .geometry_validator import LogicalBoundarySegment, ValidatedPatternGeometry

FLAT_SEAM_MIN_RATIO = 0.88
FLAT_SEAM_MAX_RATIO = 1.14
GATHER_SEAM_MIN_RATIO = 0.25
GATHER_SEAM_MAX_RATIO = 4.00
PARALLEL_COS_THRESHOLD = 0.85

VALID_PAIRING_MODES = frozenset(
    {
        "start_to_end",
        "start_to_start",
        "auto_2d_antiparallel",
        "auto_parallel",  # backward-compatible alias for auto_2d_antiparallel
        "explicit",
    }
)


class SeamValidationError(ValueError):
    """Raised when a seamline definition has ambiguous pairing or invalid length ratio."""


@dataclass
class ResolvedSeamSpec:
    pattern_a_name: str
    edge_a: int
    pattern_b_name: str
    edge_b: int
    direction_a: bool
    direction_b: bool
    original_edge_a: int
    original_edge_b: int
    remapped_a: bool
    remapped_b: bool
    pairing_mode_used: str
    approx_length_a_mm: float
    approx_length_b_mm: float
    approx_length_ratio: float
    allow_gather_pleat: bool
    min_length_ratio: float
    max_length_ratio: float

    def to_bridge_dict(self) -> dict[str, Any]:
        return {
            "pattern_a": self.pattern_a_name,
            "edge_a": self.edge_a,
            "pattern_b": self.pattern_b_name,
            "edge_b": self.edge_b,
            "direction_a": self.direction_a,
            "direction_b": self.direction_b,
            "allow_gather_pleat": self.allow_gather_pleat,
            "min_length_ratio": self.min_length_ratio,
            "max_length_ratio": self.max_length_ratio,
        }

    def to_report_dict(self) -> dict[str, Any]:
        return {
            **self.to_bridge_dict(),
            "original_edge_a": self.original_edge_a,
            "original_edge_b": self.original_edge_b,
            "remapped_a": self.remapped_a,
            "remapped_b": self.remapped_b,
            "pairing_mode_used": self.pairing_mode_used,
            "approx_length_a_mm": self.approx_length_a_mm,
            "approx_length_b_mm": self.approx_length_b_mm,
            "approx_length_ratio": self.approx_length_ratio,
        }


def _unit_chord(seg: LogicalBoundarySegment) -> tuple[float, float]:
    dx = seg.end[0] - seg.start[0]
    dy = seg.end[1] - seg.start[1]
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        raise SeamValidationError(
            f"Segment E{seg.segment_index} has zero chord length; cannot infer 2D orientation."
        )
    return (dx / norm, dy / norm)


def resolve_seam_between_validated_patterns(
    *,
    seam_index: int,
    pattern_a_name: str,
    geom_a: ValidatedPatternGeometry,
    raw_edge_a: int,
    pattern_b_name: str,
    geom_b: ValidatedPatternGeometry,
    raw_edge_b: int,
    pairing: str | None = None,
    direction_a: bool | None = None,
    direction_b: bool | None = None,
    allow_gather_pleat: bool = False,
) -> ResolvedSeamSpec:
    """Validate and resolve a seam between two CAD-validated pattern geometries."""
    if direction_a is not None or direction_b is not None:
        if type(direction_a) is not bool or type(direction_b) is not bool:
            raise SeamValidationError("Both directions must be booleans.")
    if pattern_a_name == pattern_b_name and raw_edge_a == raw_edge_b:
        raise SeamValidationError(
            f"Seam #{seam_index}: cannot stitch '{pattern_a_name}' edge {raw_edge_a} to itself."
        )

    # 1. Determine base directions in the caller's input winding frame
    mode = (
        (
            pairing
            or (
                "explicit"
                if (direction_a is not None and direction_b is not None)
                else "start_to_end"
            )
        )
        .strip()
        .lower()
    )
    if mode not in VALID_PAIRING_MODES:
        raise SeamValidationError(
            f"Seam #{seam_index}: unknown pairing '{mode}'; expected one of {sorted(VALID_PAIRING_MODES)}."
        )

    try:
        mapped_edge_a, _ = geom_a.remap_edge_reference(int(raw_edge_a), True)
        mapped_edge_b, _ = geom_b.remap_edge_reference(int(raw_edge_b), True)
    except Exception as exc:
        raise SeamValidationError(f"Seam #{seam_index}: {exc}") from exc

    seg_a = geom_a.segments[mapped_edge_a]
    seg_b = geom_b.segments[mapped_edge_b]

    if mode == "explicit" or (direction_a is not None and direction_b is not None):
        if direction_a is None or direction_b is None:
            raise SeamValidationError(
                f"Seam #{seam_index}: explicit direction requires both direction_a and direction_b booleans."
            )
        # Caller supplied directions relative to their input edge orientation -> flip if contour reversed
        base_dir_a = bool(direction_a)
        base_dir_b = bool(direction_b)
        final_dir_a = (not base_dir_a) if geom_a.winding_reversed else base_dir_a
        final_dir_b = (not base_dir_b) if geom_b.winding_reversed else base_dir_b
        resolved_mode = "explicit"
    elif mode in ("start_to_end", "start_to_start"):
        base_dir_a = True
        base_dir_b = False if mode == "start_to_end" else True
        final_dir_a = (not base_dir_a) if geom_a.winding_reversed else base_dir_a
        final_dir_b = (not base_dir_b) if geom_b.winding_reversed else base_dir_b
        resolved_mode = mode
    else:
        # auto_2d_antiparallel operates directly on the normalized CCW 2D segments
        ua = _unit_chord(seg_a)
        ub = _unit_chord(seg_b)
        cos_theta = ua[0] * ub[0] + ua[1] * ub[1]
        if abs(cos_theta) < PARALLEL_COS_THRESHOLD:
            raise SeamValidationError(
                f"Seam #{seam_index} ({pattern_a_name}.E{mapped_edge_a} <-> {pattern_b_name}.E{mapped_edge_b}): "
                f"2D edges are rotated/non-parallel (cos={cos_theta:.3f}, |cos| < {PARALLEL_COS_THRESHOLD}); "
                "specify explicit pairing='start_to_end' or 'start_to_start' to prevent twisted seams."
            )
        if cos_theta <= -PARALLEL_COS_THRESHOLD:
            # Opposite travel in CCW 2D space (standard facing edges) -> start_to_end
            final_dir_a, final_dir_b = True, False
            resolved_mode = "auto_2d_antiparallel->start_to_end"
        else:
            # Same travel direction in 2D space -> start_to_start
            final_dir_a, final_dir_b = True, True
            resolved_mode = "auto_2d_antiparallel->start_to_start"

    # 2. Check estimated arc-length ratio before sending to host
    len_a = seg_a.approx_arc_length_mm
    len_b = seg_b.approx_arc_length_mm
    if len_a <= 0 or len_b <= 0:
        raise SeamValidationError(
            f"Seam #{seam_index}: non-positive segment length ({len_a}mm vs {len_b}mm)."
        )

    min_r = GATHER_SEAM_MIN_RATIO if allow_gather_pleat else FLAT_SEAM_MIN_RATIO
    max_r = GATHER_SEAM_MAX_RATIO if allow_gather_pleat else FLAT_SEAM_MAX_RATIO
    ratio = len_a / len_b
    if not (min_r <= ratio <= max_r):
        raise SeamValidationError(
            f"Seam #{seam_index} ({pattern_a_name}.E{mapped_edge_a} [{len_a:.1f}mm] <-> "
            f"{pattern_b_name}.E{mapped_edge_b} [{len_b:.1f}mm]): estimated arc-length ratio "
            f"{ratio:.3f} is outside [{min_r}, {max_r}]. Set allow_gather_pleat=True if gathering is intended."
        )

    return ResolvedSeamSpec(
        pattern_a_name=pattern_a_name,
        edge_a=mapped_edge_a,
        pattern_b_name=pattern_b_name,
        edge_b=mapped_edge_b,
        direction_a=final_dir_a,
        direction_b=final_dir_b,
        original_edge_a=int(raw_edge_a),
        original_edge_b=int(raw_edge_b),
        remapped_a=geom_a.winding_reversed,
        remapped_b=geom_b.winding_reversed,
        pairing_mode_used=resolved_mode,
        approx_length_a_mm=round(len_a, 3),
        approx_length_b_mm=round(len_b, 3),
        approx_length_ratio=round(ratio, 4),
        allow_gather_pleat=bool(allow_gather_pleat),
        min_length_ratio=min_r,
        max_length_ratio=max_r,
    )
