"""Measure an upright drape without assuming a particular avatar or garment."""

from math import atan2, hypot, isfinite, tau
from statistics import median


def drape_profile(vertices, center_xz, heights, band_mm, sectors=36):
    """Sector extrema and horizontal spans from sampled garment vertices."""
    cx, cz = center_xz
    if not (
        1 <= len(heights) <= 16
        and 0 < band_mm <= 200
        and all(isfinite(v) for v in [cx, cz, *heights])
    ):
        raise ValueError("Specify a finite centre, 1..16 section heights and a band in (0,200] mm.")
    if not vertices:
        raise ValueError("No cloth vertices.")
    high = [None] * sectors
    low = [None] * sectors
    for x, y, z in vertices:
        if x == cx and z == cz:
            continue
        i = round(atan2(x - cx, z - cz) * sectors / tau) % sectors
        if high[i] is None or y > high[i]:
            high[i] = y
        if low[i] is None or y < low[i]:
            low[i] = y

    def extrema(values):
        valid = [v for v in values if v is not None]
        if not valid:
            return None
        return dict(
            range_mm=round(max(valid) - min(valid), 2),
            median_y_mm=round(median(valid), 2),
            **{
                key: round(values[i], 2) if values[i] is not None else None
                for i, key in zip(
                    range(0, sectors, sectors // 4),
                    ["front_y_mm", "positive_x_y_mm", "back_y_mm", "negative_x_y_mm"],
                    strict=True,
                )
            },
        )

    sections = []
    for height in heights:
        points = [(x, z) for x, y, z in vertices if abs(y - height) <= band_mm / 2]
        record = dict(y_mm=height, samples=len(points))
        if points:
            xs, zs = zip(*points, strict=True)
            radii = [hypot(x - cx, z - cz) for x, z in points]
            record.update(
                width_mm=round(max(xs) - min(xs), 2),
                depth_mm=round(max(zs) - min(zs), 2),
                outer_radius_mm=round(max(radii), 2),
            )
        sections.append(record)
    return dict(
        covered_sectors=sectors - high.count(None),
        sector_count=sectors,
        upper=extrema(high),
        lower=extrema(low),
        sections=sections,
    )
