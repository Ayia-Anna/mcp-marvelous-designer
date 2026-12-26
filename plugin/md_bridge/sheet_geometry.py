"""Validate a bounded sheet and serialize it without any host dependencies."""

import math

MAX_SHEETS = 48
MAX_OBJ_BYTES = 12 * 1024 * 1024
MAX_BATCH_BYTES = 96 * 1024 * 1024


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
