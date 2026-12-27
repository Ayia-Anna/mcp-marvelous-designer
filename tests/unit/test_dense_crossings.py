"""Exact self-intersection checks on densely sampled synthetic sheets."""

from itertools import product

import pytest

from md_mcp_server.vision import crossings as geometry


def _triangle(i, a, b, c):
    axes = list(zip(a, b, c, strict=True))
    return (i, i + 1, i + 2), (a, b, c), tuple(map(min, axes)) + tuple(map(max, axes))


def _sheets():
    # Each sheet fits in a single coarse cell. Its disjoint facets are small
    # enough to separate broad-phase candidates without weakening any limit.
    cloth = []
    for left in (-28, 0, 28):
        for i, j in product(range(58), repeat=2):
            x, y = left + 1 + i / 5, 1 + j / 5
            cloth.append(_triangle(3 * len(cloth), (x, y, 0), (x + 0.16, y, 0), (x, y + 0.16, 0)))
        # A needle passes through just the first triangle on each sheet.
        x = left + 1.04
        cloth.append(_triangle(3 * len(cloth), (x, 1.04, -1), (x, 1.04, 1), (x + 0.05, 1.04, 0)))
    return cloth


def test_dense_sheet_workload_stays_bounded_without_dropping_crossings():
    cloth = _sheets()
    report = geometry.crossings(cloth, components=True)
    assert report["triangle_pairs"] == report["between_component_pairs"] == 3
    assert sorted(report["examples_mm"]) == [[x, 1.04, 0] for x in (-26.96, 1.04, 29.04)]
    assert len(report["component_pairs"]) == 3
    assert geometry.crossings(cloth[::-1], components=True) == report
    assert geometry.crossings(cloth)["triangle_pairs"] == 3


def _fine_strip():
    return [
        _triangle(i * 3 + 6, (i, 100, 0), (i + 0.1, 100, 0), (i, 100.2, 0)) for i in range(5000)
    ]


def test_shared_cells_and_negative_boundaries_preserve_one_witness_per_pair():
    # Both boxes span many cells. The proper hit lies exactly on a grid plane.
    pair = [
        _triangle(0, (-12, -8, 0), (8, -8, 0), (-12, 8, 0)),
        _triangle(3, (-8, -6, -2), (-8, 6, 2), (-4, 5, 2)),
    ]
    reference = geometry.crossings(pair, components=True)
    assert reference["triangle_pairs"] == 1
    assert geometry.crossings(_fine_strip() + pair, components=True) == reference


def test_mixed_resolutions_keep_valid_large_faces_and_existing_limits(monkeypatch):
    small = _fine_strip()
    pair = [
        _triangle(0, (0, 0, 0), (140, 0, 0), (0, 140, 0)),
        _triangle(3, (1, 1, -1), (1, 1, 1), (4, 1, 0)),
    ]
    assert geometry._self_spacing(small) < geometry._CELL_MM
    assert geometry._self_spacing(small + pair) == geometry._CELL_MM
    assert geometry.crossings(small + pair)["triangle_pairs"] == 1
    monkeypatch.setattr(geometry, "_MAX_ENTRIES", len(small) - 1)
    assert geometry._self_spacing(small) == geometry._CELL_MM
    with pytest.raises(ValueError, match="budget"):
        geometry.crossings(small)
