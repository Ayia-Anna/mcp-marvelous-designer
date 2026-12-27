"""Synthetic surface queries for marker-free cloth pre-positioning."""

from math import dist, sqrt

import pytest

from md_mcp_server.cad import surface_clearance as skin

_PLANE = """v -10 -10 0
v 10 -10 0
v 10 10 0
v -10 10 0
f 1 2 3 4
"""


def _mesh(tmp_path, obj=_PLANE):
    path = tmp_path / "sheet.obj"
    path.write_text(obj, encoding="utf-8")
    return skin.ClearanceSurface.from_obj(path)


def test_inclined_surface_clears_inside_contact_and_nearby_vertices(tmp_path):
    # x + y + z = 30, facing along (1,1,1).
    surface = _mesh(tmp_path, "v 30 0 0\nv 0 30 0\nv 0 0 30\nf 1 2 3\n")
    points = [(8, 8, 8), (10, 10, 10), (10.5, 10.5, 10.5), (20, 20, 20)]
    new, info = surface.clear(points, [], sqrt(3), 20)
    for p in new[:3]:
        assert p == pytest.approx((11, 11, 11))
    assert new[3] == points[3]
    assert points[0] == (8, 8, 8)
    assert info["min_before_mm"] == pytest.approx(-2 * sqrt(3))
    assert info["min_after_mm"] == pytest.approx(sqrt(3))
    assert info["max_displacement_mm"] == pytest.approx(3 * sqrt(3))
    assert info["remaining_vertices"] == 0
    assert info["moved_vertices"] == 3
    assert surface.clear(new, [], sqrt(3), 20)[1]["iterations"] == 0


def test_finite_edges_and_corners_use_distance_to_closest_feature(tmp_path):
    surface = _mesh(tmp_path)
    new, info = surface.clear([(13, 0, 4), (-10, 13, 4), (-13, -14, 0), (22, 0, 1)], [], 10, 20)
    assert new[0] == pytest.approx((16, 0, 8))
    assert new[1] == pytest.approx((-10, 16, 8))
    assert new[2] == pytest.approx((-16, -18, 0))
    assert new[3] == (22, 0, 1)
    assert info["remaining_vertices"] == 0


def test_nearest_face_can_have_distant_center(tmp_path):
    sheet = "v -1 -1 0\nv 1000 -1 0\nv -1 1000 0\nf 1 2 3\n"
    # Many misleading nearby centroids, all at least 10 mm below the cloth.
    for i in range(1, 25):
        sheet += f"v 0 0 -{i + 10}\nv 2 0 -{i + 10}\nv 0 2 -{i + 10}\nf -3 -2 -1\n"
    result, report = _mesh(tmp_path, sheet).clear([(0, 0, -1)], [], 4, 10)
    assert report["min_before_mm"] == pytest.approx(-1)
    assert result[0] == pytest.approx((0, 0, 4))


def test_clamp_limits_total_move_and_reports_residual(tmp_path):
    mesh = _mesh(tmp_path)
    points = [(0, 0, -2), (2, 0, 2), (1, 1, 1)]
    new, summary = mesh.clear(points, [(0, 1, 2)], 3, 3)
    assert new[0][2] == pytest.approx(1)
    assert summary["remaining_vertices"] == 1
    assert summary["min_after_mm"] == pytest.approx(1)
    assert max(dist(p, q) for p, q in zip(points, new, strict=True)) <= 3
    unchanged, report = mesh.clear(points, [], 3, 0)
    assert unchanged == points
    assert report["remaining_vertices"] == 3
    assert report["iterations"] == 0


def test_another_face_can_become_nearest_and_total_motion_stays_bounded(tmp_path):
    wall = "v 0 -10 -10\nv 0 10 -10\nv 0 10 10\nv 0 -10 10\nf 5 6 7 8\n"
    corner = _mesh(tmp_path, _PLANE + wall)
    new, report = corner.clear([(0, 0, 0)], [], 2, 3)
    assert new == [(2, 0, 2)]
    assert report["iterations"] == 2
    new, report = corner.clear([(0, 0, 0)], [], 2, 2.5)
    assert dist(new[0], (0, 0, 0)) == pytest.approx(2.5)
    assert report["remaining_vertices"] == 1


def test_blend_follows_mesh_not_nearby_disconnected_cloth(tmp_path):
    mesh = _mesh(tmp_path)
    points = [(0, 0, -2), (0, 4, 2.2), (4, 0, 2.2), (0, 4, 2.2)]
    new, summary = mesh.clear(points, [(0, 1, 2)], 2, 20)
    assert new[0][2] == pytest.approx(2)
    assert 2.2 < new[1][2] < 6.2
    assert new[1][2] == pytest.approx(new[2][2])
    assert new[3] == points[3]
    assert summary["moved_vertices"] == 3


def test_degenerate_faces_ignored_only_with_real_faces(tmp_path):
    blank = "v 0 0 0\nv 1 0 0\nv 2 0 0\nf 1 2 3\n"
    with pytest.raises(ValueError, match="No usable"):
        _mesh(tmp_path, blank)
    result, _ = _mesh(tmp_path, blank + "v 0 1 0\nf 4 2 1\n").clear([(0, 0, 0)], [], 1, 4)
    assert result == [(0, 0, -1)]


@pytest.mark.parametrize(
    ("points", "triangles", "pad", "cap"),
    [
        ([], [], 1, 2),
        ([(0, 0)], [], 1, 2),
        ([(float("nan"), 1, 2)], [], 1, 2),
        ([(0, 0, 1)], [], -1, 2),
        ([(0, 0, 1)], [], 1, True),
        ([(0, 0, 1)], [], 1, float("inf")),
        ([(0, 0, 1)], [(0, 1, 2)], 1, 2),
        ([(0, 0, 1)] * 3, [(0, 1, 1)], 1, 2),
        ([(0, 0, 1)] * 3, [(0, -1, 2)], 1, 2),
    ],
)
def test_invalid_mesh_or_clearance_rejected(tmp_path, points, triangles, pad, cap):
    with pytest.raises(ValueError):
        _mesh(tmp_path).clear(points, triangles, pad, cap)


def test_query_budget_refuses_partial_results(tmp_path, monkeypatch):
    mesh = _mesh(tmp_path)
    monkeypatch.setattr(skin, "_MAX_VISITS", 2)
    with pytest.raises(ValueError, match="budget"):
        mesh.clear([(1, 1, 0)] * 5, [], 2, 4)
