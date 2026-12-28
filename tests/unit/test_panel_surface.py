"""Analytic checks of material-space frames, attachment and support sections."""

from math import cos, dist, exp, sin, sqrt, tau

import pytest
from pydantic import TypeAdapter

from md_mcp_server.cad.panel_surface import (
    FollowPanel,
    LocalOffset,
    MaterialSurface,
    Placement,
    PlanePanel,
    Section,
    WrapPanel,
    map_panel,
    measure_sections,
)


def test_local_offset_uses_material_distances_and_world_direction():
    spec = LocalOffset(
        kind="local_offset", center_uv_mm=(0, 0), radii_mm=(5, 10), delta_mm=(0, -3, 4)
    )
    uv = [(9, 25), (14, 25), (19, 25), (14, 35)]
    xyz = [(5, 4, 0), (5, 9, 0), (5, 14, 0), (5, 9, 10)]
    moved = spec.apply(uv, xyz)
    assert moved[1] == (5, 6, 4)
    for i in (0, 2, 3):
        assert dist(moved[i], xyz[i]) == pytest.approx(5 * exp(-1))
    for fields in (dict(center_uv_mm=(60, 40)), dict(delta_mm=(6, 0, 0)), dict(delta_mm=(0, 0, 0))):
        with pytest.raises(ValueError):
            spec.model_copy(update=fields).apply(uv, xyz)


def _station(t, center=None, radii=(30, 20), **axes):
    return Section(t=t, center_mm=center or (0, t * 80, 0), radii_mm=radii, sweep_deg=180, **axes)


def _wrap(*stations, **options):
    return WrapPanel(kind="wrap", stations=stations or [_station(0), _station(1)], **options)


def test_reverse_width_holds_a_mirrored_lining_inside_the_same_bend():
    points = [(-30, 0), (60, 0), (51, 42), (10, 80)]
    lining = [(120 - x, y + 20) for x, y in points]
    stations = [_station(0, radii=(40, 40)), _station(1, radii=(40, 40), up=(0, 1, -0.5))]
    outer = map_panel(points, _wrap(*stations))
    inner = map_panel(
        lining,
        _wrap(*(s.model_copy(update={"radii_mm": (37, 37)}) for s in stations), reverse_u=True),
    )
    for a, b in zip(outer, inner, strict=True):
        assert 2.8 < dist(a, b) <= 3.001
    aligned = map_panel(lining, _wrap(*stations, reverse_u=True))
    for actual, expected in zip(aligned, outer, strict=True):
        assert actual == pytest.approx(expected)
    with pytest.raises(ValueError):
        _wrap(reverse_u="true")


def _surface():
    # Host bottom centre lies far from its UV origin. The two triangle
    # indices have opposite winding, but both material faces should point +Z.
    uv = [(-140, 300), (-100, 300), (-100, 360), (-140, 360)]
    xyz = [(u + 120, v - 300, 100) for u, v in uv]
    return MaterialSurface(uv, xyz, [(0, 1, 2), (3, 2, 0)])


def _follow(**opts):
    data = dict(kind="follow", host="sheet", center_uv_mm=(0, 30), offset_mm=3)
    return FollowPanel(**(data | opts))


def test_plane_uses_material_bounds_not_centroid_and_orthonormalizes_axes():
    uv = [(190, -60), (200, -40), (200, -60), (195, -50)]
    spec = PlanePanel(kind="plane", center_mm=(7, 2, 1), up=(3, 4, 0), front=(3, 4, 2))
    xyz = map_panel(uv, spec)
    assert xyz[0] == pytest.approx((-3, -3, 1))
    assert xyz[1] == pytest.approx((17, 7, 1))
    assert xyz[-1] == pytest.approx(spec.center_mm)
    assert dist(xyz[1], xyz[2]) == pytest.approx(20)
    assert dist(xyz[0], xyz[2]) == pytest.approx(10)


@pytest.mark.parametrize("sign", [-1, 1])
def test_wrap_accounts_for_offset_rows_and_front_direction(sign):
    uv = [(200, -70), (300, -70), (250, -70), (275, 10)]
    xyz = map_panel(uv, _wrap(front=(0, 0, sign)))
    assert xyz[0] == pytest.approx((-30 * sign, 0, 0))
    assert xyz[1] == pytest.approx((30 * sign, 0, 0))
    assert xyz[2] == pytest.approx((0, 0, 20 * sign))
    # The top row occupies a fraction of the sweep rather than the full width.
    assert xyz[3] == pytest.approx((30 * sign / sqrt(2), 80, 20 * sign / sqrt(2)))


def test_oblique_axis_and_nonuniform_station_interpolation():
    spec = _wrap(
        _station(0, (0, 0, 5)),
        _station(0.25, (12, 16, 5), (35, 24)),
        _station(1, (48, 64, 5), (35, 30)),
        up=(3, 4, 0),
    )
    uv = [(10, 50), (90, 50), (50, 70), (50, 100), (50, 130)]
    xyz = map_panel(uv, spec)
    assert xyz[0] == pytest.approx((-24, 18, 5))
    assert xyz[1] == pytest.approx((24, -18, 5))
    assert xyz[2] == pytest.approx((12, 16, 29))
    assert xyz[3] == pytest.approx((30, 40, 32))
    assert xyz[4] == pytest.approx((48, 64, 35))


def test_local_frame_can_turn_along_the_path():
    spec = _wrap(_station(0), _station(1, front=(3, 0, 4)))
    xyz = map_panel([(-5, 0), (5, 0), (0, 0), (0, 40), (0, 80)], spec)
    assert xyz[2] == pytest.approx((0, 0, 20))
    assert xyz[3] == pytest.approx((6, 40, 18))
    assert xyz[4] == pytest.approx((12, 80, 16))


@pytest.mark.parametrize("sign", [-1, 1])
def test_return_is_pivoted_about_the_fold_line_with_signed_depth(sign):
    uv = [(10, 14), (30, 14), (20, 4), (20, 14), (20, 94)]
    xyz = map_panel(uv, _wrap(turn_mm=10, turn_deg=120 * sign))
    assert xyz[2] == pytest.approx((0, 5, 20 + sign * sqrt(75)))
    assert dist(xyz[2], xyz[3]) == pytest.approx(10)
    assert xyz[3] == pytest.approx((0, 0, 20))
    assert xyz[4] == pytest.approx((0, 80, 20))


@pytest.mark.parametrize("gap", [-2, 3])
def test_follow_applies_scale_then_rotation_across_both_faces(gap):
    uv = [(400, -4), (408, -4), (408, 4), (400, 4), (404, 0)]
    spec = _follow(center_uv_mm=(1, 30), offset_mm=gap, rotation_deg=90, scale=(2, 0.5))
    xyz = _surface().follow(uv, spec)
    expected = [(3, 22), (3, 38), (-1, 38), (-1, 22), (1, 30)]
    for p, (x, y) in zip(xyz, expected, strict=True):
        assert p == pytest.approx((x, y, 100 + gap))


def test_follow_uses_the_actual_bent_host_and_local_normal():
    uv = [(0, 0), (10, 0), (20, 0), (0, 20), (10, 20), (20, 20)]
    xyz = [(min(u, 10), v, -max(0, u - 10)) for u, v in uv]
    host = MaterialSurface(uv, xyz, [(0, 1, 3), (1, 4, 3), (1, 2, 4), (2, 5, 4)])
    strip = [(0, 0), (10, 0), (10, 8), (0, 8)]
    placed = host.follow(strip, _follow(center_uv_mm=(0, 10)))
    assert placed[0] == pytest.approx((5, 6, 3))
    assert placed[1] == pytest.approx((13, 6, -5))
    assert placed[2] == pytest.approx((13, 14, -5))
    assert placed[3] == pytest.approx((5, 14, 3))


def test_follow_does_not_extrapolate_inside_host_bounds_but_outside_its_cut():
    uv = [(0, 0), (40, 0), (0, 40)]
    host = MaterialSurface(uv, [(u, v, 0) for u, v in uv], [(0, 1, 2)])
    with pytest.raises(ValueError, match="leaves"):
        host.follow([(0, 0), (10, 0), (10, 10)], _follow(center_uv_mm=(0, 20)))
    with pytest.raises(ValueError, match="Degenerate"):
        MaterialSurface([(1, 2), (2, 4), (3, 6)], [(0, 0, 0)] * 3, [(0, 1, 2)])


def test_follow_rejects_missing_mesh_data_and_extreme_index_cost():
    uv = [(0, 0), (10, 0), (0, 10)]
    xyz = [(u, v, 0) for u, v in uv]
    with pytest.raises(ValueError):
        MaterialSurface(uv, xyz, [])
    with pytest.raises(ValueError):
        MaterialSurface(uv, xyz[:2], [(0, 1, 2)])
    with pytest.raises(ValueError, match="budget"):
        MaterialSurface([(0, 0), (2e6, 0), (0, 1e-8)], xyz, [(0, 1, 2)])


def _ring(y, x=15, a=80, b=50, n=128):
    return [(x + a * sin(tau * i / n), y, 30 + b * cos(tau * i / n)) for i in range(n)]


def test_sections_return_applicable_front_and_back_for_rotated_support():
    levels = [15, 25, 55]
    points = [p for y in levels for p in _ring(y)]
    report = measure_sections(points, levels, 5, (3, 0), 8, False)
    front, back = [
        TypeAdapter(Placement).validate_python(report[side]) for side in ("front", "back")
    ]
    assert [s.t for s in front.stations] == [0, 0.25, 1]
    assert front.stations[1].center_mm == pytest.approx((15, 25, 30))
    assert front.stations[1].radii_mm == pytest.approx((58, 88))
    uv = [(-40, 0), (40, 40), (0, 10)]
    assert map_panel(uv, front)[-1] == pytest.approx((103, 25, 30))
    assert map_panel(uv, back)[-1] == pytest.approx((-73, 25, 30))


def test_core_selection_reports_excluded_side_lobes():
    points = []
    for y in [10, 50]:
        points.extend(_ring(y))
        for x in [-160, 190]:
            points.extend(_ring(y, x, 20, 20, 32))
    core = measure_sections(points, [10, 50], 6, (0, 1), 0, True)
    all_pts = measure_sections(points, [10, 50], 6, (0, 1), 0, False)
    for row in core["sections"]:
        assert (row["selected"], row["excluded"]) == (128, 64)
        assert row["half_extents_mm"] == pytest.approx((80, 50))
    assert all(row["excluded"] == 0 for row in all_pts["sections"])
    assert all_pts["sections"][0]["half_extents_mm"] == pytest.approx((195, 50))


def test_elliptical_seed_covers_nonelliptical_extrema_before_padding():
    pts = [(x, y, z) for y in [0, 10] for x in [-30, 0, 30] for z in [-10, 0, 10]]
    result = measure_sections(pts, [0, 10], 1, (0, 1), 2, False)
    assert result["sections"][0]["enclosure_factor"] == pytest.approx(sqrt(2))
    assert result["front"]["stations"][0]["radii_mm"] == pytest.approx(
        (30 * sqrt(2) + 2, 10 * sqrt(2) + 2)
    )


@pytest.mark.parametrize(
    "invalid",
    [
        lambda: _wrap(_station(0.1), _station(1)),
        lambda: _wrap(_station(0), _station(0.4), _station(0.3), _station(1)),
        lambda: _wrap(_station(0), _station(1, (0, 0, 0))),
        lambda: _wrap(drift=5),
        lambda: _station(0, radii=(0, 2)),
        lambda: _follow(host="   "),
        lambda: _follow(offset_mm=0),
        lambda: _follow(scale=(0, 1)),
        lambda: _follow(scale=(2, 11)),
        lambda: _follow(scale=(True, "2")),
        lambda: PlanePanel(kind="plane", center_mm=(0, 0, float("nan"))),
        lambda: TypeAdapter(Placement).validate_python({"kind": "unknown"}),
    ],
)
def test_invalid_mapping_requests(invalid):
    with pytest.raises(ValueError):
        invalid()


@pytest.mark.parametrize(
    "spec",
    [
        _wrap(up=(0, 0, 0)),
        _wrap(_station(0), _station(1, (0, -50, 0))),
        _wrap(_station(0), _station(1, front=(0, 0, -1))),
        _wrap(turn_mm=40),
        _wrap(turn_mm=25, turn_deg=-90),
        PlanePanel(kind="plane", center_mm=(0, 0, 0), front=(0, 1, 0)),
    ],
)
def test_reject_ambiguous_frames_and_impossible_returns(spec):
    with pytest.raises(ValueError):
        map_panel([(0, 0), (100, 0), (0, 80)], spec)


def test_reject_degenerate_cut_and_unusable_samples():
    with pytest.raises(ValueError, match="width and height"):
        map_panel([(0, 0), (0, 30)], _wrap())
    with pytest.raises(ValueError, match="increasing"):
        measure_sections([], [10, 10], 1, (0, 1), 0, False)
    with pytest.raises(ValueError, match="Insufficient"):
        measure_sections(_ring(10), [10, 20], 1, (0, 1), 0, False)
    with pytest.raises(ValueError, match="narrow"):
        measure_sections(_ring(10, b=0.1), [10, 20], 1, (0, 1), 0, False)
    with pytest.raises(ValueError):
        measure_sections(_ring(10), [10, 20], 1, (0, 0), 0, False)
