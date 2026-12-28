"""Analytic material strips, holes and discontinuities. No live host."""

import json
from math import cos, radians, sin, sqrt
from unittest.mock import Mock

import pytest
from test_native_copy import _project

from md_mcp_server.cad.native_copy import _Mesh
from md_mcp_server.cad.panel_folds import SeamProbe, _seam_reading, _seam_side, sample_panel_folds
from md_mcp_server.cad.spatial import blend
from md_mcp_server.config import ServerConfig
from md_mcp_server.server import create_server


def _grid(xs, ys, *, hole=None):
    uv = [(x, y) for y in ys for x in xs]
    faces = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            if (i, j) != hole:
                a = i + j * len(xs)
                b = a + len(xs)
                # Mixed triangle winding must not turn a flat surface into a sharp bend.
                faces.extend([(a, a + 1, b + 1), (a, b, b + 1)])
    return _Mesh(uv, [(x, y, 0) for x, y in uv], faces)


def _strip(angle, scale=1):
    m = _grid([-10, 0, 10], [0, 5, 10])
    m.xyz = [
        (scale * x, y, 0)
        if x <= 0
        else (scale * x * cos(radians(angle)), y, scale * x * sin(radians(angle)))
        for x, y in m.uv
    ]
    m.uv = [(x + 240, y - 319) for x, y in m.uv]
    return m


@pytest.mark.parametrize("angle", [0, 35, -87, 120, 180])
def test_foldback_separate_from_material_stretch_and_intent(angle):
    result = sample_panel_folds(_strip(angle, 1.2), (-10, 5), (10, 5), [0, 5, -5, 2, -1])
    assert result["origin_material_mm"] == (240, -319)
    assert "intentional" in result["note"]
    for scan in result["samples"]:
        assert scan["continuous"] and scan["coverage"] == 1
        (run,) = scan["runs"]
        assert run["material_length_mm"] == 20
        assert run["path_to_material"] == pytest.approx(1.2)
        assert run["path_3d_mm"] == pytest.approx(24)
        assert run["chord_3d_mm"] == pytest.approx(24 * cos(radians(angle / 2)))
        assert run["chord_to_path"] == pytest.approx(cos(radians(angle / 2)))
        assert run["max_chord_gap_mm"] == pytest.approx(12 * abs(sin(radians(angle / 2))))
        assert run["max_bend_deg"] == pytest.approx(abs(angle))
        if angle:
            assert run["bend_uv_mm"] == pytest.approx((0, 5 + scan["offset_mm"]))
            assert run["bend_world_mm"] == pytest.approx((0, 5 + scan["offset_mm"], 0))


def test_coincident_hinge_and_oblique_probe():
    m = _strip(105)
    vertical, shifted = sample_panel_folds(m, (0, 0), (0, 10), [0, 3])["samples"]
    (run,) = vertical["runs"]
    assert run["path_3d_mm"] == 10 and run["chord_to_path"] == 1
    assert run["max_bend_deg"] == pytest.approx(105)
    assert shifted["runs"][0]["start_uv_mm"] == (-3, 0)
    assert shifted["runs"][0]["max_bend_deg"] == 0
    (diagonal,) = sample_panel_folds(m, (10, 10), (-10, 0))["samples"][0]["runs"]
    assert diagonal["path_3d_mm"] == pytest.approx(sqrt(500))
    assert diagonal["max_bend_deg"] == pytest.approx(105)
    assert diagonal["bend_uv_mm"] == pytest.approx((0, 5))


def test_offsets_follow_sloping_boundary_with_constant_end_span():
    m = _grid([-10, 10], [0, 10])
    m.uv[-1], m.xyz[-1] = (5, 10), (5, 10, 0)
    probes = sample_panel_folds(m, (-15, 5), (15, 5), [5, 0, -5, 10], 8)["samples"]
    for sample, x in zip(probes[:-1], (5, 7.5, 10), strict=True):
        assert sample["coverage"] == pytest.approx((x + 10) / 30)
        assert not sample["continuous"]
        (run,) = sample["runs"]
        assert run["end_uv_mm"][0] == pytest.approx(x)
        assert run["start_uv_mm"][0] == pytest.approx(x - 8)
        assert not run["truncated"] and run["material_length_mm"] == 8
        assert run["path_3d_mm"] == pytest.approx(8)
    assert not probes[-1]["runs"] and probes[-1]["coverage"] == 0
    # A sharp crease outside the selected window must not affect the reading.
    run = sample_panel_folds(_strip(135), (10, 3), (-10, 3), end_span_mm=3)["samples"][0]["runs"][0]
    assert run["start_uv_mm"] == (-7, 3) and run["max_bend_deg"] is None


def test_hole_separates_paths_but_boundary_is_counted_once():
    m = _grid([-15, -5, 5, 15], [0, 10, 20, 30], hole=(1, 1))
    inside, rim = sample_panel_folds(m, (-15, 15), (15, 15), [0, 5], 12)["samples"]
    assert inside["coverage"] == pytest.approx(2 / 3) and not inside["continuous"]
    assert len(inside["runs"]) == 2
    for run in inside["runs"]:
        assert run["truncated"] and run["material_length_mm"] == 10
        assert run["path_3d_mm"] == pytest.approx(10)
    assert rim["continuous"] and len(rim["runs"]) == 1
    assert rim["runs"][0]["material_length_mm"] == 12
    assert rim["runs"][0]["available_mm"] == 30
    # A hole cannot be counted as a full-length trace. Two explicit windows may fit.
    partial = sample_panel_folds(m, (-15, 15), (15, 15))["summary"]
    assert partial["complete_runs"] == 0
    assert partial["tightest"] is partial["sharpest"] is None
    windows = sample_panel_folds(m, (-15, 15), (15, 15), end_span_mm=10)["summary"]
    assert windows["complete_runs"] == 2 and windows["complete_offsets"] == 1


def test_summary_keeps_eligible_neighbors_and_excludes_truncated_extremes():
    bands = _Mesh([], [], [])
    for i, angle in enumerate((30, 120, 45, 180, 5)):
        width = 5 if i == 3 else 10
        strip = _grid([-width, 0, width], [2 * i, 2 * i + 1])
        first = len(bands.uv)
        bands.uv.extend(strip.uv)
        bands.xyz.extend(
            (x, y, 0) if x <= 0 else (x * cos(radians(angle)), y, x * sin(radians(angle)))
            for x, y in strip.uv
        )
        bands.faces.extend(tuple(first + j for j in tri) for tri in strip.faces)
    result = sample_panel_folds(bands, (-13, 0.5), (13, 0.5), [4, 6, 0, 8, 2], 20)
    summary = result["summary"]
    assert summary["complete_runs"] == summary["complete_offsets"] == 4
    assert summary["min_chord_to_path"] == pytest.approx(0.5)
    assert summary["max_bend_deg"] == pytest.approx(120)
    for extremum in (summary["tightest"], summary["sharpest"]):
        assert extremum["offset_mm"] == 2 and extremum["run_index"] == 0
        assert extremum["bend_uv_mm"] == pytest.approx((0, 2.5))
        assert extremum["bend_world_mm"] == pytest.approx((0, 2.5, 0))
        assert [row["offset_mm"] for row in extremum["neighbors"]] == [0, 4]
    # A shorter or missing intervening sample is not replaced by a distant one.
    summary = sample_panel_folds(bands, (-13, 0.5), (13, 0.5), [2, 6, 8], 20)["summary"]
    assert summary["tightest"]["neighbors"] == []
    assert "alone does not indicate a defect" in result["note"]


def test_unwelded_edges_and_disconnected_fans_are_not_bridged():
    left, right = _grid([-10, 0], [0, 10]), _grid([0, 10], [0, 10])
    strip = _Mesh(
        left.uv + right.uv,
        left.xyz + [(x, y, 100) for x, y, _ in right.xyz],
        left.faces + [tuple(i + 4 for i in f) for f in right.faces],
    )
    uv = [(-10, 0), (0, 5), (-10, 10), (10, 10), (10, 0)]
    bow = _Mesh(uv, [(x, y, 0) for x, y in uv], [(0, 1, 2), (1, 3, 4)])
    for mesh in (strip, bow):
        scan = sample_panel_folds(mesh, (-10, 5), (10, 5))["samples"][0]
        assert scan["coverage"] == 1 and not scan["continuous"]
        assert [run["path_3d_mm"] for run in scan["runs"]] == [10, 10]
    tangent = sample_panel_folds(bow, (-1, 0), (1, 0))["samples"][0]
    assert not tangent["runs"]


def test_overlaps_degeneracy_and_bad_inputs_are_rejected():
    m = _strip(15)
    for offsets in ([], [0, 0], [float("inf")], [True], list(range(65))):
        with pytest.raises(ValueError):
            sample_panel_folds(m, (-10, 0), (10, 0), offsets)
    with pytest.raises(ValueError, match="distinct endpoints"):
        sample_panel_folds(m, (0, 1), (0, 1))
    with pytest.raises(ValueError, match="positive"):
        sample_panel_folds(m, (0, 1), (1, 1), end_span_mm=-1)
    m.faces.append(m.faces[0])
    with pytest.raises(ValueError, match="Overlapping"):
        sample_panel_folds(m, (-10, 2), (10, 2))
    m.faces.pop()
    m.xyz[1] = m.xyz[0]
    with pytest.raises(ValueError, match="Degenerate"):
        sample_panel_folds(m, (-10, 2), (10, 2))


@pytest.mark.parametrize("angle", [0, 30, 90, 145, 180])
def test_seam_opening_uses_two_inward_traces_independent_of_world_axes(angle):
    origin = (53, -10, 120)
    u, v = (2, 2, 1), (2, -1, -2)  # Orthogonal, both of length 3

    def side(degrees):
        p = radians(degrees)
        tip = tuple(o + a * cos(p) + b * sin(p) for o, a, b in zip(origin, u, v, strict=True))
        return dict(
            continuous=True,
            run=dict(
                start_world_mm=origin,
                end_world_mm=tip,
                path_3d_mm=3,
                material_length_mm=3,
                stations_world_mm=[blend(origin, tip, t / 4) for t in range(5)],
            ),
        )

    a, b = side(0), side(angle)
    for left, right in [(a, b), (b, a)]:
        reading = _seam_reading(left, right, True)
        assert reading["status"] == "measured"
        assert reading["opening_deg"] == pytest.approx(angle)
        assert reading["chord_to_path"] == pytest.approx(sin(radians(angle / 2)))
        for key in ("side_a", "side_b"):
            assert reading[key]["projection"]["values"] == pytest.approx([-cos(radians(angle))] * 4)
    # A curved side consumes more path for the same chord. Do not normalize by chords.
    b["run"]["path_3d_mm"] = 6
    assert _seam_reading(a, b, True)["path_3d_mm"] == 9
    b["run"]["end_world_mm"] = origin
    assert _seam_reading(a, b, True)["status"] == "undefined_direction"


def test_projection_detects_a_return_then_extension_despite_opposed_chords():
    # Uneven tessellation and nonuniform stretch. Stations must still be 4 material mm apart.
    m = _grid([0, 2, 4, 7, 8, 12, 16], [0, 4])
    m.xyz = [(-x / 2 if x <= 8 else -4 + (x - 8) * 1.25, y, 0) for x, y in m.uv]

    def trace(mesh, start, end):
        run = sample_panel_folds(mesh, start, end, quarters=True)["samples"][0]["runs"][0]
        return dict(continuous=True, run=run)

    a = trace(_grid([-8, 0], [0, 4]), (4, 2), (-4, 2))
    b = trace(m, (-8, 2), (8, 2))
    result = _seam_reading(a, b, True)
    assert result["opening_deg"] == pytest.approx(180)
    assert result["side_b"]["projection"] == dict(step_material_mm=4, values=[-1, -1, 1, 1])
    assert result["side_a"]["projection"] == dict(step_material_mm=2, values=[1, 1, 1, 1])
    assert [pt[0] for pt in b["run"]["stations_world_mm"]] == pytest.approx([0, -2, -4, 1, 6])
    b["run"]["stations_world_mm"][1] = b["run"]["start_world_mm"]
    assert _seam_reading(a, b, True)["side_b"]["projection"]["values"][0] is None


@pytest.mark.parametrize("dart", [True, False])
def test_seam_stops_at_closed_dart_legs_or_hole_within_one_panel(dart):
    if dart:
        uv = [(-10, 0), (10, 0), (-10, 10), (-2, 10), (0, 5), (2, 10), (10, 10)]
        faces = [(0, 1, 4), (0, 4, 3), (0, 3, 2), (1, 6, 5), (1, 5, 4)]
        mesh = _Mesh(uv, [(x, y, 0) for x, y in uv], faces)
        # Both legs now map to exactly the same world line but remain distinct cuts.
        mesh.xyz[3] = mesh.xyz[5] = (0, 10, 0)
    else:
        mesh = _grid([-10, -2, 2, 10], [0, 5, 9, 10], hole=(1, 1))

    def trace(start, end):
        return _seam_side(
            mesh, SeamProbe(pattern_name="A", seam_uv_mm=[start, 8], end_uv_mm=[end, 8])
        )

    other = _seam_side(
        _grid([-20, -10], [0, 10]), SeamProbe(pattern_name="B", seam_uv_mm=[5, 8], end_uv_mm=[0, 8])
    )
    full = trace(-10, 10)
    assert full["run_count"] == 2 and full["coverage"] < 1
    assert full["run"]["end_uv_mm"][0] < 0
    result = _seam_reading(other, full, True)
    assert result["status"] == "incomplete_probe"
    assert result["seam_gap_mm"] == 0
    assert result["opening_deg"] is result["chord_to_path"] is None
    assert result["side_b"]["projection"] is None
    # A seam origin inside the gap may not be snapped to another material island.
    gap = _seam_reading(other, trace(0, 9), True)
    assert gap["status"] == "missing_seam_start" and gap["seam_gap_mm"] is None
    # The same panel can still be probed locally without crossing the cut.
    short = _seam_reading(other, trace(-10, -5), True)
    assert short["status"] == "measured" and short["opening_deg"] == pytest.approx(180)


@pytest.fixture
async def placed(tmp_path, monkeypatch):
    monkeypatch.delenv("MD_MCP_KNOWLEDGE_DIR", raising=False)
    (tmp_path / "policy.json").write_text(
        json.dumps(
            dict(
                writable_export_roots=[str(tmp_path)], private_runtime_dir=str(tmp_path / "private")
            )
        ),
        encoding="utf8",
    )
    mcp, client = create_server(ServerConfig(state_dir=tmp_path, toolsets=("authoring",)))
    client.call = Mock(side_effect=AssertionError("Unexpected host connection"))
    client.resolve_instance = Mock(side_effect=AssertionError("Unexpected host lookup"))
    source = tmp_path / "flat.zprj"
    saved = tmp_path / "placed.zprj"
    source.write_bytes(_project())
    try:
        edit = dict(
            source_path=str(source),
            output_path=str(saved),
            edits=[
                dict(pattern_name="One", placement=dict(kind="plane", center_mm=[0, 0, 0])),
                dict(
                    pattern_name="Two",
                    placement=dict(kind="plane", center_mm=[5, 0, 5], front=[-1, 0, 0]),
                ),
            ],
        )
        preview = await mcp.call_tool("md_prepare_native_copy", edit)
        assert not preview.is_error, preview.content
        edit.update(dry_run=False, preview_id=preview.structured_content["preview_id"])
        result = await mcp.call_tool("md_prepare_native_copy", edit)
        assert not result.is_error, result.content
        before = saved.read_bytes()
        yield mcp, str(saved)
        assert saved.read_bytes() == before
        client.call.assert_not_called()
        client.resolve_instance.assert_not_called()
    finally:
        client.close_all()


async def test_offline_measurement_through_registered_tool(placed):
    mcp, saved = placed
    tool = "md_measure_panel_folds"
    request = dict(
        source_path=saved,
        pattern_name="One",
        start_uv_mm=[-5, 2],
        end_uv_mm=[5, 2],
        offsets_mm=[0, 1],
        end_span_mm=8,
    )
    result = await mcp.call_tool(tool, request)
    assert not result.is_error, result.content
    data = result.structured_content
    assert "inspection.panel_folds" in data["knowledge"]["ids"]
    assert data["summary"]["complete_runs"] == 2
    assert data["draped"] and data["origin_material_mm"] == (-15, 30)
    assert [s["runs"][0]["path_3d_mm"] for s in data["samples"]] == pytest.approx([8, 8])
    for bad, reason in [
        (dict(source_path="relative.zprj"), "PERMISSION_DENIED"),
        (dict(pattern_name="Missing"), "INVALID_PARAMETERS"),
        (dict(offsets_mm=[3, 3]), "INVALID_PARAMETERS"),
    ]:
        error = await mcp.call_tool(tool, request | bad)
        assert error.is_error and reason in str(error.content)


async def test_coincident_starts_alone_cannot_confirm_a_join(placed):
    mcp, saved = placed
    a = dict(pattern_name="One", seam_uv_mm=[5, 2], end_uv_mm=[1, 2])
    b = dict(pattern_name="Two", seam_uv_mm=[-5, 2], end_uv_mm=[-1, 2])
    request = dict(source_path=saved, side_a=a, side_b=b)
    tool = "md_measure_seam_folds"
    for options, status, gap in [
        ({}, "unconfirmed_pair", 0),
        (dict(confirmed_pair=True, side_b=b | dict(seam_uv_mm=[-5, 3])), "separated_starts", 1),
        (dict(confirmed_pair=True, side_b=b | dict(end_uv_mm=[8, 2])), "incomplete_probe", 0),
        (
            dict(confirmed_pair=True, side_a=a | dict(seam_uv_mm=[5.1, 2])),
            "missing_seam_start",
            None,
        ),
    ]:
        result = await mcp.call_tool(tool, request | options)
        assert not result.is_error, result.content
        data = result.structured_content
        assert data["status"] == status and data["seam_gap_mm"] == pytest.approx(gap)
        assert data["opening_deg"] is data["chord_to_path"] is None
        assert data["side_a"]["projection"] is data["side_b"]["projection"] is None
    result = await mcp.call_tool(tool, request | dict(confirmed_pair=True))
    assert not result.is_error, result.content
    data = result.structured_content
    assert "inspection.panel_folds" in data["knowledge"]["ids"]
    assert data["status"] == "measured" and data["opening_deg"] == pytest.approx(90)
    assert data["chord_to_path"] == pytest.approx(sqrt(0.5))
    assert data["path_3d_mm"] == pytest.approx(8)
    for key in ("side_a", "side_b"):
        assert data[key]["run"]["chord_to_path"] == pytest.approx(1)
        assert data[key]["projection"]["values"] == pytest.approx([0] * 4)
    err = await mcp.call_tool(tool, request | dict(side_b=a))
    assert err.is_error and "INVALID_PARAMETERS" in str(err.content)
