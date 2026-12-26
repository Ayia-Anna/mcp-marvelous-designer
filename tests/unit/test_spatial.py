import math

import pytest
from md_bridge.spatial import sheet_obj

from md_mcp_server.cad import compile_garment_batch
from md_mcp_server.cad.assembly import assembly_steps
from md_mcp_server.cad.blocks import generate
from md_mcp_server.cad.spatial import Wrap, draft_sheet, neck, vertices


def section(x, y, z, r):
    return [
        (x + r * math.sin(i * math.pi / 8), y, z + r * math.cos(i * math.pi / 8)) for i in range(16)
    ]


@pytest.mark.parametrize("form", ["arc", "open_loop", "threaded_loop", "shoulder_wrap"])
def test_sheet_topology_and_profiles(form):
    spec = Wrap(form=form, section_y_mm=880)
    rows, data = draft_sheet(spec, section(-120, 880, 116, 48))
    assert data["center_mm"] == pytest.approx((-120, 880, 116))
    assert data["radius_mm"] == pytest.approx(48)
    assert data["profile_source"] == "sampled_section"
    obj = sheet_obj(dict(rows=rows))
    assert obj.count("\nv ") == obj.count("\nvt ") == data["vertices"]
    assert obj.count("\nf ") == 2 * (len(rows) - 1) * (len(rows[0]) - 1)
    assert all(a[0] < a[1] for a in data["bounds_mm"])


def test_surface_heuristic_offset_and_scale():
    for scale in (0.4, 1.85):
        v = [
            (0, 0, 0),
            (0, scale * 1760, 0),
            *section(300, scale * 1520, 220, scale * 52),
            *section(300, scale * 1480, 220, scale * 90),
        ]
        center, r = neck(v)
        assert r == pytest.approx(scale * 52)
        assert center[0] == pytest.approx(300)
        assert abs(center[1] - scale * 1520) < scale * 5


def test_custom_axis():
    a = dict(center=[-100, 80, 70], across=[0, 0, 1], width_mm=20)
    b = dict(a, center=[140, 80, 70])
    rows, report = draft_sheet(Wrap(form="custom", stations=[a, b]))
    assert report["length_mm"] == 240
    assert rows[0][0] == [-100, 80, 60, -10, 0]
    assert rows[-1][-1] == [140, 80, 80, 10, 240]
    with pytest.raises(ValueError):
        draft_sheet(Wrap(form="custom", stations=[a, a]))
    with pytest.raises(ValueError):
        draft_sheet(Wrap(form="custom", stations=[a, dict(b, across=[0, 0, 0])]))


def test_invalid_surfaces(tmp_path):
    p = tmp_path / "sample.obj"
    p.write_text("v 0 nan 5")
    with pytest.raises(ValueError):
        vertices(p)
    with pytest.raises(ValueError):
        draft_sheet(Wrap(form="arc", section_y_mm=45), section(0, 0, 0, 60))
    with pytest.raises(ValueError):
        draft_sheet(
            Wrap(form="arc", center_mm=(0, 0, 0), radius_mm=2500, width_mm=2500, spacing_mm=2)
        )
    with pytest.raises(ValueError):
        draft_sheet(Wrap(form="open_loop", radius_mm=35))
    with pytest.raises(ValueError):
        sheet_obj(dict(rows=[[[0] * 5] * 2] * 2))
    with pytest.raises(ValueError):
        sheet_obj(dict(rows=[[[0] * 5] * 2, []]))


@pytest.mark.parametrize("tab", [0, 22])
def test_mount_and_cover_are_separate(tab):
    top = generate("top", parameters=dict(mount_width=40, fall_depth=54))
    drop = generate("mounted_drop", parameters=dict(tab_length=tab, end_width=40, cover_ease=11))
    for draft, role, edge in [(top, "CollarFront", "mount"), (drop, "Drop", "attachment")]:
        compile_garment_batch(draft)
        idx = draft["edge_ids"][role][edge]
        assert all(
            (s["pattern_" + side], s["edge_" + side]) != (role, idx)
            for s in draft["seams"]
            for side in "ab"
        )
    steps = assembly_steps(drop)
    assert [s["roles"] for s in steps] == [["Drop"], ["Cover"]]
    assert len(steps[1]["connections"]) == 2
    assert ("tab_l" in drop["edge_ids"]["Drop"]) == bool(tab)
    with pytest.raises(ValueError):
        generate("top", parameters=dict(mount_width=40, collar_flare=30))


def test_cross_component_plan_uses_free_edges_once():
    from md_mcp_server.cad.wardrobe import Layer, plan

    link = dict(
        support_index=1,
        support_role="CollarFront",
        support_edge="mount",
        role="Drop",
        edge="attachment",
        pairing="start_to_start",
    )

    def run(layers):
        return plan(layers, {}, "mm", "Test", False)

    top = Layer(component="top", parameters=dict(fall_depth=54, mount_width=40))
    drop = Layer(
        component="mounted_drop", parameters=dict(cover_ease=11, tab_length=22), attachments=[link]
    )
    groups = run([top, drop])["steps"][1]["assembly"]
    assert groups[0]["external_seams"] == [
        dict(
            pattern_a="Test_1_CollarFront",
            edge_a=3,
            pattern_b="Test_2_Drop",
            edge_b=8,
            pairing="start_to_start",
        )
    ]
    assert "external_seams" not in groups[1]
    with pytest.raises(ValueError, match="already sewn"):
        run([top, drop, drop])
    with pytest.raises(ValueError, match="earlier"):
        run([drop])
    with pytest.raises(ValueError, match="differ"):
        run([top, drop.model_copy(update=dict(parameters=dict(end_width=20)))])
    with pytest.raises(ValueError, match="already sewn"):
        run([top, Layer(component="mounted_drop", attachments=[link | dict(support_edge="neck")])])


def test_transverse_pairs(tmp_path):
    from md_mcp_server.vision.crossings import crossings, thin_mesh

    p = tmp_path / "thin.obj"
    p.write_text("v 0 0 0\nv 10 0 0\nv 0 10 0\nv 2 2 -2\nv 2 2 2\nv 4 2 0\nf 1 2 3\nf 4 5 6\n")
    mesh = thin_mesh(p)
    assert crossings(mesh) == {"triangle_pairs": 1, "examples_mm": [[2.0, 2.0, 0.0]]}
    assert crossings(mesh[:1], mesh[1:])["triangle_pairs"] == 1
    assert crossings(mesh[:1] * 2)["triangle_pairs"] == 0
    assert crossings(mesh[:1], mesh[:1])["triangle_pairs"] == 0
    p.write_text("v 0 0 0\nf 1 2 3")
    with pytest.raises(ValueError):
        thin_mesh(p)


def test_lower_flank_clearance_only_expands_lower_region():
    support = section(0, 1000, 0, 50)
    spec = Wrap(form="shoulder_wrap", section_y_mm=1000, fall_mm=750, width_mm=94, clearance_mm=9)
    rows, first = draft_sheet(spec, support)
    bigger, second = draft_sheet(spec, support + section(0, 350, 0, 160))
    assert first["lower_clearance_added_mm"] == 0 and second["lower_clearance_added_mm"] > 0
    assert second["bounds_mm"][0][0] < first["bounds_mm"][0][0]
    assert [row[-1] for row in rows] == [row[-1] for row in bigger]


def test_bad_rail_directions():
    a = dict(center=[0, 0, 0], across=[1, 0, 0], width_mm=20)
    for b in (dict(a, center=[100, 0, 0]), dict(a, center=[0, 40, 0], across=[-1, 0, 0])):
        with pytest.raises(ValueError):
            draft_sheet(Wrap(form="custom", stations=[a, b]))


def shaped(**overrides):
    profile = dict(kind="knife", count=12, relief_mm=21, flare_mm=50, top_scale=0.2)
    profile.update(overrides)
    return Wrap(
        form="pleated_arc",
        center_mm=(15, 880, -33),
        radius_mm=130,
        azimuth_deg=0,
        sweep_deg=344,
        clearance_mm=14,
        fall_mm=330,
        pleats=profile,
    )


@pytest.mark.parametrize("kind", ["knife", "knife_reverse", "accordion"])
def test_preformed_material_order(kind):
    spec = shaped(kind=kind, top_cut_mm=900, bottom_cut_mm=1520)
    rows, report = draft_sheet(spec)
    assert not report["native_fold_angles_applied"]
    assert rows[0][0][4] == -450 and rows[-1][-1][4] == 760
    assert rows[-1][-1][1] == 550
    assert sheet_obj({"rows": rows}).count("\nvt ") == report["vertices"]
    assert all(
        b[j][4] > a[j][4] for a, b in zip(rows, rows[1:], strict=False) for j in range(len(a))
    )
    r = [math.hypot(row[-1][0] - 15, row[-1][2] + 33) for row in rows]
    assert max(r) == pytest.approx(215)
    assert min(r) == pytest.approx(194)
    if kind != "accordion":
        assert (r[1] > r[0]) == (kind == "knife")


def test_preform_must_fit_rpc_and_explicit_section():
    spec = shaped()
    args = spec.model_dump(exclude_unset=True)
    args.pop("center_mm")
    args.pop("radius_mm")
    rows, data = draft_sheet(Wrap(**args, section_y_mm=880), section(12, 880, 7, 130))
    assert data["profile_source"] == "sampled_section"
    assert data["placed_top_mm"] == pytest.approx(data["top_cut_mm"])
    assert rows and data["center_mm"] == pytest.approx([12, 880, 7])
    for change in [
        dict(form="arc"),
        dict(pleats=None),
        dict(width_mm=1e2),
        dict(spacing_mm=2, fall_mm=8000),
        dict(sweep_deg=10),
        dict(pleats=dict(kind="accordion", count=10, relief_mm=15, return_fraction=0.2)),
    ]:
        with pytest.raises(ValueError):
            draft_sheet(Wrap(**(spec.model_dump(exclude_unset=True) | change)))


@pytest.mark.parametrize("top,bottom", [(820, 1210), (1210, 820), (820, 820)])
@pytest.mark.parametrize("kind", ["knife", "knife_reverse", "accordion"])
def test_sector_profiles_and_ridge_joins(top, bottom, kind):
    spec = shaped(kind=kind, top_cut_mm=top, bottom_cut_mm=bottom, seam_at_ridge=True, cut="sector")
    rows, report = draft_sheet(spec)
    assert sheet_obj(dict(rows=rows))
    assert report["side_length_mm"] == 330
    for row in (rows[0], rows[-1]):
        assert math.dist(row[0][3:], row[-1][3:]) == pytest.approx(330)
        assert math.hypot(row[-1][0] - 15, row[-1][2] + 33) == pytest.approx(215)
    for end, target in [(0, top), (-1, bottom)]:
        assert sum(
            math.dist(a[end][3:], b[end][3:]) for a, b in zip(rows, rows[1:], strict=False)
        ) == pytest.approx(target, rel=0.001)
    with pytest.raises(ValueError, match="sector"):
        draft_sheet(shaped(cut="sector", bottom_cut_mm=5000))


def _ring_segments():
    def segment(y, **kw):
        return Wrap(
            form="pleated_arc",
            center_mm=(20, y, 15),
            radius_mm=160,
            azimuth_deg=15,
            sweep_deg=29,
            fall_mm=100,
            pleats=dict(count=1, **kw),
        )

    panel = segment(830, kind="knife", relief_mm=20, seam_at_ridge=True)
    band = segment(930, kind="plain", relief_mm=0)
    return panel, band


def test_arc_trace_preserves_development_and_maps_mixed_joins():
    from md_mcp_server.cad.spatial import segmented_arc, trace_grid
    from md_mcp_server.tools.spatial_tools import arc_edge_review

    _, band = _ring_segments()
    sector = band.model_copy(
        update={
            "pleats": band.pleats.model_copy(
                update={"cut": "sector", "top_cut_mm": 92.0, "bottom_cut_mm": 140.0}
            )
        }
    )
    rows, report = draft_sheet(sector)
    trace = trace_grid(sector, rows, report)
    assert trace[0][0] == rows[-1][0] and trace[0][-1] == rows[0][0]
    assert sorted(p for row in trace for p in row) == sorted(p for row in rows for p in row)
    assert sheet_obj(dict(rows=trace))
    assert arc_edge_review(report, [92, 100, 140, 100])["matches_lengths"]
    assert not arc_edge_review(report, [89, 100, 140, 100, 3])["matches_lengths"]
    support, face = segmented_arc(sector, 12, band)["stages"]
    assert support["trace_edges"]["bottom"] == 1
    assert face["trace_edges"] == dict(top=0, start=1, bottom=2, end=3)
    side, join = face["seam_candidates"][::12]
    assert (side["edge_a"], side["edge_b"]) == (3, 1)
    assert (join["edge_a"], join["edge_b"]) == (1, 0)


def test_smooth_front_and_back_retain_uv_lengths_and_fold_limit():
    from md_mcp_server.cad.spatial import segmented_arc
    from md_mcp_server.tools.spatial_tools import arc_edge_review

    folded, plain = _ring_segments()
    panel = plain.model_copy(update=dict(azimuth_deg=0, sweep_deg=170))
    data = segmented_arc(panel, 2)
    assert [p["spec"]["azimuth_deg"] for p in data["placements"]] == [0, -180]
    assert len(data["stages"][0]["seam_candidates"]) == 2
    for placement in data["placements"]:
        rows, report = draft_sheet(Wrap(**placement["spec"]))
        assert sheet_obj(dict(rows=rows))
        assert report["placed_top_mm"] > 500
        lengths = [100, report["bottom_cut_mm"], 100, report["top_cut_mm"]]
        assert arc_edge_review(report, lengths)["matches_lengths"]
        assert not arc_edge_review(report, lengths[:-1])["matches_lengths"]
        check = arc_edge_review(report, [x * 0.93 for x in lengths])
        assert not check["matches_lengths"]
        assert check["actual_over_planned"] == pytest.approx([0.93] * 4)
    with pytest.raises(ValueError, match="90 degrees"):
        draft_sheet(folded.model_copy(update=dict(sweep_deg=170)))
    with pytest.raises(ValueError):
        segmented_arc(panel, 1)


def test_ring_plan_closes_each_stage_in_material_order():
    from md_mcp_server.cad.spatial import segmented_arc

    panel, band = _ring_segments()
    data = segmented_arc(panel, 12, band)
    assert len(data["placements"]) == 24
    for placement in data["placements"]:
        rows, _ = draft_sheet(Wrap(**placement["spec"]))
        assert sheet_obj(dict(rows=rows))
    a, b = data["stages"]
    assert a["seam_candidates"][-1]["pattern_b"] == a["names"][0]
    assert b["seam_candidates"][11]["pattern_b"] == b["names"][0]
    assert b["seam_candidates"][12]["pattern_a"] == a["names"][0]
    assert b["seam_candidates"][12]["pattern_b"] == b["names"][0]
    assert len(b["seam_candidates"]) == 24
    with pytest.raises(ValueError):
        segmented_arc(panel, 13)
    with pytest.raises(ValueError):
        segmented_arc(panel, 12, band.model_copy(update=dict(azimuth_deg=90)))


@pytest.mark.asyncio
async def test_segmented_arc_plan_without_host():
    from md_mcp_server.server import create_server

    server, client = create_server()
    try:
        panel, band = _ring_segments()
        args = dict(
            count=12,
            prefix="Unit",
            panel=panel.model_dump(exclude_unset=True),
            support=band.model_dump(exclude_unset=True),
        )
        out = await server.call_tool("md_plan_segmented_arc", args)
        assert not out.is_error, out.content
        assert len(out.structured_content["placements"]) == 24
        assert len(out.structured_content["stages"][1]["seam_candidates"]) == 24
    finally:
        client.close_all()
