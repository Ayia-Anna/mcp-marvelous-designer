"""Body-independent geometry and readback checks for the offline planner."""

from math import cos, hypot, pi, sin
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import TypeAdapter, ValidationError

from md_mcp_server.cad.spatial import Wrap, draft_sheet, neck, vertices
from md_mcp_server.cad.tension import Grip, GripInput, Pull, PullInput, grip_edge_review
from md_mcp_server.config import ServerConfig
from md_mcp_server.server import create_server
from md_mcp_server.tools import spatial_tools
from md_mcp_server.vision.crossings import avatar_reader, crossings, thin_mesh


def test_avatar_crop_and_dense_grid_keep_real_crossing(tmp_path):
    path = tmp_path / "triangles.obj"
    path.write_text("v 0 800 0\nv 12 800 0\nv 0 812 0\nf 1 2 3\n")
    cloth = thin_mesh(path)
    read_avatar = avatar_reader(cloth)
    far = "v 0 1650 0\nv 3 1650 0\nv 0 1652 0\n" + "f 1 2 3\n" * 4001
    path.write_text(far)
    assert read_avatar(path) == []
    assert crossings(cloth, thin_mesh(path))["triangle_pairs"] == 0
    path.write_text(far + "v 2 802 8\nv 2 802 -8\nv 4 802 0\nf -3 -2 -1\n")
    cropped = read_avatar(path)
    assert len(cropped) == 1
    assert crossings(cloth, cropped) == crossings(cloth, thin_mesh(path))
    assert crossings(cloth, cropped * 4001)["triangle_pairs"] == 4001
    assert crossings([], cropped)["triangle_pairs"] == 0
    with pytest.raises(ValueError, match="budget"):
        crossings(cloth * 4001, cropped)


def test_obj_mixed_relative_indices_and_concavity(tmp_path):
    p = tmp_path / "contour.obj"
    contour = "\ufeffv 0 0 0\nv 4 0 0\nv 4 4 0\n\tv 3 1 0\nv 0 4 0\n"
    p.write_text(
        contour + " f\t1/3/1 2//2 -3/3 -2 -1 # before next object\nv 0 0 9\n", encoding="utf8"
    )
    faces = thin_mesh(p)
    assert len(faces) == 3
    assert len(vertices(p)) == 6
    assert {i for ids, _, _ in faces for i in ids} == set(range(5))
    area = 0
    for _, (a, b, c), _ in faces:
        signed = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        assert signed > 0
        area += signed / 2
    assert area == 10
    p.write_text(contour.replace("v 3 1 0", "v 3 5 0") + "f -1 -2 -3 -4 -5\n", encoding="utf8")
    assert len(thin_mesh(p)) == 3
    for index in (0, -6, 6):
        p.write_text(contour + f"f 1 2 {index}", encoding="utf8")
        with pytest.raises(ValueError, match="out of range"):
            thin_mesh(p)


def ring(y, r, x=0):
    return [(x + r * cos(i * pi / 12), y, 13 + r * sin(i * pi / 12)) for i in range(24)]


@pytest.mark.parametrize("sides", [(-320,), (320,), (-320, 320)])
def test_section_separates_arms_and_preserves_opt_out(sides):
    spec = Wrap(form="arc", section_y_mm=930)
    samples = ring(930, 137, 81)
    for x in sides:
        samples.extend(ring(930, 42, 81 + x) * 4)
    _, report = draft_sheet(spec, samples)
    assert report["radius_mm"] == pytest.approx(137)
    assert report["center_mm"] == pytest.approx([81, 930, 13])
    assert report["section_excluded_vertices"] == len(samples) - 24
    _, all_report = draft_sheet(spec.model_copy(update={"section_mode": "all"}), samples)
    assert all_report["radius_mm"] > 200 and not all_report["section_excluded_vertices"]
    _, legs = draft_sheet(spec, ring(930, 82, 100) + ring(930, 82, -100))
    assert legs["radius_mm"] == pytest.approx(182)


def test_low_wide_support_keeps_detached_side_supports():
    seat = ring(400, 245) + ring(400, 60, -430) + ring(400, 60, 430)
    samples = [(0, 0, 0), (0, 650, 0), *seat]
    _, report = draft_sheet(Wrap(form="arc", section_y_mm=400, width_mm=60), samples)
    assert report["radius_mm"] == pytest.approx(490)
    assert report["section_excluded_vertices"] == 0
    with pytest.raises(ValueError, match="section_y_mm"):
        draft_sheet(Wrap(form="arc", section_mode="all", center_mm=[0, 0, 0], radius_mm=490))


def test_local_neck_shape_resists_height_outliers():
    body = ring(1450, 190) + ring(1520, 49) + ring(1600, 90) + ring(1680, 82)
    for lo, hi in [(0, 2300), (-2300, 1760), (-800, 2210)]:
        center, r = neck([(0, lo, 0), (0, hi, 0)] + body)
        assert center == pytest.approx((0, 1520, 13))
        assert r == pytest.approx(49)
    with pytest.raises(ValueError, match="Ambiguous"):
        neck([(0, 0, 0), (0, 1800, 0)] + body + [(x, y - 490, z) for x, y, z in body])
    with pytest.raises(ValueError, match="credible"):
        neck(ring(0, 110) + ring(400, 110) + ring(600, 110))


def grip_spec():
    return dict(
        pattern_name="Free",
        edge=1,
        helper_name="Grip_Test",
        cut_mm=60,
        start_mm=[-30, 0, 0],
        end_mm=[30, 0, 0],
        tail_offset_mm=[0, 24, 0],
    )


def test_grip_is_resolved_only_after_unambiguous_readback():
    data = Grip(**grip_spec()).instructions()
    _, report = draft_sheet(Wrap(**data["placement"]["spec"]))
    lengths = data["expected_helper_lengths_mm"]
    assert lengths == pytest.approx([51, hypot(24, 4.5), 60, hypot(24, 4.5)])
    assert data["seam_candidate"]["edge_b"] is None
    for i in range(4):
        rotated = lengths[i:] + lengths[:i]
        for order in (rotated, rotated[::-1]):
            matched = grip_edge_review(report, order)
            assert matched["contact_edge"] == order.index(60)
            assert matched["matches_lengths"] and matched["verify_endpoints"]
    for bad in ([], lengths + [1], [60, 24, 60, 24], [51, 60, 24, 24], [51, float("nan"), 60, 24]):
        failed = grip_edge_review(report, bad)
        assert not failed["matches_lengths"] and failed["contact_edge"] is None


async def test_loose_numeric_strings_only_at_mcp_boundary(tmp_path):
    pull = dict(pattern_name="Fabric", edge="2", cut_mm="32.0", target_mm="20", strength="10")
    grip = grip_spec() | dict(edge="1.0", start_mm=["-30", 0, "0"])
    with pytest.raises(ValidationError):
        Pull(**pull)
    with pytest.raises(ValidationError):
        Grip(**grip)
    for change in [dict(edge=True), dict(edge="1.1"), dict(cut_mm="nan"), dict(strength=False)]:
        with pytest.raises(ValidationError):
            TypeAdapter(PullInput).validate_python(pull | change)
    with pytest.raises(ValidationError):
        TypeAdapter(GripInput).validate_python(grip | dict(tail_offset_mm=[True, 24, 0]))
    server, client = create_server(ServerConfig(state_dir=tmp_path))
    try:
        result = await server.call_tool(
            "md_plan_tension",
            dict(
                pulls=[pull],
                grips=[grip],
                scales=[
                    dict(
                        pattern_name="Scale",
                        axis="height",
                        original_pct="100",
                        temporary_pct="90.5",
                    )
                ],
                max_delta_pct="8",
            ),
        )
        assert not result.is_error
        assert result.structured_content["edge_targets"][0]["edge"] == 2
        assert result.structured_content["grips"][0]["contact_edge_mm"] == 60
    finally:
        client.close_all()


async def test_grip_guide_to_placement_and_rotated_host_readback(tmp_path, monkeypatch):
    monkeypatch.delenv("MD_MCP_KNOWLEDGE_DIR", raising=False)
    server, client = create_server(ServerConfig(state_dir=tmp_path))
    scene = {"revision": "r1", "patterns": [{"name": "Panel"}]}
    client.resolve_instance = Mock(return_value=SimpleNamespace(instance_id="mock"))
    client.call = Mock(side_effect=[scene, scene, {"edge_lengths_mm": [60, 24.42, 51, 24.42]}])
    try:
        guide = await server.call_tool("md_get_construction_guide", {"ids": ["support.grip"]})
        entry = guide.structured_content["guides"][0]
        assert "edge_review.contact_edge" in " ".join(entry["steps"])
        example = entry["example_call"]
        plan = await server.call_tool(example["tool"], example["arguments"])
        grip = plan.structured_content["grips"][0]
        assert grip["seam_candidate"]["edge_b"] is None
        assert grip["placement"]["spec"]["grip"]
        preview = await server.call_tool("md_place_surface_sheet", grip["placement"])
        assert not preview.is_error
        assert "support.grip" in preview.structured_content["knowledge"]["ids"]
        result = await server.call_tool(
            "md_place_surface_sheet",
            dict(
                grip["placement"],
                dry_run=False,
                preview_id=preview.structured_content["preview_id"],
                expected_revision="r1",
            ),
        )
        assert not result.is_error
        assert "support.grip" in result.structured_content["knowledge"]["ids"]
        review = result.structured_content["edge_review"]
        assert review == dict(contact_edge=0, matches_lengths=True, verify_endpoints=True)
        assert [call.args[0] for call in client.call.call_args_list] == [
            "scene.get_summary",
            "scene.get_summary",
            "garment.sheet",
        ]
    finally:
        client.close_all()


async def test_garment_preserves_full_envelope_unless_requested(tmp_path, monkeypatch):
    server, client = create_server(ServerConfig(state_dir=tmp_path))
    client.resolve_instance = Mock(return_value=SimpleNamespace(instance_id="mock"))
    client.call = Mock(return_value={"revision": "r1", "patterns": [], "pattern_count": 2})
    samples = ring(900, 130) + ring(900, 40, -310) + [(0, 100, 0), (0, 1260, 0)]
    monkeypatch.setattr(spatial_tools, "sample", Mock(return_value=samples))
    try:
        spec = dict(form="arc", section_y_mm=900, width_mm=50)
        for fields, mode, excluded in [({}, "all", 0), ({"section_mode": "auto"}, "auto", 24)]:
            response = await server.call_tool(
                "md_place_surface_sheet", dict(source="garment", spec=spec | fields)
            )
            assert not response.is_error
            report = response.structured_content["geometry"]
            assert report["section_mode"] == mode
            assert report["section_excluded_vertices"] == excluded
    finally:
        client.close_all()
