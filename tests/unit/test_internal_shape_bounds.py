"""Batch contours use offsets while the bridge consumes absolute internal lines."""

import pytest

from md_mcp_server.cad.blocks import generate
from md_mcp_server.cad.garment_dsl import (
    GarmentDSLCompileError,
    compile_garment_batch,
    validate_internal_shapes,
)
from md_mcp_server.config import ServerConfig
from md_mcp_server.server import create_server


def _pattern(*shapes):
    return dict(
        name="OffsetPanel",
        points=[[0, 0], [0, 80], [120, 80], [120, 0]],
        offset_2d_mm=[300, -200],
        internal_shapes=list(shapes),
    )


@pytest.mark.parametrize(
    "bad",
    [
        dict(closed=False, points=[[10, 15], [80, 15]]),
        dict(closed=False, points=[[298, -155], [200, -188]]),
        dict(closed=False, points=[[450, -160], [475, -140]]),
        dict(closed=False, points=[[350, -205], [380, -210]]),
        dict(points=[[310, -105], [370, -110], [410, -100]]),
    ],
)
def test_disjoint_line_or_cutout_identifies_its_own_host_and_index(bad):
    good = dict(closed=False, points=[[310, -155], [365, -155]])
    with pytest.raises(
        GarmentDSLCompileError, match=r"OffsetPanel.*internal_shapes\[1\].*absolute.*offset_2d_mm"
    ):
        compile_garment_batch({"patterns": [_pattern(good, bad)]})


@pytest.mark.parametrize(
    "points",
    [
        [[300, -200], [300, -120]],
        [[299.9, -190], [299.9, -141]],
        [[270, -150], [460, -150]],
        [[337, -240], [337, -90]],
        [[280, -165], [330, -156, 2], [281, -150]],
        [[280, -150], [310, -100]],
    ],
)
def test_offsets_are_not_applied_twice_and_overlapping_boxes_stay_valid(points):
    shape = dict(points=points, closed=False)
    result = compile_garment_batch({"patterns": [_pattern(shape)]})
    assert result.bridge_payload["patterns"][0]["internal_shapes"] == [shape]
    assert result.preflight_report["winding_remaps"]
    assert result.blueprint_patterns[0].guides == [[tuple(p[:2]) for p in points]]


def test_relayout_of_generated_template_requires_matching_guide_delta():
    draft = generate("fullness_panel", parameters=dict(guide_count=2))
    compile_garment_batch(draft)
    (panel,) = draft["patterns"]
    panel["offset_2d_mm"][0] += 1000
    with pytest.raises(GarmentDSLCompileError, match="offset_2d_mm"):
        compile_garment_batch(draft)
    for shape in panel["internal_shapes"]:
        shape["points"] = [(x + 1000, y, t) for x, y, t in shape["points"]]
    compile_garment_batch(draft)


def test_shape_only_validation_still_works_without_a_host():
    validate_internal_shapes([dict(closed=False, points=[[12, 10], [95, 10]])])


async def test_single_pattern_rejects_misplaced_guide_before_writing(tmp_path):
    mcp, client = create_server(ServerConfig(state_dir=tmp_path))
    try:
        params = _pattern(dict(closed=False, points=[[15, 5], [105, 5]]))
        params["points"] = [dict(x=x, y=y, type=0) for x, y in params["points"]]
        result = await mcp.call_tool(
            "md_create_pattern", dict(**params, expected_revision="not-live")
        )
        assert result.is_error and "offset_2d_mm" in result.content[0].text
    finally:
        client.close_all()
