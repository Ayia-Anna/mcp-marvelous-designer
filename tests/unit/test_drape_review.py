import math

import pytest

from md_mcp_server.tools.vision_tools import fold_readback, seam_readback
from md_mcp_server.vision.silhouette import drape_profile


def test_turned_state_is_independent_of_pairing_and_fold_data():
    assert not seam_readback({})["available"]
    pair = dict(First=dict(ShapeID="p"), Second=dict(ShapeID="line"))
    doc = dict(
        PatternList=[dict(ID="p", Name="panel", InternalLineList=[dict(ID="line")])],
        SeamLinePairGroupList=[
            dict(PairList=[pair], bIsTurned=True, FoldData=dict(iAngle=180)),
            dict(PairList=[pair, pair], bIsTurned=False),
            dict(PairList=[pair], bIsTurned=1),
        ],
    )
    report = seam_readback(dict(export_pattern_json=doc))
    assert report["total"] == 3 and report["missing"] == 1 and report["turned"] == 1
    a, b, c = report["groups"]
    assert a["first"] == dict(pattern="panel")
    assert a["second"] == dict(pattern="panel", internal_index=0)
    assert b["turned"] is False and b["pair_count"] == 2 and "first" not in b
    assert c["turned"] is None
    doc["PatternList"].append(dict(ID="line", Name="duplicate"))
    doc["SeamLinePairGroupList"] *= 100
    report = seam_readback(dict(export_pattern_json=doc))
    assert report["truncated"] and len(report["groups"]) == 256 and report["turned"] == 100
    assert report["groups"][0]["second"] is None


def test_envelope_with_uneven_hem_and_sparse_bands():
    ring = [
        (23 + 50 * math.sin(i * math.pi / 36), h, -15 + 40 * math.cos(i * math.pi / 36))
        for i in range(72)
        for h in (700, 300 + 10 * math.cos(i * math.pi / 36))
    ]
    d = drape_profile(ring, (23, -15), [300, 700, 500], 30)
    assert d["upper"]["range_mm"] == 0
    assert d["covered_sectors"] == 36
    assert d["lower"]["range_mm"] == 20
    assert d["lower"]["front_y_mm"] == 310
    assert d["lower"]["back_y_mm"] == 290
    assert d["sections"][0]["width_mm"] == 100
    assert d["sections"][1]["depth_mm"] == 80
    assert d["sections"][2] == {"y_mm": 500, "samples": 0}
    d = drape_profile([(1, 2, 3)], (1, 1), [2], 10)
    assert d["covered_sectors"] == 1
    assert d["lower"]["back_y_mm"] is None
    with pytest.raises(ValueError):
        drape_profile(ring, (1, 1), [math.inf], 10)


def test_native_values_are_optional_and_independent_of_guides():
    assert not fold_readback({})["available"]
    export = dict(
        PatternList=[
            dict(
                Name="A",
                InternalLineList=[
                    {},
                    dict(FoldData=dict(iAngle=0, iStrength=5, bRenderFolded=False)),
                ],
            )
        ]
    )
    d = fold_readback(dict(export_pattern_json=export))
    assert d["missing"] == 1
    assert d["lines"] == [
        dict(pattern="A", internal_index=1, angle_deg=0, strength=5, render_folded=False)
    ]


def test_native_fold_readback_uses_boundary_segments_not_spline_control_points():
    def line(*points):
        return dict(PointList=[dict(Position=dict(x=x, y=y)) for x, y in points])

    contour = [
        line((0, 0), (3, 0), (6, 0)),
        line((6, 0), (6, 10)),
        line((6, 10), (0, 10)),
        line((0, 10), (0, 0)),
    ]

    def guide(start, end, angle, strength=20):
        return dict(
            IsClosed=False,
            LineList=[line(start, end)],
            FoldData=dict(iAngle=angle, iStrength=strength),
        )

    guides = [
        guide((0, 0.02), (6, 10), 360),
        guide((3, 0), (3, 10), 180),
        guide((0, 0), (0, 10), 0, 21),
    ]
    pattern = dict(Name="Sample", ShapeInfo=dict(LineList=contour), InternalLineList=guides)
    report = fold_readback(dict(export_pattern_json=dict(PatternList=[pattern])))
    assert report["missing"] == 1 and report["total"] == 2
    first, second = report["lines"]
    assert first["at_boundary_splits"] == [True, True]
    assert second["at_boundary_splits"] == [False, False]
    assert second["endpoints_mm"] == [(3, 0), (3, 10)]
    pattern["ShapeInfo"] = {}
    assert (
        "at_boundary_splits"
        not in fold_readback(dict(export_pattern_json=dict(PatternList=[pattern])))["lines"][0]
    )


def test_blueprint_native_folds_require_matching_host_contour():
    from md_mcp_server.vision.blueprint_renderer import build_patterns_from_host_2d

    def line(*pts):
        return dict(PointList=[dict(PointType="Straight", Position=dict(x=x, y=y)) for x, y in pts])

    contour = [line((0, 0), (6, 0)), line((6, 0), (6, 8)), line((6, 8), (0, 0))]
    guide = dict(IsClosed=False, LineList=[line((3, 0), (3, 4))], FoldData=dict(iAngle=360))
    pat = dict(Name="Example", ShapeInfo=dict(LineList=contour), InternalLineList=[guide])
    raw = dict(
        patterns_readback=[dict(summary=dict(name="Example", line_lengths_mm=[6, 8, 10]))],
        export_pattern_json=dict(PatternList=[pat]),
    )
    assert build_patterns_from_host_2d(raw)[0][0].fold_segments == [((3, 0), (3, 4), 360)]
    guide["LineList"] = [line((3, 0), (2, 1), (3, 4))]
    assert not build_patterns_from_host_2d(raw)[0][0].fold_segments
    guide["LineList"] = [line((3, 0), (3, 4))]
    pat["Name"] = "Other"
    assert not build_patterns_from_host_2d(raw)[0][0].fold_segments
