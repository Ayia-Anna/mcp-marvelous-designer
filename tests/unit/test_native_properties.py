"""Synthetic saved material mesh, with a translated contour and child line."""

import json
import struct

import pytest
from pydantic import ValidationError

from md_mcp_server.cad.fold_copy import _Record
from md_mcp_server.cad.native_properties import (
    LineProperty,
    PatternProperties,
    inspect_properties,
    property_changes,
)


def _map(**fields):
    keys = list(fields)
    sizes = b"".join(struct.pack("<I", len(data)) for _, data in fields.values())
    values = b"".join(k.encode() + v for k, (_, v) in fields.items())
    header = bytes([len(keys)]) + bytes(map(len, keys)) + bytes(t for t, _ in fields.values())
    return 22, header + sizes + values


def _items(*rows):
    head = struct.pack("<I", len(rows))
    if not rows:
        return 20, head
    sizes = b"".join(struct.pack("<I", len(d)) for _, d in rows)
    return 20, head + bytes([22]) + sizes + b"".join(d for _, d in rows)


def _u(i):
    return 5, struct.pack("<I", i)


def _float(x):
    return 6, struct.pack("<f", x)


def _matrix(dx, dy):
    return _map(m3Matrix=(13, struct.pack("<9f", 1, 0, 0, 0, 1, 0, dx, dy, 1)))


def _sample(*, ids=(2, 3, 4), fault="", strength=10_000_000, polyline=False):
    off, on = (1, b"\0"), (1, b"\1")
    pts = _items(*(_map(v2Position=(10, struct.pack("<ff", x, 0))) for x in (0, 10)))

    def segment(path, start=0):
        if fault == "missing_flags" and start:
            return _map(uiStartPointIndex=_u(start), uiEndPointIndex=_u(start + 1))
        return _map(
            iLineType=(4, bytes(4)),
            uiStartPointIndex=_u(start),
            uiEndPointIndex=_u(start + 1),
            bEditable=off if fault == "readonly" else on,
            bLockState=on if fault == "locked" or (start and fault == "last_locked") else off,
            bMirroredLine=on if fault == "mirror" else off,
            bRubberBand=(1, b"\2") if fault == "flag" else off,
            fRubberBandRatio=(4, bytes(4)) if fault == "type" else _float(0.7),
            fRubberBandK=_float(strength),
            listMeshPoint=_items(*(_map(uiMeshPointIndex=_u(i), bMeshEdgeList=on) for i in path)),
        )

    contour = _map(
        mapTransformer2D=_matrix(-20, 30),
        bPartialPropertyExist=off,
        bHalfSymmetric=on if fault == "symmetric" else off,
        listPoint=pts,
        listLine=_items(segment([0, 1])),
    )
    if polyline:
        pts = _items(*(_map(v2Position=(10, struct.pack("<ff", x, 0))) for x in (0, 5, 10)))
    inner = _map(
        mapTransformer2D=_matrix(0, 5),
        listPoint=pts,
        listLine=_items(segment(ids[:2]), segment(ids[1:], 1))
        if polyline
        else _items(segment(ids)),
        fInnerRestSineAngle=_float(0),
        bHole=on if fault == "hole" else off,
        bButtonShape=on if fault == "button" else off,
        bClosed=on if fault == "closed" else off,
        bPartialPropertyExist=on if fault == "partial" else off,
    )
    verts = (-20, 30, -10, 30, -20, 35, -15, 36 if fault == "detour" else 35, -10, 35)
    indices = (0, 1, 3, 0, 3, 2, 1, 4, 8 if fault == "triangle" else 3)
    mesh = _map(
        uiVertexCount2D=_u(5),
        uiTriangleCount=_u(3),
        baTri=(15, struct.pack("<9I", *indices)),
        baRest=(15, struct.pack("<10f", *verts)),
    )
    return _map(
        mapShape2D=contour,
        mapFabricShape2D=_map(mapMesh2D=mesh),
        listInnerShape=_items(inner),
        mapPatternDynamics=_map(fAdditionalCollisionThickness=_float(2.5)),
        fAdditionalRenderingThickness=_float(0),
        untouched=(15, b"Keep"),
    )[1]


def _pattern(raw):
    return _Record(raw, 0, len(raw)).mapping()


def test_simultaneous_edits_match_native_readback_and_do_not_touch_other_fields():
    raw = _sample()
    p = _pattern(raw)
    spec = PatternProperties(
        collision_mm=1.1,
        rendering_mm=0.3,
        lines=[
            dict(
                scope="internal",
                index=0,
                angle=45,
                ratio=0.01,
                strength=8_000_000,
                elastic_enabled=True,
            ),
            dict(scope="edge", index=0, elastic_enabled=True, ratio=0.62),
        ],
    )
    patches, preview = property_changes(p, spec)
    assert len(patches) == 8
    assert preview["before"] == inspect_properties(p)
    assert preview["before"]["lines"][0]["endpoints_mm"] == [(-20, 35), (-10, 35)]
    assert preview["before"]["lines"][1]["endpoints_mm"] == [(-20, 30), (-10, 30)]
    json.dumps(preview, allow_nan=False)
    output = bytearray(raw)
    for pos, data in patches:
        output[pos : pos + len(data)] = data
    assert len(output) == len(raw)
    result = _pattern(bytes(output))
    assert result["untouched"].raw(15, 4) == b"Keep"
    after = inspect_properties(result)
    assert after == preview["after"]
    assert (after["collision_mm"], after["rendering_mm"]) == (1.1, 0.3)
    inner, edge = after["lines"]
    assert inner["mesh_mapped"] and inner["mesh_points"] == 3
    assert inner["angle"] == pytest.approx(45, abs=0.001)
    assert inner["elastic_enabled"] and inner["ratio"] == 0.01 and inner["strength"] == 8_000_000
    assert edge["elastic_enabled"] and edge["ratio"] == 0.62 and edge["strength"] == 10_000_000
    assert "angle" not in edge
    assert property_changes(result, spec)[0] == []


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(ids=[]),
        dict(ids=[2]),
        dict(ids=[2, 3, 6]),
        dict(ids=[2, 3, 3, 4]),
        dict(ids=[2, 4]),  # endpoints match but there is no direct edge
        dict(ids=[4, 3, 2]),
        dict(fault="detour"),
        dict(fault="flag"),
        dict(fault="readonly"),
        dict(fault="type"),
        dict(fault="locked"),
        dict(fault="hole"),
        dict(strength=0),
        dict(strength=float("nan")),
    ],
)
def test_unverifiable_lines_reported_and_block_writes(kwargs):
    pattern = _pattern(_sample(**kwargs))
    first = inspect_properties(pattern)["lines"][0]
    assert not first["editable"] and first["reason"]
    with pytest.raises(ValueError, match="internal 0"):
        property_changes(
            pattern, PatternProperties(lines=[dict(scope="internal", index=0, angle=90)])
        )


def test_unrelated_unmapped_line_does_not_block_valid_edge():
    p = _pattern(_sample(ids=[]))
    changes, preview = property_changes(
        p, PatternProperties(lines=[dict(scope="edge", index=0, ratio=0.5)])
    )
    assert len(changes) == 1
    assert preview["after"]["lines"][0]["scope"] == "edge"
    assert not preview["after"]["lines"][0]["elastic_enabled"]
    assert len(preview["after"]["lines"]) == 1


@pytest.mark.parametrize("change", [dict(angle=81), dict(ratio=0.8), dict(angle=81, ratio=0.8)])
def test_polyline_points_to_shape_wide_angles_only(change):
    pattern = _pattern(_sample(polyline=True))
    inner, edge = inspect_properties(pattern)["lines"]
    assert not inner["editable"] and edge["editable"]
    assert "md_prepare_fold_copy" in inner["reason"]
    assert "entire polyline" in inner["reason"] and "expected_angle" in inner["reason"]
    assert "Polyline elastic edits are unsupported" in inner["reason"]
    edits = PatternProperties(lines=[dict(scope="internal", index=0, **change)])
    with pytest.raises(ValueError) as exc:
        property_changes(pattern, edits)
    assert str(exc.value) == "internal 0: " + inner["reason"]


@pytest.mark.parametrize(
    "fault",
    [
        "hole",
        "button",
        "closed",
        "partial",
        "symmetric",
        "mirror",
        "readonly",
        "last_locked",
        "missing_flags",
    ],
)
def test_protected_polyline_does_not_recommend_another_writer(fault):
    pattern = _pattern(_sample(polyline=True, fault=fault))
    inner = inspect_properties(pattern)["lines"][0]
    assert not inner["editable"] and "md_prepare_fold_copy" not in inner["reason"]
    with pytest.raises(ValueError, match="internal 0"):
        property_changes(
            pattern, PatternProperties(lines=[dict(scope="internal", index=0, angle=90)])
        )


def test_invalid_triangle_and_line_indices_fail():
    with pytest.raises(ValueError, match="triangle"):
        inspect_properties(_pattern(_sample(fault="triangle")))
    for scope in ("internal", "edge"):
        with pytest.raises(ValueError, match="Unknown"):
            property_changes(
                _pattern(_sample()),
                PatternProperties(lines=[dict(scope=scope, index=1, ratio=0.75)]),
            )


@pytest.mark.parametrize(
    "overrides",
    [
        {"scope": "edge", "angle": 30},
        {"scope": "pair"},
        {"index": True},
        {"index": -1},
        {"index": "0"},
        {"angle": -1},
        {"angle": 361},
        {"angle": 1.5},
        {"ratio": 0},
        {"ratio": 1.1},
        {"ratio": float("nan")},
        {"ratio": "0.5"},
        {"elastic_enabled": 1},
        {"strength": 0},
        {"strength": 1e9},
        {"strength": float("inf")},
        {"raw_offset": 0},
    ],
)
def test_rejects_unsafe_line_edit(overrides):
    with pytest.raises(ValidationError):
        LineProperty(**(dict(scope="internal", index=0, ratio=0.7) | overrides))


def test_rejects_duplicates_empty_edits_and_invalid_thickness():
    line = dict(scope="edge", index=0)
    with pytest.raises(ValidationError):
        PatternProperties(lines=[line])
    with pytest.raises(ValidationError):
        PatternProperties(lines=[dict(line, ratio=0.4)] * 2)
    for args in [
        dict(collision_mm=True),
        dict(collision_mm=21),
        dict(rendering_mm=-1),
        dict(rendering_mm="2"),
    ]:
        with pytest.raises(ValidationError):
            PatternProperties(**args)
