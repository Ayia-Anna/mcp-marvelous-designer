"""Synthetic records for combined seam property edits, including self and interior joins."""

import math
import struct

import pytest
from test_fold_copy import mapping, records

from md_mcp_server.cad.native_seams import SeamProperties, inspect_seams, seam_changes


def _u32(value):
    return 5, struct.pack("<I", value)


def _float(value):
    return 6, struct.pack("<f", value)


def _fixture(*, angle=180, scale=1, flag=False, issue=None):
    def line(owner, inner=False):
        fields = dict(
            uiDepth=_u32(2 if inner else 1),
            uiSelfIndex=_u32(owner),
            uiStartIndex=_u32(0),
            uiEndIndex=_u32(0),
            fRatioStart=_float(0),
            fRatioEnd=_float(1),
            bDirection=(1, b"\1"),
        )
        if inner:
            fields["uiShapeIndex"] = _u32(0)
        return mapping(**fields)

    edge = line(1)
    inside = line(1, True)
    other = line(0)

    def group(label, internal):
        fault = issue if internal else None
        a = angle if internal else 180
        values = dict(
            bOffsetOnBoundary=(1, bytes([flag if internal else False])),
            fRestSineAngle=_float(math.sin(math.radians((a - 180) / 2))),
            fBKScale=_float(scale if internal else 1),
        )
        if fault == "flag":
            values["bOffsetOnBoundary"] = 1, b"\x02"
        if fault == "type":
            values["fBKScale"] = _u32(1)
        if fault == "size":
            values["fRestSineAngle"] = 6, b"\0"
        if fault == "nan":
            values["fBKScale"] = _float(math.nan)
        if fault == "range":
            values["fRestSineAngle"] = _float(1.01)

        second = inside if internal else other
        if fault == "unknown_owner":
            second = line(100)
        if fault == "unknown_shape":
            second = line(0, True)
        if fault == "unknown_edge":
            second = mapping(
                uiDepth=_u32(1), uiSelfIndex=_u32(1), uiStartIndex=_u32(1), uiEndIndex=_u32(1)
            )
        if fault == "depth":
            second = mapping(uiDepth=_u32(1), uiShapeIndex=_u32(0))

        def pair(last):
            side = other if last and fault == "path" else second
            k = values | dict(fBKScale=_float(1.5)) if last and fault == "state" else values
            return mapping(
                mapSeamLine0=mapping(mapParamLine=edge),
                mapSeamLine1=mapping(mapParamLine=side),
                **k,
            )

        return mapping(
            mapElement=mapping(qsNameUTF8=(15, label), bEditable=(1, bytes([fault != "locked"]))),
            bEditLink=(1, bytes([fault == "linked"])),
            mapSeamLinePairProperty=mapping(**values),
            mapSeamLinePairList=mapping(listSeamLinePair=records(pair(False), pair(True))),
            listParamLineGroup0=records(edge),
            listParamLineGroup1=records(second),
        )

    def branch(mirror):
        selected = b"Mismatch" if issue == "mirror" and mirror else b"Return"
        return mapping(listSeamLinePairGroup=records(group(b"Join", False), group(selected, True)))

    def pattern(name, inner):
        shape = mapping(listLine=records(mapping()))
        return mapping(
            mapElement=mapping(qsNameUTF8=(15, name)),
            mapShape2D=shape,
            listInnerShape=records(shape) if inner else (20, bytes(4)),
        )

    return mapping(
        mapPatternEditor=mapping(
            mapPatternList=mapping(
                listPattern=records(pattern(b"One", False), pattern(b"Two", True))
            ),
            mapSeamLinePairGroup=branch(False),
            mapSeamLinePairGroupWithHalfSymmetry=branch(True),
        )
    )[1]


def _apply(data, patches):
    output = bytearray(data)
    for pos, value in patches:
        output[pos : pos + len(value)] = value
    return bytes(output)


@pytest.mark.parametrize("angle", [0, 90, 180, 315, 360])
def test_all_group_pair_and_mirror_fields_are_consistent(angle):
    pac = _fixture()
    rows = inspect_seams(pac)
    nominal = dict(angle=180, bending_scale=1, turned=False)
    assert len(rows) == 2 and not rows[0]["internal"]
    assert rows[1]["pair_count"] == 2 and rows[1]["internal"]
    assert rows[1]["sides"][1][0]["internal_index"] == 0
    assert rows[1]["sides"][0][0]["pattern_name"] == "Two"
    after = dict(angle=angle, bending_scale=1.25, turned=True)
    edit = SeamProperties(index=1, expected_name="Return", **after)
    patches, summary = seam_changes(pac, [edit])
    assert summary[0]["before"] == nominal
    assert summary[0]["after"] == after
    assert len(patches) == (2 + (angle != 180)) * 3 * 2
    new = _apply(pac, patches)
    assert new == _fixture(angle=angle, scale=1.25, flag=True)
    assert inspect_seams(new) == [rows[0], rows[1] | after]
    assert seam_changes(new, [edit])[0] == []


def test_subset_preserves_existing_angle_and_scale_for_both_kinds():
    original = _fixture(angle=120, scale=1.7, flag=True)
    patches, rows = seam_changes(
        original,
        [
            SeamProperties(index=1, turned=False),
            SeamProperties(index=0, angle=90),
        ],
    )
    assert [r["index"] for r in rows] == [1, 0]
    assert len(patches) == 12
    check = inspect_seams(_apply(original, patches))
    assert check[0]["angle"] == 90
    assert check[1]["angle"] == 120 and check[1]["bending_scale"] == 1.7
    assert check[1]["turned"] is False
    assert seam_changes(original, []) == ([], [])


@pytest.mark.parametrize(
    "issue",
    [
        "flag",
        "type",
        "size",
        "range",
        "nan",
        "unknown_owner",
        "unknown_edge",
        "unknown_shape",
        "depth",
        "path",
        "state",
        "mirror",
    ],
)
def test_damaged_native_seam_records_are_refused(issue):
    data = _fixture(issue=issue)
    with pytest.raises(ValueError):
        inspect_seams(data)
    with pytest.raises(ValueError):
        seam_changes(data, [SeamProperties(index=1, bending_scale=2)])


@pytest.mark.parametrize("issue", ["locked", "linked"])
def test_uneditable_group_can_be_inspected_but_no_write_is_planned(issue):
    data = _fixture(issue=issue)
    assert inspect_seams(data)[1]["internal"]
    with pytest.raises(ValueError, match="Locked or linked"):
        seam_changes(data, [SeamProperties(index=1, turned=True)])


@pytest.mark.parametrize(
    "invalid",
    [
        {},
        dict(angle=361),
        dict(angle=False),
        dict(turned=1),
        dict(bending_scale=math.inf),
        dict(bending_scale=-1),
        dict(slot=1),
        dict(expected_name=""),
    ],
)
def test_strict_edits(invalid):
    with pytest.raises(ValueError):
        SeamProperties(index=0, **invalid)


def test_invalid_selection_or_missing_native_data():
    pac = _fixture()
    with pytest.raises(ValueError, match="Repeated"):
        seam_changes(pac, [SeamProperties(index=0, angle=0)] * 2)
    with pytest.raises(ValueError, match="Unknown"):
        seam_changes(pac, [SeamProperties(index=5, angle=0)])
    with pytest.raises(ValueError, match="name"):
        seam_changes(pac, [SeamProperties(index=0, angle=0, expected_name="Return")])
    with pytest.raises(ValueError):
        inspect_seams(mapping()[1])
    with pytest.raises(ValueError):
        seam_changes(pac[:-1], [SeamProperties(index=0, angle=0)])
