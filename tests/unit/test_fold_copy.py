"""Synthetic record and archive guards. No host, saved garment or external asset."""

import io
import json
import math
import struct
from zipfile import ZIP_DEFLATED, ZipFile

import pytest
from mcp.server.mcpserver import MCPServer

from md_mcp_server.cad import fold_copy
from md_mcp_server.config import ServerConfig
from md_mcp_server.tools.fold_tools import register_fold_tools


def mapping(**fields):
    keys = list(fields)
    values = list(fields.values())
    return (
        22,
        b"".join(
            [
                bytes([len(fields)]),
                bytes(map(len, keys)),
                bytes(t for t, b in values),
                b"".join(struct.pack("<I", len(blob)) for _, blob in values),
                b"".join(k.encode() + fields[k][1] for k in keys),
            ]
        ),
    )


def records(*items):
    return (
        20,
        struct.pack("<IB", len(items), 22)
        + b"".join(struct.pack("<I", len(blob)) for _, blob in items)
        + b"".join(blob for _, blob in items),
    )


def sample(first=180, *, hole=False, duplicate=False):
    def line(degrees):
        return mapping(
            fInnerRestSineAngle=(6, struct.pack("<f", math.sin(math.radians((degrees - 180) / 2)))),
            bHole=(1, bytes([hole])),
            bButtonShape=(1, b"\0"),
            bRenderFolded=(1, b"\1"),
            fInnerBKScale=(6, struct.pack("<f", 1.5)),
        )

    part = mapping(
        mapElement=mapping(qsNameUTF8=(15, b"Panel")),
        listInnerShape=records(line(first), line(135)),
    )
    return mapping(
        mapPatternEditor=mapping(
            mapPatternList=mapping(listPattern=records(*([part] * (2 if duplicate else 1))))
        )
    )[1]


def envelope(code, entries, version=(2025, 1, 107)):
    out = io.BytesIO()
    with ZipFile(out, "w", compression=ZIP_DEFLATED) as z:
        for name, value in entries:
            z.writestr(name, value)
    payload = out.getvalue()
    stub = bytearray(128)
    stub[:16] = f" {code}       CLO ".encode()
    struct.pack_into("<I", stub, 16, 11)
    struct.pack_into("<II", stub, 32, len(stub), len(payload))
    struct.pack_into("<III", stub, 84, *version)
    return bytes(stub) + payload


def project(content, *, extra=(), version=(2025, 1, 107)):
    inner = envelope(
        "ZPAC", [("entry.pac", content), ("second.bin", b"unchanged"), *extra], version
    )
    return envelope("ZPRJ", [("item.zpac", inner), ("other.bin", b"payload")])


@pytest.fixture
def trial(tmp_path):
    assets = tmp_path / "assets"
    assets.mkdir()
    source = assets / "in.zprj"
    source.write_bytes(project(sample()))
    out = tmp_path / "export" / "copy.zprj"
    cfg = ServerConfig(state_dir=tmp_path)
    policy = dict(
        read_only_asset_roots=[str(assets)],
        writable_export_roots=[str(out.parent)],
        private_runtime_dir=str(tmp_path / "private"),
        allow_overwrite_exports=True,
    )
    (tmp_path / "policy.json").write_text(json.dumps(policy), encoding="utf8")
    mcp = MCPServer("fold")
    register_fold_tools(mcp, cfg)
    request = dict(
        source_path=str(source),
        output_path=str(out),
        edits=[
            dict(
                pattern_name="Panel",
                expected_line_count=2,
                lines=[dict(index=0, expected_angle=180, angle=75)],
            )
        ],
    )

    async def run(tool="md_prepare_fold_copy", **kwargs):
        if tool == "md_inspect_internal_elastic":
            return await mcp.call_tool(tool, dict(source_path=str(source)) | kwargs)
        return await mcp.call_tool(tool, request | kwargs)

    return source, out, request, run


async def test_preview_then_publish_only_angle_bytes(trial):
    source, out, _, run = trial
    original = source.read_bytes()
    preview = await run()
    assert not preview.is_error and not out.parent.exists()
    plan = preview.structured_content
    assert plan["dry_run"] and not plan["created"] and plan["verified_slots"] == 1
    args = dict(dry_run=False, preview_id=plan["preview_id"])
    result = await run(**args)
    assert result.structured_content["created"] and not result.structured_content["md_verified"]
    assert source.read_bytes() == original
    with ZipFile(out) as z:
        assert z.read("other.bin") == b"payload"
        with ZipFile(io.BytesIO(z.read("item.zpac"))) as inner:
            assert inner.read("second.bin") == b"unchanged"
            assert inner.read("entry.pac") == sample(75)
    assert (await run(**args)).is_error


@pytest.mark.parametrize("changed", ["missing", "input", "output", "edits"])
async def test_commit_binds_exact_source_edits_and_destination(trial, changed):
    source, out, request, run = trial
    key = (await run()).structured_content["preview_id"]
    if changed == "input":
        source.write_bytes(project(sample(), extra=[("other.dat", b"modified")]))
    elif changed == "output":
        request["output_path"] = str(out.with_name("other.zprj"))
    elif changed == "edits":
        request["edits"][0]["lines"][0]["angle"] = 42
    result = await run(dry_run=False, preview_id=None if changed == "missing" else key)
    assert result.is_error and "STALE_TARGET" in result.content[0].text
    assert not out.parent.exists()


@pytest.mark.parametrize(
    "issue", ["count", "angle", "name", "index", "repeat", "ambiguous", "hole"]
)
async def test_reject_wrong_fold_target(trial, issue):
    source, out, request, run = trial
    edit = request["edits"][0]
    if issue == "count":
        edit["expected_line_count"] = 1
    elif issue == "angle":
        edit["lines"][0]["expected_angle"] = 179
    elif issue == "name":
        edit["pattern_name"] = "Other"
    elif issue == "index":
        edit["lines"][0]["index"] = 2
    elif issue == "repeat":
        edit["lines"] *= 2
    else:
        source.write_bytes(project(sample(hole=issue == "hole", duplicate=issue == "ambiguous")))
    assert (await run()).is_error and not out.parent.exists()


@pytest.mark.parametrize(
    "issue",
    [
        "version",
        "traversal",
        "extra_project",
        "truncated",
        "invalid_native_size",
        "budget",
        "encrypted",
    ],
)
async def test_archive_guards(trial, issue, monkeypatch):
    source, out, _, run = trial
    if issue == "version":
        data = project(sample(), version=(2025, 1, 106))
    elif issue in ("traversal", "extra_project"):
        name = "../stray" if issue == "traversal" else "second.pac"
        data = project(sample(), extra=[(name, b"opaque")])
    elif issue == "truncated":
        data = source.read_bytes()[:-5]
    elif issue == "invalid_native_size":
        data = project(sample()[:-1])
    elif issue == "encrypted":
        data = bytearray(source.read_bytes())
        data[data.find(b"PK\x01\x02") + 8] |= 1
    else:
        monkeypatch.setattr(fold_copy, "_MAX_EXPANDED", 16)
        data = source.read_bytes()
    source.write_bytes(data)
    assert (await run()).is_error and not out.parent.exists()


async def test_authorization_and_publisher_cleanup(trial, tmp_path, monkeypatch):
    source, out, _, run = trial
    assert (await run(output_path=str(source))).is_error
    assert (await run(output_path=str(tmp_path / "other.zprj"))).is_error
    assert (await run(source_path=str(tmp_path / "private" / "secret.zprj"))).is_error
    key = (await run()).structured_content["preview_id"]

    def blocked(*args):
        raise PermissionError("destination denied")

    monkeypatch.setattr(fold_copy.os, "link", blocked)
    assert (await run(dry_run=False, preview_id=key)).is_error
    assert list(out.parent.iterdir()) == []


def elastic_sample(*, enabled=False, ratio=0.85, angle=180, fault=""):
    def point(x):
        return mapping(v2Position=(10, struct.pack("<ff", x, 8)))

    points = [point(-32), point(32)]
    if fault == "extra_point":
        points.append(point(100))
    if fault == "coincident":
        points[1] = points[0]
    if fault == "nonfinite":
        points[1] = point(math.nan)
    line = mapping(
        iLineType=(4, struct.pack("<i", int(fault == "curve"))),
        uiStartPointIndex=(5, struct.pack("<I", 0)),
        uiEndPointIndex=(5, struct.pack("<I", 0 if fault == "loop" else 1)),
        bEditable=(1, b"\1"),
        bLockState=(1, bytes([fault == "locked"])),
        bRubberBand=(1, b"\2" if fault == "flag" else bytes([enabled])),
        fRubberBandRatio=(6, struct.pack("<f", ratio)),
        fRubberBandK=(6, struct.pack("<f", 0 if fault == "strength" else 250000)),
    )
    shape = mapping(
        bHole=(1, bytes([fault == "hole"])),
        bButtonShape=(1, bytes([fault == "button"])),
        bPartialPropertyExist=(1, bytes([fault == "partial"])),
        bClosed=(1, bytes([fault == "closed"])),
        listPoint=records(*points),
        listLine=records(line, line) if fault == "polyline" else records(line),
        fInnerRestSineAngle=(6, struct.pack("<f", math.sin(math.radians((angle - 180) / 2)))),
    )
    part = mapping(
        mapElement=mapping(qsNameUTF8=(15, b"Panel")),
        listInnerShape=records(shape),
    )
    accessory = mapping(mapElement=mapping(qsNameUTF8=(15, b"Hardware")))
    return mapping(
        mapPatternEditor=mapping(mapPatternList=mapping(listPattern=records(accessory, part)))
    )[1]


@pytest.fixture
def elastic_trial(trial):
    source, out, request, run = trial
    source.write_bytes(project(elastic_sample()))
    edit = request["edits"][0]
    edit["expected_line_count"] = 1
    edit["lines"] = [
        dict(
            index=0,
            elastic=dict(expected_enabled=False, expected_ratio=0.85, enabled=True, ratio=0.65),
        )
    ]
    return source, out, edit["lines"][0], run


@pytest.mark.parametrize("ratio", [0.01, 0.85, 0.67891234])
async def test_inspect_internal_elastic_read_only_and_exact_reuse(elastic_trial, ratio):
    source, out, edit, run = elastic_trial
    original = project(elastic_sample(enabled=True, ratio=ratio))
    source.write_bytes(original)
    result = await run("md_inspect_internal_elastic", pattern_name="Panel", indices=[0])
    assert not result.is_error
    payload = result.structured_content
    assert payload["pattern_name"] == "Panel" and payload["expected_line_count"] == 1
    (line,) = payload["lines"]
    assert line["index"] == 0 and line["expected_enabled"] is True
    assert line["strength"] == 250000
    assert struct.pack("<f", line["expected_ratio"]) == struct.pack("<f", ratio)
    edit["elastic"].update(expected_enabled=True, expected_ratio=line["expected_ratio"])
    assert not (await run()).is_error
    assert not out.parent.exists() and source.read_bytes() == original
    assert list(source.parent.iterdir()) == [source]


@pytest.mark.parametrize(
    "issue", ["curve", "flag", "hole", "ambiguous", "denied", "index", "repeat", "empty", "ratio"]
)
async def test_inspection_rejects_unverified_lines(elastic_trial, tmp_path, issue):
    source, out, _, run = elastic_trial
    args = dict(pattern_name="Panel", indices=[0])
    if issue == "denied":
        args["source_path"] = str(tmp_path / "untrusted.zprj")
    elif issue == "ambiguous":
        source.write_bytes(project(sample(duplicate=True)))
    elif issue in {"index", "repeat", "empty"}:
        args["indices"] = {"index": [1], "repeat": [0, 0], "empty": []}[issue]
    else:
        source.write_bytes(
            project(elastic_sample(fault=issue, ratio=math.nan if issue == "ratio" else 0.85))
        )
    result = await run("md_inspect_internal_elastic", **args)
    assert result.is_error and not out.parent.exists()
    if issue == "denied":
        assert "PERMISSION_DENIED" in result.content[0].text


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
async def test_new_copy_preserves_internal_strength_and_other_fields(
    elastic_trial, combined, enabled
):
    source, out, line, run = elastic_trial
    source.write_bytes(project(elastic_sample(enabled=enabled)))
    original = source.read_bytes()
    line["elastic"].update(expected_enabled=enabled, enabled=not enabled)
    if combined:
        line.update(expected_angle=180, angle=125)
    result = await run()
    assert not result.is_error and not out.parent.exists()
    plan = result.structured_content
    assert plan["verified_slots"] == (3 if combined else 2)
    assert plan["edits"][0]["lines"] == [line]
    args = dict(dry_run=False, preview_id=plan["preview_id"])
    assert not (await run(**args)).is_error
    assert source.read_bytes() == original
    assert fold_copy._parts(out.read_bytes())[1] == elastic_sample(
        enabled=not enabled, ratio=0.65, angle=125 if combined else 180
    )
    assert (await run(**args)).is_error


@pytest.mark.parametrize(
    "fault",
    [
        "extra_point",
        "coincident",
        "nonfinite",
        "curve",
        "loop",
        "locked",
        "flag",
        "strength",
        "partial",
        "polyline",
        "hole",
        "button",
        "closed",
        "old_flag",
        "old_ratio",
    ],
)
async def test_internal_elastic_requires_verified_straight_open_line(elastic_trial, fault):
    source, out, line, run = elastic_trial
    if fault == "old_flag":
        line["elastic"]["expected_enabled"] = True
    elif fault == "old_ratio":
        line["elastic"]["expected_ratio"] = 0.851
    else:
        source.write_bytes(project(elastic_sample(fault=fault)))
    assert (await run()).is_error and not out.parent.exists()


async def test_internal_elastic_requires_new_preview_after_ratio_change(elastic_trial):
    _, out, line, run = elastic_trial
    preview = (await run()).structured_content
    line["elastic"]["ratio"] = 0.74
    result = await run(dry_run=False, preview_id=preview["preview_id"])
    assert result.is_error and "STALE_TARGET" in result.content[0].text
    assert not out.parent.exists()


@pytest.mark.parametrize(
    "bad",
    [
        {},
        dict(angle=70),
        dict(expected_angle=180),
        dict(elastic=dict(enabled=True, ratio=0.9)),
        dict(elastic=dict(expected_enabled=False, expected_ratio=0.81, enabled=True, ratio=81)),
        dict(elastic=dict(expected_enabled=False, expected_ratio=0.81, enabled=True, ratio=0)),
        dict(elastic=dict(expected_enabled=False, expected_ratio=0.81, enabled=1, ratio=0.9)),
    ],
)
def test_reject_incomplete_or_unbounded_internal_edit(bad):
    with pytest.raises(ValueError):
        fold_copy.LineAngle(index=0, **bad)


def seam_sample(turned=True, issue=""):
    def line(internal=False):
        return mapping(uiDepth=(5, struct.pack("<I", 2 if internal else 1)))

    def pair(flag, internal=False):
        return mapping(
            mapSeamLine0=mapping(mapParamLine=line(internal)),
            mapSeamLine1=mapping(mapParamLine=line()),
            bOffsetOnBoundary=(1, bytes([flag])),
        )

    def group(name, current, fault=""):
        return mapping(
            mapElement=mapping(qsNameUTF8=(15, name)),
            mapSeamLinePairProperty=mapping(
                bOffsetOnBoundary=(1, b"\x02" if fault == "invalid" else bytes([current])),
                fRestSineAngle=(6, struct.pack("<f", 0.75)),
            ),
            listParamLineGroup0=records(line(fault == "group_internal")),
            listParamLineGroup1=records(line()),
            mapSeamLinePairList=mapping(
                listSeamLinePair=records(
                    pair(current),
                    pair(not current if fault == "state" else current, fault == "internal"),
                )
            ),
        )

    def branch(mirror):
        return mapping(
            listSeamLinePairGroup=records(
                group(b"Edge" if issue == "ambiguous" else b"Other", True),
                group(b"Different" if mirror and issue == "mirror" else b"Edge", turned, issue),
            )
        )

    return mapping(
        mapPatternEditor=mapping(
            mapSeamLinePairGroup=branch(False), mapSeamLinePairGroupWithHalfSymmetry=branch(True)
        )
    )[1]


@pytest.fixture
def seam_trial(trial):
    source, out, request, run = trial
    source.write_bytes(project(seam_sample()))
    request.update(
        expected_group_count=2,
        edits=[
            dict(
                index=1,
                expected_name="Edge",
                expected_pair_count=2,
                expected_turned=True,
                turned=False,
            )
        ],
    )

    async def invoke(**kwargs):
        return await run(tool="md_prepare_seam_copy", **kwargs)

    return source, out, request, invoke


@pytest.mark.parametrize("current", [True, False])
async def test_seam_copy_only_changes_selected_mirrors_and_pairs(seam_trial, current):
    source, out, request, run = seam_trial
    request["edits"][0].update(expected_turned=current, turned=not current)
    source.write_bytes(project(seam_sample(current)))
    original = source.read_bytes()
    preview = await run()
    assert not preview.is_error and not out.parent.exists()
    plan = preview.structured_content
    assert plan["verified_slots"] == 6 and plan["expected_group_count"] == 2
    args = dict(dry_run=False, preview_id=plan["preview_id"])
    assert not (await run(**args)).is_error
    assert source.read_bytes() == original
    assert fold_copy._parts(out.read_bytes())[1] == seam_sample(not current)
    assert (await run(**args)).is_error


@pytest.mark.parametrize(
    "issue",
    [
        "state",
        "internal",
        "group_internal",
        "invalid",
        "ambiguous",
        "mirror",
        "count",
        "pairs",
        "name",
        "index",
        "duplicate",
        "old",
        "no_change",
        "changed_plan",
        "missing_preview",
        "bad_path",
    ],
)
async def test_seam_copy_rejects_unverifiable_edits(seam_trial, issue, tmp_path):
    source, out, request, run = seam_trial
    preview = (await run()).structured_content
    edit = request["edits"][0]
    if issue == "count":
        request["expected_group_count"] = 1
    elif issue == "pairs":
        edit["expected_pair_count"] = 1
    elif issue == "name":
        edit["expected_name"] = "Other"
    elif issue == "index":
        edit["index"] = 0
    elif issue == "duplicate":
        request["edits"] *= 2
    elif issue == "old":
        edit.update(expected_turned=False, turned=True)
    elif issue == "no_change":
        edit["turned"] = True
    elif issue in {"changed_plan", "missing_preview"}:
        if issue == "changed_plan":
            request.update(expected_group_count=3, preview_id=preview["preview_id"])
        request["dry_run"] = False
    elif issue == "bad_path":
        request["output_path"] = str(tmp_path / "denied.zprj")
    else:
        source.write_bytes(project(seam_sample(issue=issue)))
    result = await run()
    assert result.is_error and not out.parent.exists()
    if issue in {"changed_plan", "missing_preview"}:
        assert "STALE_TARGET" in result.content[0].text
