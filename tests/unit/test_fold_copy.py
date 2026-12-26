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
