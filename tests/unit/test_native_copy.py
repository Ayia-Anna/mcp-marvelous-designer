"""Round trip synthetic material and physical settings through the public tools."""

import json
import struct
from types import SimpleNamespace

import pytest
from mcp.server.mcpserver import MCPServer
from test_fold_copy import mapping, project, records
from test_native_properties import _pattern, _sample
from test_native_seams import _fixture

from md_mcp_server.cad.fold_copy import _parts, _Record
from md_mcp_server.config import ServerConfig
from md_mcp_server.tools import native_tools


def _expand(mapping_fields):
    return {k: (v.kind, v.raw(v.kind, v.size)) for k, v in mapping_fields.items()}


def _project(frozen=False, bad=False, duplicate=False):
    def panel(name):
        fields = _expand(_pattern(_sample(fault="triangle" if bad else "")))
        return mapping(
            **(
                fields
                | dict(
                    mapElement=mapping(qsNameUTF8=(15, name)),
                    mapPatternDynamics=mapping(
                        bFreeze=(1, bytes([frozen])),
                        bSolidified=(1, b"\0"),
                        fAdditionalCollisionThickness=(6, struct.pack("<f", 2)),
                    ),
                    listPin=(20, bytes(4)),
                    bDraped=(1, b"\0"),
                    baPosition3D=(15, bytes(60)),
                )
            )
        )

    pac = _fixture()
    e = _expand(_Record(pac, 0, len(pac)).mapping()["mapPatternEditor"].mapping())
    e["mapPatternList"] = mapping(
        listPattern=records(panel(b"One"), panel(b"One" if duplicate else b"Two"))
    )
    return project(mapping(mapPatternEditor=mapping(**e))[1])


class Client:
    def resolve_instance(self, key):
        return SimpleNamespace(instance_id="demo")

    def call(self, method, params, **kwargs):
        assert method == "scene.get_summary"
        return {"avatar_count": 1, "revision": "now"}


@pytest.fixture
def native(tmp_path):
    cfg = ServerConfig(state_dir=tmp_path)
    source = tmp_path / "input.zprj"
    target = tmp_path / "out.zprj"
    source.write_bytes(_project())
    (tmp_path / "policy.json").write_text(
        json.dumps(
            dict(
                writable_export_roots=[str(tmp_path)],
                private_runtime_dir=str(tmp_path / "private"),
                allow_overwrite_exports=True,
            )
        ),
        encoding="utf8",
    )
    m = MCPServer("mock")
    native_tools.register_native_tools(m, Client(), cfg)
    opts = dict(
        source_path=str(source),
        output_path=str(target),
        edits=[
            dict(
                pattern_name="Two",
                placement=dict(
                    kind="follow", host="One", center_uv_mm=[0, 2.5], offset_mm=2, scale=[0.5, 0.5]
                ),
            ),
            dict(
                pattern_name="One",
                placement=dict(kind="plane", center_mm=[17, 90, 10]),
                properties=dict(
                    collision_mm=0.9,
                    lines=[
                        dict(scope="internal", index=0, angle=39, elastic_enabled=True, ratio=0.52),
                        dict(scope="edge", index=0, ratio=0.57),
                    ],
                ),
            ),
        ],
        seams=[dict(index=1, expected_name="Return", turned=True, angle=239, bending_scale=1.4)],
    )

    async def execute(req=None, err=None, tool="md_prepare_native_copy"):
        result = await m.call_tool(tool, opts if req is None else req)
        if err:
            assert result.is_error and err in str(result.content)
            return
        assert not result.is_error, str(result.content)
        return result.structured_content

    return source, target, opts, execute


async def test_plan_follow_before_host_and_read_back(native):
    src, dst, opts, run = native
    original = src.read_bytes()
    p = await run()
    assert not dst.exists() and not p["created"] and p["placement_crossings"]["checked"]
    assert p["placement_crossings"]["triangle_pairs"] == 0
    assert [q["pattern_name"] for q in p["patterns"]] == ["One", "Two"]
    request = opts | dict(dry_run=False, preview_id=p["preview_id"])
    await run(request | dict(seams=[]), "STALE_TARGET")
    await run(request | dict(output_path=str(dst.with_stem("another"))), "STALE_TARGET")
    assert not dst.exists()
    assert (await run(request))["created"]
    await run(request, "PERMISSION_DENIED")
    result = await run(dict(source_path=str(dst)), tool="md_inspect_native_project")
    a, b = result["patterns"]
    assert a["draped"] and b["draped"] and not a["pinned"]
    assert a["world_bounds_mm"][2] == (10, 10) and b["world_bounds_mm"][2] == (12, 12)
    assert a["collision_mm"] == pytest.approx(0.9)
    assert a["lines"][0]["angle"] == pytest.approx(39, abs=0.001)
    assert a["lines"][0]["elastic_enabled"]
    assert a["lines"][1]["ratio"] == 0.57
    assert result["seams"][1]["turned"] and result["seams"][1]["angle"] == pytest.approx(
        239, abs=0.001
    )
    assert b["lines"][0]["angle"] == 180
    assert src.read_bytes() == original and b"Keep" in _parts(dst.read_bytes())[1]


async def test_local_offset_modifies_only_a_placed_panel_in_a_new_copy(native):
    _, dst, opts, run = native
    change = dict(
        pattern_name="One",
        placement=dict(
            kind="local_offset", center_uv_mm=[0, 2.5], radii_mm=[5, 6], delta_mm=[0, 0, -1]
        ),
    )
    await run(opts | dict(edits=[change]), "already placed")
    preview = await run()
    await run(opts | dict(dry_run=False, preview_id=preview["preview_id"]))
    before = dst.read_bytes()
    target = dst.with_stem("offset")
    req = dict(source_path=str(dst), output_path=str(target), edits=[change])
    review = await run(req)
    assert review["placement_crossings"]["triangle_pairs"] == 0
    assert review["patterns"][0]["was_draped"]
    await run(req | dict(dry_run=False, preview_id=review["preview_id"]))
    assert dst.read_bytes() == before
    a, b = (await run(dict(source_path=str(target)), tool="md_inspect_native_project"))["patterns"]
    low, high = a["world_bounds_mm"][2]
    assert 9 <= low < high < 10
    assert b["world_bounds_mm"][2] == (12, 12)


@pytest.mark.parametrize(
    "fault",
    [
        "frozen",
        "bad",
        "duplicate",
        "cycle",
        "host",
        "name",
        "double",
        "clearance",
        "empty",
        "absent",
        "edit",
    ],
)
async def test_invalid_project_requests_do_not_publish(native, fault):
    src, dst, opts, run = native
    if fault in ("frozen", "bad", "duplicate"):
        src.write_bytes(_project(**{fault: True}))
    elif fault == "cycle":
        opts["edits"][1]["placement"] = dict(opts["edits"][0]["placement"], host="Two")
    elif fault == "host":
        opts["edits"].pop()
    elif fault == "name":
        opts["edits"][0]["pattern_name"] = "No match"
    elif fault == "double":
        opts["edits"].append(opts["edits"][0])
    elif fault == "clearance":
        opts["edits"][1]["clearance_mm"] = 5
    elif fault == "empty":
        opts.update(edits=[], seams=[])
    elif fault == "absent":
        opts["edits"][1]["properties"]["lines"][0]["index"] = 18
    elif fault == "edit":
        opts["edits"][1]["placement"]["front"] = [0, 1, 0]
    await run(err="INVALID_PARAMETERS")
    assert not dst.exists()


async def test_clearance_is_bound_to_live_revision_and_surface(native, monkeypatch):
    src, dst, opts, run = native
    obj = src.with_suffix(".obj")
    obj.write_text("v -200 -200 8\nv 200 -200 8\nv 0 300 8\nf 1 2 3\n")
    monkeypatch.setattr(native_tools, "sample", lambda *args: args[-1](obj))
    opts["edits"][1]["clearance_mm"] = 5
    await run(opts | dict(expected_revision="old"), "STALE_TARGET")
    opts["expected_revision"] = "now"
    p = await run()
    assert p["patterns"][0]["clearance"]["moved_vertices"] == 5
    assert p["patterns"][1]["placed"]["world_bounds_mm"][2] == (15, 15)
    obj.write_text(obj.read_text().replace(" 8", " 7"))
    await run(opts | dict(dry_run=False, preview_id=p["preview_id"]), "STALE_TARGET")
    assert not dst.exists()


async def test_native_preview_identifies_intersecting_panels(native):
    _, _, opts, run = native
    opts["edits"][0]["placement"] = dict(kind="plane", center_mm=[18, 89, 10], front=[1, 0, 0])
    hits = (await run())["placement_crossings"]
    assert hits["triangle_pairs"] > 0 and set(hits["component_pairs"][0]["patterns"]) == {
        "One",
        "Two",
    }


def test_full_schema_default_round_trip():
    from md_mcp_server.cad.native_copy import NativeEdit

    sample = NativeEdit(pattern_name="A", placement=dict(kind="plane", center_mm=[0, 0, 0]))
    assert NativeEdit.model_validate_json(sample.model_dump_json()) == sample
    with pytest.raises(ValueError, match="needs clearance"):
        NativeEdit.model_validate(sample.model_dump() | dict(max_push_mm=4))


def test_shallow_turn_preserves_first_radius_without_extrapolating():
    from md_mcp_server.cad.panel_surface import WrapPanel, map_panel

    spec = WrapPanel(
        kind="wrap",
        turn_mm=12,
        turn_deg=-20,
        stations=[
            dict(center_mm=[0, 0, 0], radii_mm=[30, 30], t=0),
            dict(center_mm=[0, 10, 0], radii_mm=[60, 60], t=0.1),
            dict(center_mm=[0, 88, 0], radii_mm=[60, 60], t=1),
        ],
    )
    a, b, c, _ = map_panel([(-40, 0), (0, 0), (40, 0), (0, 100)], spec)
    assert a[0] < b[0] < c[0] and b[1] < 0 and 25 < b[2] < 30


async def test_partial_placement_checks_an_unchanged_host(native):
    _, dst, opts, run = native
    p = await run()
    await run(opts | dict(dry_run=False, preview_id=p["preview_id"]))
    req = dict(
        source_path=str(dst),
        output_path=str(dst.with_stem("adjust")),
        edits=[
            dict(
                pattern_name="Two",
                placement=dict(kind="plane", center_mm=[18, 89, 10], front=[1, 0, 0]),
            )
        ],
    )
    r = await run(req)
    hits = r["placement_crossings"]
    assert len(r["patterns"]) == 1 and not hits["omitted"]
    assert hits["triangle_pairs"] > 0 and set(hits["patterns"]) == {"One", "Two"}
