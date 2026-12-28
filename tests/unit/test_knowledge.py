import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from md_mcp_server.config import ServerConfig
from md_mcp_server.knowledge import Knowledge
from md_mcp_server.server import create_server
from md_mcp_server.tools import review_tools, spatial_tools


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    monkeypatch.delenv("MD_MCP_KNOWLEDGE_DIR", raising=False)


@pytest.fixture(scope="module")
def index():
    with pytest.MonkeyPatch.context() as env:
        env.delenv("MD_MCP_KNOWLEDGE_DIR", raising=False)
        return Knowledge.load()


@pytest.fixture
def server(tmp_path):
    mcp, client = create_server(ServerConfig(state_dir=tmp_path))
    client.call = Mock(side_effect=AssertionError("Unexpected host call"))
    try:
        yield mcp, client
    finally:
        client.close_all()


@pytest.mark.parametrize(
    "query,expected",
    [
        ("袖口做百褶", {"assembly.cuff", "volume.pleat"}),
        ("Pleated CUFFS", {"assembly.cuff", "volume.pleat"}),
        ("无定位点的围巾", {"support.surface", "support.loop"}),
        ("驳领不翻折，挂面卷边", {"assembly.lapel", "assembly.facing"}),
        ("门襟漏缝", {"assembly.closure"}),
        ("领带打结", {"assembly.mount", "support.thread"}),
        ("转省和公主线", {"shaping.transfer", "shaping.panel"}),
        ("窗帘抽褶", {"volume.gather"}),
        ("ｐｌｅａｔｓ袖山", {"volume.pleat", "assembly.sleeve"}),
    ],
)
def test_search_components_and_symptoms(index, query, expected):
    found = index.search(query, "", "", 6, 0)
    assert expected <= {item["id"] for item in found["results"]}


@pytest.mark.parametrize(
    "words, expected",
    [
        ("sailor 水手服 水手 sailor_blouse", "combine.bib"),
        ("西装 西服 外套 suit blazer jacket", "combine.opening"),
        ("连衣裙 dress", "combine.waist"),
        ("炸裂 explosion blowup", "inspection.recovery"),
    ],
)
async def test_search_short_forms_and_template_aliases(server, words, expected):
    mcp, _ = server
    for word in words.split():
        reply = await mcp.call_tool("md_search_knowledge", {"query": word})
        assert expected in {item["id"] for item in reply.structured_content["results"]}, word


def test_short_terms_keep_word_boundaries_and_query_direction(index):
    for query in ("suitcase", "jack", "resuit", "dressage", "水"):
        assert not index.search(query, "", "", 12, 0)["results"]
    for query, expected in (
        ("帮我找一件西装外套", "combine.opening"),
        ("why did the cloth blow up?", "inspection.recovery"),
    ):
        assert expected in {item["id"] for item in index.search(query, "", "", 6, 0)["results"]}


@pytest.mark.parametrize(
    "query, kind, expected",
    [
        ("sailor", "component", "component.shell"),
        ("连衣裙", "combination", "combine.waist"),
        ("水手衬衣", "combination", "combine.bib"),
        ("circle_skirt", "style", "style.circle"),
        ("jacket", "technique", "assembly.lapel"),
    ],
)
def test_template_search_reaches_each_kind(index, query, kind, expected):
    hits = index.search(query, "", "", 12, 0, kind)
    assert expected in {x["id"] for x in hits["results"]}
    assert {x["kind"] for x in hits["results"]} == {kind}


async def test_planners_are_offline_and_have_distinct_inputs(server):
    mcp, _ = server
    tools = {tool.name: tool for tool in await mcp.list_tools()}
    for name in (
        "md_plan_tension",
        "md_plan_layers",
        "md_plan_construction",
        "md_plan_segmented_arc",
    ):
        assert (
            tools[name].annotations.read_only_hint and not tools[name].annotations.open_world_hint
        )
    arc = tools["md_plan_segmented_arc"].input_schema["$defs"]
    assert "Station" not in arc
    assert {"pleats", "radius_mm", "sweep_deg", "center_mm", "fall_mm"} <= set(
        arc["ArcSector"]["required"]
    )
    assert "Station" in tools["md_place_surface_sheet"].input_schema["$defs"]


def test_browse_and_filter(index):
    ids = []
    offset = 0
    while offset is not None:
        page = index.search("", "", "", 6, offset)
        ids.extend(item["id"] for item in page["results"])
        offset = page["next_offset"]
    assert sorted(index.by_id) == ids
    assert not index.search("unrelated", "", "", 6, 0)["results"]
    filtered = index.search("", "top+skirt", "shaping", 12, 0)
    assert all(item["id"].startswith("shaping.") for item in filtered["results"])
    assert {"shaping.balance", "shaping.seat"} <= {i["id"] for i in filtered["results"]}


async def test_guides_and_examples_are_callable(server, index):
    mcp, client = server
    tools = {tool.name: tool for tool in await mcp.list_tools()}
    for name in ("md_search_knowledge", "md_get_construction_guide"):
        assert tools[name].annotations.read_only_hint
        assert not tools[name].annotations.open_world_hint
    for key in index.techniques:
        reply = await mcp.call_tool("md_get_construction_guide", {"ids": [key]})
        assert not reply.is_error
        entry = reply.structured_content["guides"][0]
        assert set(entry["tools"]) <= tools.keys()
        assert entry["steps"] and entry["fixes"] and entry["check"] and entry["limit"]
        if not (call := entry.get("example_call")):
            continue
        args = call["arguments"]
        if call["tool"] == "md_build_pattern_template":
            assert args["dry_run"] and not args["auto_arrange"]
        else:
            assert call["tool"] in {"md_plan_layers", "md_plan_tension"}
        result = await mcp.call_tool(call["tool"], args)
        assert not result.is_error, (key, result.content[0].text)
        if key == "assembly.mount":
            layers = [s["request"]["layers"] for s in result.structured_content["steps"]]
            assert layers[0]["FallFront"] > layers[1]["Cover"] > layers[1]["Drop"]
            support = result.structured_content["steps"][0]["assembly"]
            assert "CollarFront" in support[-2]["roles"]
            assert "FallFront" in support[-1]["roles"]
            for stage in entry["example_stage_order"]:
                group = result.structured_content["steps"][stage["wear_index"] - 1]
                preview = await mcp.call_tool(
                    "md_build_pattern_template",
                    {
                        **group["request"],
                        "auto_arrange": False,
                        "piece_stage": stage["piece_stage"],
                        "include_preview_on_dry_run": False,
                    },
                )
                assert not preview.is_error
                assert set(preview.structured_content["draft"]["edge_ids"]) == set(stage["roles"])
                assert stage["join_external_before_simulation"] == ("Drop" in stage["roles"])
            step = result.structured_content["steps"][1]
            assert step["assembly"][0]["external_seams"]
            assert {"assembly.sequence", "assembly.mount", "assembly.join"} <= set(
                step["knowledge"]["ids"]
            )
        if call["tool"] == "md_plan_tension":
            assert key in result.structured_content["knowledge"]["ids"]
    client.call.assert_not_called()


async def test_hints_depend_on_actual_parameters(server):
    mcp, client = server
    for params, expected, excluded in [
        ({}, "shaping.balance", "shaping.transfer"),
        ({"shaping": "princess", "dart_intake": 14}, "shaping.panel", "shaping.transfer"),
    ]:
        result = await mcp.call_tool(
            "md_build_pattern_template",
            dict(template="bodice", parameters=params, include_preview_on_dry_run=False),
        )
        hints = result.structured_content["knowledge"]
        assert expected in hints["checks"] and excluded not in hints["ids"]
    plan = await mcp.call_tool("md_plan_tension", {"release_groups": [["Band"]]})
    assert "support.release" in plan.structured_content["knowledge"]["ids"]
    client.call.assert_not_called()


async def test_distinguish_paired_extensions_from_gathers_and_overlays(server, index):
    mcp, _ = server
    args = index.by_id["assembly.extension"].next_call()["arguments"]
    layers = args["layers"]
    for panel in layers[1:]:
        panel["parameters"].update(fullness=1, return_length=0, spread_deg=70)
        panel["attachments"][0]["fullness"] = 1
    r = await mcp.call_tool("md_plan_layers", args)
    assert not r.is_error
    for step in r.structured_content["steps"][1:]:
        ids = set(step["knowledge"]["ids"])
        assert {"assembly.extension", "assembly.cuff", "volume.radial"} <= ids
        assert not {"volume.overlay", "volume.return", "volume.gather"} & ids
    layers[0]["role_layers"] = {"Missing": 1}
    assert (await mcp.call_tool("md_plan_layers", args)).is_error


async def test_explicit_overlap_and_gather_strength(server):
    mcp, _ = server
    panel = dict(
        component="fullness_panel",
        parameters=dict(fullness=1.4, spread_deg=0),
        overlap_zones=["waist"],
    )
    r = await mcp.call_tool("md_plan_layers", {"layers": [panel, panel]})
    ids = r.structured_content["steps"][0]["knowledge"]["ids"]
    assert "volume.overlay" in ids and "volume.gather" in ids
    assert "volume.radial" not in ids


@pytest.mark.parametrize("query", ["续算自交", "接缝自交", "self intersection", "mesh components"])
def test_locate_crossings_on_open_and_closed_panels(index, query):
    for template in ("pleat_grid", "pleated_skirt", "fullness_panel"):
        hits = index.search(query, template, "", 4, 0, "technique")
        assert hits["results"][0]["id"] == "inspection.crossing"
    guide = index.guides(["inspection.crossing"])["guides"][0]
    assert {"assembly.join", "assembly.trim", "volume.lock"} <= set(guide["related"])
    assert any("component_pairs" in s for s in guide["steps"])


@pytest.mark.parametrize(
    ("query", "key", "tool"),
    [
        ("褶根自交", "volume.triplet", "md_check_surface_crossings"),
        ("pleat return seam", "volume.triplet", "md_check_surface_crossings"),
        ("贴带穿插", "assembly.trim", "md_set_pattern_properties"),
        ("ribbon penetration", "assembly.trim", "md_set_pattern_properties"),
    ],
)
def test_contact_fixes_transfer_across_supports(index, query, key, tool):
    for template in ("pleat_grid", "pleated_skirt"):
        hits = index.search(query, template, "", 4, 0, "technique")
        assert hits["results"][0]["id"] == key
    guide = index.guides([key])["guides"][0]
    assert tool in guide["tools"]
    assert "inspection.crossing" in guide["related"]


@pytest.mark.parametrize("query", ["格纹贴图", "对格", "plaid", "windowpane check"])
def test_plaid_routes_to_material_tools(index, query):
    key = index.search(query, "", "", 1, 0, "technique")["results"][0]["id"]
    assert key == "inspection.material"
    tools = index.guides([key])["guides"][0]["tools"]
    assert {"md_create_plaid_texture", "md_set_fabric_texture", "md_list_fabrics"} <= set(tools)


async def test_review_and_crossing_signals_are_read_only(server, monkeypatch):
    mcp, client = server
    client.resolve_instance = Mock(return_value=SimpleNamespace(instance_id="rig"))
    client.call = Mock(return_value=dict(revision="A", avatar_count=1, pattern_count=2))
    monkeypatch.setattr(
        review_tools, "_observe", lambda *_: ({}, dict(warnings=["possible_clipping"]), "eA==")
    )
    r = await mcp.call_tool("md_review_drape", {"auto_correct": False})
    assert "inspection.views" in r.structured_content["knowledge"]["ids"]
    monkeypatch.setattr(spatial_tools, "sample", lambda *_: [1])
    monkeypatch.setattr(
        spatial_tools, "crossings", lambda *a, **kw: dict(triangle_pairs=len(a) - 1)
    )
    r = await mcp.call_tool("md_check_surface_crossings", {"expected_revision": "A"})
    assert r.structured_content["knowledge"]["ids"] == ["inspection.crossing"]
    assert all(c.args[0] == "scene.get_summary" for c in client.call.call_args_list)


async def test_toolset_and_invalid_arguments(tmp_path):
    mcp, client = create_server(ServerConfig(state_dir=tmp_path, toolsets=("knowledge",)))
    try:
        assert {t.name for t in await mcp.list_tools()} == {
            "md_search_knowledge",
            "md_get_construction_guide",
            "md_plan_construction",
        }
        for args in (dict(limit=13), dict(offset=-1), dict(query="..."), dict(template="unknown")):
            assert (await mcp.call_tool("md_search_knowledge", args)).is_error
        for ids in ([], ["unknown"], ["assembly.cuff"] * 2, ["x"] * 7):
            assert (await mcp.call_tool("md_get_construction_guide", {"ids": ids})).is_error
    finally:
        client.close_all()


def write_pack(path, *records):
    path.write_text(json.dumps(dict(schema_version=1, techniques=records)), encoding="utf-8")


@pytest.mark.parametrize("order", [[1, 2, 1, 1, 2, 1], [1, 1, 1, 2], [1, 1, 1, 2, 2, 1, 1]])
def test_update_rejects_missing_support_or_wrong_stage_count(index, tmp_path, monkeypatch, order):
    monkeypatch.setenv("MD_MCP_KNOWLEDGE_DIR", str(tmp_path))
    entry = index.by_id["assembly.mount"].model_dump()
    write_pack(
        tmp_path / "update.json", dict(entry, revision=entry["revision"] + 1, stage_layers=order)
    )
    assert Knowledge.load().fallback


def test_updates_replace_whole_records_on_restart(tmp_path, monkeypatch, index):
    monkeypatch.setenv("MD_MCP_KNOWLEDGE_DIR", str(tmp_path))
    key = "assembly.lapel"
    old = index.by_id[key].model_dump()
    revision = old["revision"] + 1
    new = dict(old, revision=revision, title="替换条目", terms=["new method"], check="新版检查")
    other = dict(new, id="custom.part", revision=1, related=[key], terms=["other method"])
    write_pack(tmp_path / "parts.json", other, new)
    loaded = Knowledge.load()
    assert not loaded.fallback and len(loaded.by_id) == len(index.by_id) + 1
    assert loaded.search("new method", "", "", 1, 0)["results"][0]["id"] == key
    assert index.search("notched collar", "jacket", "", 1, 0)["total"] == 1
    assert loaded.search("notched collar", "jacket", "", 1, 0)["total"] == 0
    assert loaded.hints("jacket")["knowledge"]["checks"][key] == "新版检查"
    assert loaded.guides([key])["guides"][0]["revision"] == revision
    assert index.by_id[key].revision == old["revision"]
    write_pack(tmp_path / "conflict.json", new)
    assert Knowledge.load().fallback
    assert loaded.by_id[key].revision == revision


@pytest.mark.parametrize(
    "invalid",
    [
        dict(revision=1),
        dict(related=["unknown.key"]),
        dict(templates=["missing"]),
        dict(preview=dict(component="jacket", parameters={"unknown": 3})),
        dict(source="private"),
        dict(title="https://example.invalid/"),
        dict(steps=["example.png"]),
        dict(steps=["/private/input"]),
        dict(terms=["../local/input"]),
        dict(terms=["example．ＺＦＡＢ"]),
        dict(fixes={"参考片段.vtt中的参数": "检查"}),
        dict(steps=["示例.7z"]),
        dict(steps=["03:07"]),
    ],
)
def test_invalid_update_falls_back_atomically(index, tmp_path, monkeypatch, invalid):
    monkeypatch.setenv("MD_MCP_KNOWLEDGE_DIR", str(tmp_path))
    entry = index.by_id["assembly.lapel"].model_dump()
    entry["revision"] += 1
    write_pack(tmp_path / "a.json", dict(entry, id="custom.valid"))
    write_pack(tmp_path / "b.json", entry | invalid)
    loaded = Knowledge.load()
    assert loaded.fallback
    assert loaded.by_id == index.by_id
    assert str(tmp_path) not in json.dumps(loaded.guides(["assembly.lapel"]))
