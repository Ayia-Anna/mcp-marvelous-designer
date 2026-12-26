"""Check that sewing advice leads to the appropriate reusable parts and draft edges."""

from unittest.mock import Mock

import pytest

from md_mcp_server.config import ServerConfig
from md_mcp_server.knowledge import Knowledge
from md_mcp_server.server import create_server


@pytest.fixture(scope="module")
def library():
    with pytest.MonkeyPatch.context() as env:
        env.delenv("MD_MCP_KNOWLEDGE_DIR", raising=False)
        return Knowledge.load()


@pytest.mark.parametrize(
    "query, template, technique, component",
    [
        ("分片小翻领", "turnover_collar", "assembly.turnover", "component.turnover"),
        ("pointed collar", "turnover_collar", "assembly.turnover", "component.turnover"),
        ("后领贴边", "neck_facing", "assembly.neck_facing", "component.neck_facing"),
        ("back neck facing", "neck_facing", "assembly.neck_facing", "component.neck_facing"),
        ("通长门襟", "jacket", "assembly.facing", "component.placket"),
        ("前开口对位", "bodice", "assembly.facing", "component.placket"),
        ("front alignment", "jacket", "assembly.facing", "component.placket"),
        ("内线固定", "jacket", "assembly.closure", "component.placket"),
        ("袖山小褶", "sleeve", "shaping.tuck", "component.arm"),
        ("waist tuck", "dress", "shaping.tuck", "component.pelvis"),
        ("连裁袖口", "sleeve", "assembly.cuff", "component.arm"),
        ("elastic cuff", "sleeve", "assembly.cuff", "component.arm"),
        ("片内弹性", "sleeve", "support.elastic", "component.arm"),
        ("internal elastic", "sleeve", "support.elastic", "component.arm"),
        ("翻折袖口带", "fullness_panel", "assembly.cuff", "component.edge_band"),
        ("separate cuff", "sailor_blouse", "assembly.cuff", "component.edge_band"),
        ("腰贴带", "fullness_panel", "assembly.trim", "component.trim"),
        ("collar fabric", "turnover_collar", "inspection.material", "component.turnover"),
        ("碰撞厚度", "neck_facing", "inspection.material", "component.neck_facing"),
    ],
)
def test_construction_terms_reach_matching_parts(library, query, template, technique, component):
    results = library.search(query, template, "", 3, 0, "technique")["results"]
    assert results[0]["id"] == technique
    operation, part = library.guides([technique, component])["guides"]
    assert component in operation["used_by"]
    assert technique in part["techniques"]
    assert template in part["templates"]


def test_alternative_finishes_are_only_suggested_when_relevant(library):
    for template, technique in [
        ("turnover_collar", "assembly.turnover"),
        ("neck_facing", "assembly.neck_facing"),
        ("collar", "assembly.stand"),
    ]:
        hints = library.for_draft(template, {}, [])["knowledge"]
        assert set(hints["ids"]) & {
            "assembly.stand",
            "assembly.neck_facing",
            "assembly.turnover",
        } == {technique}
        material = library.for_draft(template, {}, ["fabric_presets"])
        assert "inspection.material" in material["knowledge"]["ids"]
    for template in ("sleeve", "skirt", "dress"):
        assert "shaping.tuck" not in library.for_draft(template, {}, [])["knowledge"]["ids"]


async def test_mcp_guided_neck_previews_expose_the_documented_interfaces(tmp_path, monkeypatch):
    monkeypatch.delenv("MD_MCP_KNOWLEDGE_DIR", raising=False)
    mcp, client = create_server(ServerConfig(state_dir=tmp_path))
    client.call = Mock(side_effect=AssertionError("Unexpected host call"))

    async def call(tool, **kwargs):
        response = await mcp.call_tool(tool, kwargs)
        assert not response.is_error, response.content
        return response.structured_content

    try:
        selected = await call("md_search_knowledge", query="连片尖领", kind="component")
        part = selected["results"][0]["id"]
        assert part == "component.turnover"
        support = await call("md_get_construction_guide", ids=["assembly.cuff", "support.elastic"])
        for item in support["guides"]:
            assert {"md_inspect_internal_elastic", "md_prepare_fold_copy"} <= set(item["tools"])
        guides = await call("md_get_construction_guide", ids=[part, "assembly.turnover"])
        component, method = guides["guides"]
        assert method["id"] in component["techniques"]
        preview = method["example_call"]
        for layout, roles in [("split", {"CollarLeft", "CollarRight"}), ("continuous", {"Collar"})]:
            args = preview["arguments"] | {
                "parameters": {"collar_layout": layout},
                "include_preview_on_dry_run": False,
            }
            result = await call(preview["tool"], **args)
            assert method["id"] in result["knowledge"]["ids"]
            draft = result["draft"]
            assert set(draft["edge_ids"]) == roles | {role + "Facing" for role in roles}
            interface = component["interfaces"]["分片领根" if layout == "split" else "连片领根"]
            for role in roles:
                assert role in interface
                assert draft["guide_labels"][role] == ["roll"]
                neck = [name for name in draft["edge_ids"][role] if name.startswith("neck_")]
                assert neck and all(name in interface for name in neck)

        guides = await call(
            "md_get_construction_guide", ids=["component.neck_facing", "assembly.neck_facing"]
        )
        facing, method = guides["guides"]
        preview = method["example_call"]
        result = await call(
            preview["tool"], **preview["arguments"], include_preview_on_dry_run=False
        )
        interfaces = " ".join(facing["interfaces"].values())
        assert all(name in interfaces for name in result["draft"]["edge_ids"]["BackNeckFacing"])
        assert not result["preflight"]["seams"]
        client.call.assert_not_called()
    finally:
        client.close_all()
