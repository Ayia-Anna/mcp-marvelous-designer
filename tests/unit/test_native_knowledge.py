"""Check placement and property discovery through the offline construction library."""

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
    "phrase,template,key",
    [
        ("无定位点排布", "skirt", "support.native"),
        ("三维初排", "sleeve", "support.native"),
        ("native placement", "slipcover", "support.native"),
        ("follow panel", "fullness_panel", "support.native"),
        ("平面摆放", "cushion", "support.native"),
        ("缝线折角", "gathered_raglan", "assembly.native"),
        ("mesh mapping", "fitted_sheet", "assembly.native"),
        ("弹性强度", "curtain", "assembly.native"),
        ("seam bending", "bodice", "assembly.native"),
    ],
)
def test_native_operations_reachable_across_products(library, phrase, template, key):
    result = library.search(phrase, template, "", 3, 0, "technique")
    assert result["results"][0]["id"] == key


def test_native_hints_and_existing_paths(library):
    guided = library.hints(signals=["native_placement", "native_properties"])["knowledge"]
    assert {"support.native", "assembly.native"} <= set(guided["ids"])
    directions = {
        "support.surface": ("support.native", "md_place_surface_sheet"),
        "support.elastic": ("assembly.native", "md_prepare_fold_copy"),
        "assembly.join": ("assembly.native", "md_prepare_seam_copy"),
        "volume.crease": ("assembly.native", "md_prepare_fold_copy"),
        "inspection.crossing": ("support.native", "md_check_surface_crossings"),
    }
    for name, (operation, tool) in directions.items():
        guide = library.by_id[name]
        assert operation in guide.related and tool in guide.tools
    assert set(library.by_id["assembly.raglan"].related) >= {"support.native", "assembly.native"}
    assert {"assembly.native", "support.native"}.isdisjoint(
        library.for_draft("collar", {}, [])["knowledge"]["ids"]
    )


async def test_native_knowledge_links_match_registered_tools_and_plans(tmp_path, monkeypatch):
    monkeypatch.delenv("MD_MCP_KNOWLEDGE_DIR", raising=False)
    mcp, client = create_server(ServerConfig(state_dir=tmp_path))
    client.call = Mock(side_effect=AssertionError("Knowledge lookup contacted the host"))
    client.resolve_instance = Mock(side_effect=AssertionError("Unexpected instance lookup"))

    async def call(tool, **args):
        response = await mcp.call_tool(tool, args)
        assert not response.is_error, response.content
        return response.structured_content

    try:
        methods = set()
        for tool in (
            "md_measure_support_sections",
            "md_inspect_native_project",
            "md_prepare_native_copy",
        ):
            hits = await call("md_search_knowledge", query=tool, kind="technique")
            methods.update(row["id"] for row in hits["results"])
        assert {"support.native", "assembly.native"} <= methods
        detail = await call("md_get_construction_guide", ids=["support.native", "assembly.native"])
        placement, physical = detail["guides"]
        assert {"component.raglan", "component.box", "component.trim"} <= set(placement["used_by"])
        assert "component.channel" in physical["used_by"]
        assert {"md_inspect_native_project", "md_prepare_native_copy"} <= set(physical["tools"])
        assert "md_measure_support_sections" in placement["tools"]
        registered = {t.name for t in await mcp.list_tools()}
        assert set(placement["tools"] + physical["tools"]) <= registered
        for key in ("style.gathered_raglan", "combine.boxed", "combine.fitted"):
            plan = await call("md_plan_construction", id=key)
            assert "support.native" in plan["techniques"]
            assert all(step["request"]["dry_run"] for step in plan["steps"])
            if key == "style.gathered_raglan":
                assert "assembly.native" in plan["techniques"]
                assert any("support.native" in s for s in plan["procedure_steps"])
        client.call.assert_not_called()
        client.resolve_instance.assert_not_called()
    finally:
        client.close_all()
