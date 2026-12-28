"""Exercise reusable diagnostics and style entry points without a running host."""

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
    "term,template,expected",
    [
        ("肩端挤尖", "top", "inspection.underarm"),
        ("armhole gaping", "bodice", "inspection.underarm"),
        ("M:N", "", "assembly.join"),
        ("青果领", "jacket", "assembly.lapel"),
        ("驳领贴平", "jacket", "assembly.lapel"),
        ("驳头解冻后贴平", "jacket", "assembly.lapel"),
        ("lapel collapse", "jacket", "assembly.lapel"),
        ("lapel roll", "jacket", "assembly.lapel"),
        ("驳根折角", "jacket", "assembly.lapel"),
        ("cut-on lapel", "jacket", "assembly.lapel"),
        ("双段串口", "jacket", "assembly.lapel"),
        ("polyline fold angle", "", "assembly.native"),
        ("双排扣位", "jacket", "assembly.closure"),
        ("button state", "top", "assembly.closure"),
        ("tie dimple", "mounted_drop", "assembly.mount"),
        ("配对内层", "bodice", "assembly.lining"),
        ("double vents", "jacket", "assembly.vent"),
        ("袖山衬", "sleeve", "assembly.reinforce"),
        ("内袖堆褶", "top", "inspection.underarm"),
        ("inner sleeve bunching", "sleeve", "inspection.underarm"),
        ("有效吃势", "sleeve", "assembly.sleeve"),
        ("sleeve ease after shrinkage", "sleeve", "assembly.sleeve"),
        ("sleeve head roll", "sleeve", "assembly.reinforce"),
        ("垫肩", "dress", "assembly.reinforce"),
        ("胸肩塑形", "jacket", "assembly.reinforce"),
        ("后中衩露底", "jacket", "assembly.vent"),
        ("overlapping vent", "skirt", "assembly.vent"),
        ("vent underlap", "sleeve", "assembly.vent"),
        ("底搭翻出", "skirt", "assembly.vent"),
        ("背部活动褶", "top", "shaping.tuck"),
        ("action pleat", "jacket", "shaping.tuck"),
        ("袋盖跨省", "bodice", "assembly.trim"),
        ("pocket flap across dart", "jacket", "assembly.trim"),
        ("back vent", "skirt", "assembly.vent"),
        ("袖衩", "top", "assembly.vent"),
        ("装饰袋唇", "bodice", "assembly.trim"),
        ("袋唇穿插", "bodice", "assembly.trim"),
        ("welt clipping", "jacket", "assembly.trim"),
        ("里布穿插", "", "assembly.sequence"),
        ("layer clone", "slipcover", "assembly.lining"),
        ("局部形态固化", "trousers", "inspection.pose"),
        ("pose transition", "sleeve", "inspection.pose"),
        ("换姿穿插", "", "inspection.crossing"),
        ("局部重排", "", "inspection.crossing"),
        ("local redrape", "", "inspection.crossing"),
        ("辅助拓扑点", "", "inspection.views"),
        ("opacity map", "", "inspection.views"),
        ("布面黑斑", "", "inspection.views"),
        ("翻领露反面", "top", "assembly.stand"),
        ("collar points curling up", "collar", "assembly.stand"),
    ],
)
def test_method_is_reachable_in_a_local_context(library, term, template, expected):
    hits = library.search(term, template, "", 5, 0, "technique")
    assert expected in {item["id"] for item in hits["results"]}
    assert library.parents[expected]


def test_style_and_combination_remain_discoverable_among_many_template_hits(library):
    rows = library.search("jacket", "", "", 6, 0)["results"]
    assert {"combine.opening", "style.jacket", "assembly.lapel"} <= {r["id"] for r in rows}
    assert library.search("shirt dress", "", "", 1, 0)["results"][0]["id"] == "style.shirt_dress"
    assert library.search("衬衫", "", "", 1, 0, "style")["results"][0]["id"] == "style.shirt"
    assert library.search("vest", "", "", 1, 0, "style")["results"][0]["id"] == "style.vest"


def test_manual_features_do_not_appear_as_generated_parts(library):
    plan = library.construction("style.jacket")
    assert {"component.vent", "component.shoulder_pad"} <= set(plan["components"])
    assert {"assembly.vent", "assembly.reinforce", "assembly.lining"} <= set(plan["techniques"])
    stages = [set(stage["roles"]) for stage in plan["schedule"]]
    assert stages[0] == {"Back", "JacketL", "JacketR"}
    assert stages[-2:] == [{"ReverL", "ReverR"}, {"NotchCollar"}]
    assert "肩垫" in plan["limit"] and "搭衩" in plan["limit"]
    assert "component.vent" in library.parents["assembly.cuff"]
    assert len(library.parents["component.vent"]) > 1
    assert "inspection.pose" in library.construction("style.trousers")["techniques"]
    assert "assembly.lining" in library.construction("style.vest")["techniques"]


def test_alternative_assemblies_expose_prerequisites(library):
    shirt = library.construction("style.shirt")
    assert "component.back_yoke" in shirt["components"]
    assert "assembly.back_yoke" in shirt["techniques"]
    assert "assembly.waistband" in library.construction("style.trousers")["techniques"]
    assert "md_prepare_fold_copy" in library.techniques["assembly.lapel"].tools
    for term in ("双排扣外套", "double-breasted jacket"):
        hits = library.search(term, "", "", 1, 0, "style")["results"]
        plan = library.construction(hits[0]["id"])
        assert hits[0]["id"] == "style.jacket"
        assert "双排搭门" in plan["limit"]


async def test_offline_guidance_can_drive_each_supported_stage(tmp_path, monkeypatch):
    monkeypatch.delenv("MD_MCP_KNOWLEDGE_DIR", raising=False)
    server, client = create_server(ServerConfig(state_dir=tmp_path))
    client.call = Mock(side_effect=AssertionError("Unexpected host call"))
    client.resolve_instance = Mock(side_effect=AssertionError("Unexpected host lookup"))
    body = dict(
        chest=1000,
        waist=900,
        hip=1060,
        hip_depth=200,
        rise=310,
        upper_arm=340,
        shoulder_span=438,
        neck_width=165,
        armhole_depth=241,
        bodice_length=482,
    )

    async def call(name, **kwargs):
        reply = await server.call_tool(name, kwargs)
        assert not reply.is_error, reply.content
        return reply.structured_content

    try:
        for term, template in (
            ("长裤", "trousers"),
            ("waistcoat", "bodice"),
            ("翻驳领外套", "jacket"),
            ("shirt", "top"),
        ):
            hits = await call("md_search_knowledge", query=term, kind="style")
            key = hits["results"][0]["id"]
            (guide,) = (await call("md_get_construction_guide", ids=[key]))["guides"]
            example = guide["example_call"]
            plan = await call(example["tool"], **example["arguments"], body=body, require_body=True)
            (step,) = plan["steps"]
            req = step["request"]
            assert req["template"] == template and req["dry_run"] and req["body"] == body
            assert plan["limit"] and plan["procedure_steps"]
            assert "auto_arrange=false" in plan["execution"]
            for stage in plan["schedule"]:
                result = await call(
                    "md_build_pattern_template",
                    **dict(req, auto_arrange=False),
                    piece_stage=stage["piece_stage"],
                    include_preview_on_dry_run=False,
                )
                assert set(result["draft"]["edge_ids"]) == set(stage["roles"])
            if key == "style.shirt":
                assert plan["schedule"][-1]["roles"] == ["FallBack", "FallFront"]
                stand = guide["configurations"]["stand_only"]["example_call"]
                other = await call(stand["tool"], **stand["arguments"])
                assert other["schedule"][-1]["roles"] == ["CollarBack", "CollarFront"]
                assert "袖衩" in plan["limit"]
        client.call.assert_not_called()
        client.resolve_instance.assert_not_called()
    finally:
        client.close_all()
