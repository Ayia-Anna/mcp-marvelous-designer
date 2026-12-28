"""Offline discovery, grading and staged support for optional upper components."""

from unittest.mock import Mock

import pytest

from md_mcp_server.cad.assembly import assembly_steps
from md_mcp_server.cad.blocks import generate
from md_mcp_server.cad.wardrobe import Layer, plan
from md_mcp_server.config import ServerConfig
from md_mcp_server.knowledge import Knowledge
from md_mcp_server.server import create_server


@pytest.fixture(scope="module")
def library():
    with pytest.MonkeyPatch.context() as env:
        env.delenv("MD_MCP_KNOWLEDGE_DIR", raising=False)
        return Knowledge.load()


@pytest.mark.parametrize(
    "query,template,target",
    [
        ("肩线外延", "top", "shaping.shoulder"),
        ("low sleeve cap", "sleeve", "shaping.shoulder"),
        ("腋下夹折", "bodice", "inspection.underarm"),
        ("underarm bunching", "gathered_raglan", "inspection.underarm"),
        ("罗纹下摆", "fullness_panel", "assembly.cuff"),
        ("下摆罗纹", "relaxed_top", "assembly.cuff"),
        ("hood", "hood_pair", "assembly.hood"),
        ("stretch recovery", "relaxed_top", "inspection.material"),
        ("hood lining", "dress", "assembly.hood"),
        ("袋口缝死", "trousers", "assembly.patch"),
        ("patch pocket", "slipcover", "assembly.patch"),
    ],
)
def test_method_discovery_across_templates(library, query, template, target):
    results = library.search(query, template, "", 4, 0, "technique")["results"]
    assert target in {row["id"] for row in results}


def test_shoulder_and_attachment_navigation(library):
    assert "inspection.underarm" in library.techniques["inspection.dart_fit"].related
    assert "component.arm" in library.parents["shaping.shoulder"]
    assert "combine.relaxed" in library.parents["component.arm"]
    assert "style.hooded" in library.parents["combine.relaxed"]
    for template in ("top", "bodice"):
        hints = library.for_draft(template, {"underarm_rounding": 0.5}, [])
        assert "inspection.underarm" in hints["knowledge"]["ids"]
    bare = library.for_draft("relaxed_top", {"hood_enabled": 0, "pocket_enabled": 0}, [])
    assert not {"assembly.patch", "assembly.hood"}.intersection(bare["knowledge"]["ids"])


@pytest.mark.parametrize("carrier", ["bodice", "dress"])
def test_add_a_separate_hood_to_a_divided_neck(carrier, library):
    args = dict(neck_partition="both")
    draft = generate(carrier, parameters=args)
    values = {key: draft["metrics_mm"][key] for key in ("front_neck", "back_neck")}
    links = [
        dict(
            support_index=1,
            support_role=host,
            support_edge="neck_" + edge,
            role=hood,
            edge="neck_" + host.lower(),
            pairing="start_to_end",
        )
        for hood, front, back in (("HoodR", "r", "l"), ("HoodL", "l", "r"))
        for host, edge in (("Front", front), ("Back", back))
    ]
    layers = [
        Layer(component=carrier, parameters=args),
        Layer(component="hood_pair", parameters=values, attachments=links),
    ]
    step = plan(layers, {}, "mm", "Addition", False)["steps"][1]
    assert step["placement"] == "manual"
    assert len(step["assembly"][0]["external_seams"]) == 4
    assert "assembly.hood" in library.for_draft("hood_pair", {}, [])["knowledge"]["ids"]
    layers[-1].parameters["back_neck"] += 50
    with pytest.raises(ValueError, match="lengths differ"):
        plan(layers, {}, "mm", "Addition", False)


@pytest.mark.parametrize("chest,waist,span,arm", [(830, 630, 345, 250), (1080, 980, 451, 360)])
def test_plan_uses_measured_body_and_counts_hem_once(library, chest, waist, span, arm):
    body = dict(
        chest=chest,
        waist=waist,
        shoulder_span=span,
        upper_arm=arm,
        neck_width=152,
        armhole_depth=226,
        bodice_length=440,
    )
    params = dict(body_extension=110, hem_height=35, hood_lining=1, pocket_enabled=1)
    result = library.construction("style.hooded", body, {"shell": params}, require_body=True)
    (step,) = result["steps"]
    assert step["request"]["body"] == body
    assert step["nominal_length_mm"] == 585
    assert step["placement"] == "manual"
    roles = [set(stage["roles"]) for stage in result["schedule"]]
    assert roles == [
        {"Front", "Back"},
        {"SleeveR", "SleeveL"},
        {"CuffR", "CuffL"},
        {"HemFront", "HemBack"},
        {"HoodR", "HoodL"},
        {"HoodLiningR", "HoodLiningL"},
        {"Pocket"},
    ]
    assert not any("pending_join_counts" in stage for stage in result["schedule"][:-1])
    assert result["schedule"][-1]["pending_join_counts"] == {"patch_pocket": 4}
    pocket = step["assembly"][-1]
    assert not pocket["connections"] and pocket["check_independent_support"] == ["Pocket"]
    with pytest.raises(ValueError, match="upper_arm"):
        library.construction("style.hooded", require_body=True)


def test_patch_needs_host_and_held_edges_cannot_accept_an_attachment():
    draft = generate("relaxed_top", parameters={"pocket_enabled": 1})
    groups = [step["roles"] for step in assembly_steps(draft)]
    with pytest.raises(ValueError, match="pocket support"):
        assembly_steps(draft, groups[-1:] + groups[:-1])
    layers = [
        Layer(component="relaxed_top", parameters={"pocket_enabled": 1}),
        Layer(
            component="fullness_panel",
            attachments=[
                dict(
                    support_index=1,
                    support_role="Pocket",
                    support_edge="bottom",
                    role="Panel",
                    edge="top",
                    pairing="start_to_end",
                )
            ],
        ),
    ]
    with pytest.raises(ValueError, match="reserved"):
        plan(layers, {}, "mm", "Trial", False)


def test_automatic_placement_and_overlap_do_not_assume_points_or_waist_height():
    layers = [Layer(component="relaxed_top"), Layer(component="bodice")]
    first, second = plan(layers, {}, "mm", "Trial", False)["steps"]
    assert not first["request"]["auto_arrange"]
    assert any("extended hem" in note for note in first["warnings"])
    assert any("chest clearance" in note for note in second["warnings"])
    assert not any("waist clearance" in note for note in second["warnings"])


async def test_mcp_style_to_live_ready_stage_previews_without_a_host(tmp_path, monkeypatch):
    monkeypatch.delenv("MD_MCP_KNOWLEDGE_DIR", raising=False)
    mcp, client = create_server(ServerConfig(state_dir=tmp_path))
    client.call = Mock(side_effect=AssertionError("Unexpected bridge call"))
    client.resolve_instance = Mock(side_effect=AssertionError("Unexpected host lookup"))

    async def call(tool, **args):
        reply = await mcp.call_tool(tool, args)
        assert not reply.is_error, reply.content
        return reply.structured_content

    try:
        for query in ("连帽衫", "卫衣", "hoodie", "hooded sweatshirt"):
            hits = await call("md_search_knowledge", query=query, kind="style", category="top")
            assert hits["results"][0]["id"] == "style.hooded"
        (guide,) = (await call("md_get_construction_guide", ids=["style.hooded"]))["guides"]
        assert {
            "assembly.hood",
            "assembly.patch",
            "inspection.underarm",
            "shaping.shoulder",
        } <= set(guide["techniques"])
        expected = {
            "plain": set(),
            "pouched": {"Pocket"},
            "lined": {"HoodL", "HoodR", "HoodLiningL", "HoodLiningR"},
            "unbanded": set(),
        }
        for name, roles in expected.items():
            example = guide["configurations"][name]["example_call"]
            choice = await call(example["tool"], **example["arguments"])
            included = {role for stage in choice["schedule"] for role in stage["roles"]}
            assert {r for r in included if r.startswith(("Hood", "Pocket"))} == roles
            assert ("HemFront" in included) == ("CuffR" in included) == (name != "unbanded")
        example = guide["example_call"]
        base = await call(example["tool"], **example["arguments"])
        base_roles = {role for stage in base["schedule"] for role in stage["roles"]}
        assert {"HoodL", "HoodR"} <= base_roles and "Pocket" not in base_roles
        base = await call(
            example["tool"], **example["arguments"], parameters={"shell": {"pocket_enabled": 1}}
        )
        request = base["steps"][0]["request"]
        assert request["dry_run"] and not request["auto_arrange"]
        for stage in base["schedule"]:
            result = await call(
                "md_build_pattern_template",
                **request,
                piece_stage=stage["piece_stage"],
                include_preview_on_dry_run=False,
            )
            draft = result["draft"]
            assert set(draft["edge_ids"]) == set(stage["roles"])
            if "HoodR" in stage["roles"]:
                assert "assembly.hood" in result["knowledge"]["ids"]
            if "Front" in stage["roles"]:
                front = draft["guide_labels"]["Front"]
            if "Pocket" not in stage["roles"]:
                assert not draft.get("pending_joins")
                continue
            assert "assembly.patch" in result["knowledge"]["ids"]
            pending = draft["pending_joins"]
            assert len(pending) == 4
            assert {j["second"]["edge"] for j in pending} == {"top", "bottom", "left", "right"}
            for join in pending:
                seam = join["seam_candidate"]
                assert front[seam["internal_a"]] == join["first"]["guide"]
                assert seam["edge_b"] == draft["edge_ids"]["Pocket"][join["second"]["edge"]]
                assert seam["pairing"] == "start_to_start"
        client.call.assert_not_called()
        client.resolve_instance.assert_not_called()
    finally:
        client.close_all()
