"""Measure serial spans and parallel channels through the offline construction API."""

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


def test_channel_navigation_is_independent_of_garment(library):
    for query, template in (
        ("多道松紧", "sleeve"),
        ("elastic casing", "curtain"),
        ("平行弹性线", "fitted_sheet"),
        ("elastic channel", "fullness_panel"),
    ):
        hits = library.search(query, template, "", 4, 0, "technique")
        assert hits["results"][0]["id"] == "support.channel"
    assert "component.channel" in library.parents["support.channel"]
    assert "combine.gathered_waist" in library.parents["component.channel"]
    assert "style.gathered_raglan" in library.parents["combine.gathered_waist"]
    assert "support.channel" in library.by_id["support.elastic"].related
    assert (
        "assembly.cuff"
        in library.for_draft("fullness_panel", {"hem_turn": 15}, [])["knowledge"]["ids"]
    )


@pytest.mark.parametrize(
    "chest,waist,arm,ratio",
    [(830, 660, 250, 1.35), (1050, 960, 352, 1.65)],
)
def test_each_panel_uses_the_actual_flat_seam_once(library, chest, waist, arm, ratio):
    body = dict(chest=chest, waist=waist, upper_arm=arm, armhole_depth=205, bodice_length=414)
    shell = dict(body_fullness=ratio, chest_ease=74, waist_ease=46, turn_depth=0)
    plan = library.construction(
        "combine.gathered_waist",
        body=body,
        parameters={"shell": shell, "front": {"fullness": 1}, "back": {"fullness": 1.4}},
        require_body=True,
    )
    flat = (chest + 74) * ratio / 2
    top, front, back = plan["schedule"]
    assert set(top["roles"]) == {"Front", "Back", "SleeveL", "SleeveR"}
    assert not top.get("pending_join_counts")
    assert not front["settle_after_review"] and back["settle_after_review"]
    assert len(front["external_seams"]) == 1 and len(back["external_seams"]) == 3
    assert not plan["defaulted_bindings"]
    assert all(step["request"]["body"] == body for step in plan["steps"])
    for step in plan["steps"][1:]:
        assert step["request"]["parameters"]["support_length"] == pytest.approx(flat)
    joins = {join["support"]: join for join in plan["joins"]}
    assert len(joins) == len(plan["joins"]) == 4
    for face, fullness in (("Front", 1), ("Back", 1.4)):
        join = joins[f"shell.{face}.waist"]
        assert join["attach"] == f"{face.lower()}.Panel.top"
        assert join["support_mm"] == pytest.approx(flat)
        assert join["attach_mm"] == pytest.approx(flat * fullness)
        assert join["gather"] is (fullness > 1)
    assert joins["front.Panel.left"]["attach"] == "back.Panel.right"
    assert joins["front.Panel.right"]["attach"] == "back.Panel.left"


def test_inconsistent_joins_and_missing_measurements_are_not_silently_corrected(library):
    with pytest.raises(ValueError, match="support length"):
        library.construction("style.gathered_raglan", parameters={"front": {"support_length": 900}})
    with pytest.raises(ValueError, match="Unmatched join"):
        library.construction("style.gathered_raglan", parameters={"back": {"length": 300}})
    with pytest.raises(ValueError, match="upper_arm"):
        library.construction("style.gathered_raglan", require_body=True)


async def test_preview_and_plan_segmented_opening_without_host(tmp_path, monkeypatch):
    monkeypatch.delenv("MD_MCP_KNOWLEDGE_DIR", raising=False)
    mcp, client = create_server(ServerConfig(state_dir=tmp_path))
    client.call = Mock(side_effect=AssertionError("Offline plan tried to use a host"))
    client.resolve_instance = Mock(side_effect=AssertionError("Unexpected host lookup"))

    async def call(tool, **arguments):
        response = await mcp.call_tool(tool, arguments)
        assert not response.is_error, response.content
        return response.structured_content

    try:
        for query in ("抽褶插肩连衣裙", "peasant dress", "gathered raglan dress"):
            hits = await call("md_search_knowledge", query=query, kind="style", category="dress")
            assert hits["results"][0]["id"] == "style.gathered_raglan"
        (guide,) = (await call("md_get_construction_guide", ids=["style.gathered_raglan"]))[
            "guides"
        ]
        assert {"assembly.raglan", "support.channel", "support.elastic"} <= set(guide["techniques"])
        options = guide["configurations"]
        for name in ("cased", "short", "turned"):
            spec = options[name]["example_call"]
            plan = await call(spec["tool"], **spec["arguments"])
            main = None
            for stage in plan["schedule"]:
                request = plan["steps"][stage["wear_index"] - 1]["request"]
                assert request["dry_run"] and not request["auto_arrange"]
                part = await call(
                    "md_build_pattern_template",
                    **request,
                    piece_stage=stage["piece_stage"],
                    include_preview_on_dry_run=False,
                )
                draft = part["draft"]
                assert set(draft["edge_ids"]) == set(stage["roles"])
                if stage["block"] == "shell":
                    assert "support.channel" in part["knowledge"]["ids"]
                    if stage["piece_stage"] == 1:
                        main = draft["channel_plan"]
                    else:
                        assert name == "cased" and stage["manual_before_settle"]
                        assert stage["pending_join_counts"] == {"casing": 16}
                        assert not stage["external_seams"]
                        pending = draft["channel_plan"]["pending_joins"]
                        shared = [p["first"] for p in pending if p.get("shared_support")]
                        assert {(j["role"], j["edge"]) for j in shared} == {
                            ("Front", "waist"),
                            ("Back", "waist"),
                        }
                        assert all(j["seam_candidate"] for j in pending)
                elif name == "turned":
                    assert stage["pending_join_counts"] == {"turnback": 1}
                    assert "optional_surface_cut" not in stage
                    assert "assembly.cuff" in part["knowledge"]["ids"]
            assert main and not main["elastic_applied"] and not main["internal_seams_applied"]
            rows = {
                (x["role"], x["guide"]): x["cut_length_mm"] for x in main["rows"] if "guide" in x
            }
            segments = [
                dict(
                    name=role,
                    cut_length_mm=rows[role, "opening_upper"],
                    parallel_cut_lengths_mm={"lower": rows[role, "opening_lower"]},
                )
                for role in ("Front", "SleeveL", "Back", "SleeveR")
            ]
            total = sum(s["cut_length_mm"] for s in segments)
            channel = await call(
                "md_plan_elastic_channel", segments=segments, target_total_mm=total * 0.7
            )
            assert "support.channel" in channel["knowledge"]["ids"]
            assert channel["cut_total_mm"] == pytest.approx(total)
            for span in channel["segments"]:
                (lower,) = span["parallel"]
                assert lower["target_length_mm"] == span["target_length_mm"]
                assert lower["ratio"] < span["ratio"]
        client.call.assert_not_called()
        client.resolve_instance.assert_not_called()
    finally:
        client.close_all()
