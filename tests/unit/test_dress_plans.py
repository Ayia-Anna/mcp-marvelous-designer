"""Offline tests of measured inter-block arcs, staging and manual dress operations."""

from unittest.mock import Mock

import pytest

from md_mcp_server.cad.blocks import generate
from md_mcp_server.cad.wardrobe import measure_edge
from md_mcp_server.config import ServerConfig
from md_mcp_server.knowledge import Knowledge
from md_mcp_server.knowledge.structure import Combination, resolve
from md_mcp_server.server import create_server


@pytest.fixture(scope="module")
def library():
    with pytest.MonkeyPatch.context() as env:
        env.delenv("MD_MCP_KNOWLEDGE_DIR", raising=False)
        return Knowledge.load()


@pytest.mark.parametrize(
    "key,term,collar_seams",
    [
        ("combine.split_collar", "分片小翻领", 4),
        ("combine.continuous_collar", "continuous turnover collar", 3),
    ],
)
async def test_find_plan_and_preview_collar(tmp_path, monkeypatch, key, term, collar_seams):
    monkeypatch.delenv("MD_MCP_KNOWLEDGE_DIR", raising=False)
    mcp, client = create_server(ServerConfig(state_dir=tmp_path))
    client.call = Mock(side_effect=AssertionError("Offline plan tried to use a host"))

    async def call(tool, **arguments):
        response = await mcp.call_tool(tool, arguments)
        assert not response.is_error, response.content
        return response.structured_content

    try:
        hits = await call("md_search_knowledge", kind="combination", query=term)
        assert hits["results"][0]["id"] == key
        guide = (await call("md_get_construction_guide", ids=[key]))["guides"][0]
        assert "component.turnover" in guide["components"]
        assert "assembly.turnover" in guide["techniques"]
        example = guide["example_call"]
        result = await call(example["tool"], **example["arguments"])
        assert result["dry_run"] and result["combination"] == guide["id"] == key
        face, lining = [s for s in result["schedule"] if s["block"] == "collar"]
        assert len(face["external_seams"]) == collar_seams
        assert not lining["external_seams"]
        assert all(x.endswith("Facing") for x in lining["roles"])
        assert face["manual_before_settle"] and lining["manual_before_settle"]
        for stage in (face, lining):
            request = result["steps"][stage["wear_index"] - 1]["request"]
            assert request["dry_run"] and not request["auto_arrange"]
            preview = await call(
                "md_build_pattern_template",
                **request,
                piece_stage=stage["piece_stage"],
                include_preview_on_dry_run=False,
            )
            assert set(preview["draft"]["edge_ids"]) == set(stage["roles"])
        client.call.assert_not_called()
    finally:
        client.close_all()


@pytest.mark.parametrize(
    "body",
    [
        dict(
            waist=846,
            chest=1020,
            neck_width=178,
            shoulder_span=422,
            armhole_depth=238,
            bodice_length=470,
            upper_arm=320,
        ),
        dict(
            waist=650,
            chest=846,
            neck_width=148,
            shoulder_span=344,
            armhole_depth=191,
            bodice_length=389,
            upper_arm=236,
        ),
    ],
)
def test_derived_lengths_track_body_and_current_block_overrides(library, body):
    for key in ("style.waisted", "style.shirt_dress"):
        plan = library.construction(
            key,
            body=body,
            parameters={"shell": {"waist_ease": 62, "back_neck_depth": 37}},
            require_body=True,
        )
        requests = {s["block"]: s["request"]["parameters"] for s in plan["steps"]}
        shell = generate("bodice", body=body, parameters=requests["shell"])
        metrics = shell["metrics_mm"]
        net = body["waist"] + 62
        assert not plan["defaulted_bindings"]
        assert "collar" not in requests
        assert all(not join["gather"] for join in plan["joins"])
        for join in plan["joins"]:
            assert join["support_mm"] == pytest.approx(join["attach_mm"], abs=0.5)
        if key == "style.waisted":
            assert requests["sleeves"]["armhole"] == metrics["armhole"]
            assert requests["skirt"]["waist_ease"] == 62
            assert requests["skirt"]["sweep"] == 0.5
            assert set(requests) == {"shell", "sleeves", "skirt"}
        else:
            assert set(requests) == {"shell", "back", "front_r", "front_l"}
            parts = ("back", "front_r", "front_l")
            assert sum(requests[k]["support_length"] for k in parts) == net
            assert all(requests[k]["fullness"] > 1 for k in parts)
            stages = [s for s in plan["schedule"] if s["block"] in parts]
            assert [s["settle_after_review"] for s in stages] == [False, False, True]
            assert all(s["manual_before_settle"] for s in stages)
            # Side seams only. Local tucks must be placed before sewing the net waist.
            assert [len(s["external_seams"]) for s in stages] == [0, 1, 1]
            assert "shaping.tuck" in plan["techniques"]

    def preview(key):
        plan = library.construction(
            key,
            body=body,
            parameters={"shell": {"waist_ease": 62, "back_neck_depth": 37}},
            require_body=True,
        )
        requests = {s["block"]: s["request"]["parameters"] for s in plan["steps"]}
        shell = generate("bodice", body=body, parameters=requests["shell"])
        return requests, shell["metrics_mm"]

    for key in ("combine.split_collar", "combine.continuous_collar"):
        req, measured = preview(key)
        assert set(req) == {"shell", "collar"}
        for edge in ("front_neck", "back_neck"):
            assert req["collar"][edge] == measured[edge]
    req, measured = preview("combine.back_facing")
    assert req["facing"]["back_neck"] == measured["back_neck"]
    assert req["facing"]["back_neck_depth"] == 37
    req, measured = preview("combine.waist_trim")
    assert req["waist_trim"]["support_length"] == measured["finished_waist"] == body["waist"] + 62
    req, measured = preview("combine.cap_tucks")
    for arc in ("front_armhole", "back_armhole"):
        assert req["sleeves"][arc] > measured[arc]


@pytest.mark.parametrize(
    "key,term", [("style.waisted", "半圆摆"), ("style.shirt_dress", "shirt dress")]
)
def test_waist_plans_do_not_bundle_finishes(library, key, term):
    hits = library.search(term, "", "", 1, 0, "style", "dress")
    assert hits["results"][0]["id"] == key
    plan = library.construction(key)
    assert all(step["request"]["dry_run"] for step in plan["steps"])
    assert not {"collar", "cuff_l", "cuff_r", "facing", "waist_trim"} & {
        s["block"] for s in plan["schedule"]
    }


def test_derived_parameter_override_must_still_fit(library):
    data = library.construction("combine.cuff_pair", parameters={"sleeves": {"cuff": 310}})
    requests = {s["block"]: s["request"]["parameters"] for s in data["steps"]}
    assert set(requests) == {"sleeves", "cuff_l", "cuff_r"}
    for cuff in ("cuff_l", "cuff_r"):
        assert requests[cuff]["support_length"] == 310
    with pytest.raises(ValueError, match="Unmatched join"):
        library.construction("combine.split_collar", parameters={"collar": {"front_neck": 500}})


@pytest.mark.parametrize("difference", [-33, 0, 26])
def test_front_back_balance_and_dart_distribution_drive_each_half_of_the_cap(library, difference):
    plan = library.construction(
        "combine.arc_waist",
        parameters={
            "shell": dict(
                front_back_balance=difference,
                front_dart_intake=24,
                back_dart_intake=12,
                shaping="side_bust",
                transfer_ratio=0.42,
                apex_above_waist=154,
                back_shoulder_intake=6,
            )
        },
    )
    joins = [j for j in plan["joins"] if ".cap_" in j["attach"]]
    assert len(joins) == 4 and all(not j["gather"] for j in joins)
    assert abs(joins[0]["support_mm"] - joins[1]["support_mm"]) > 1
    for join in joins:
        assert join["support_mm"] == pytest.approx(join["attach_mm"], abs=0.002)
    if difference:
        # These halves cannot be sewn as two copies of the mean arc.
        assert abs(joins[0]["support_mm"] - joins[1]["support_mm"]) > 15


def test_separate_cap_arcs_keep_underarm_seams_equal_and_scale_with_input_units():
    draft = generate("sleeve", unit="cm", parameters=dict(front_armhole=22.7, back_armhole=19.3))
    assert draft["dimensions_mm"]["armhole"] == 420
    for sleeve in ("SleeveL", "SleeveR"):
        for edge, length in (("cap_front", 227), ("cap_back", 193)):
            assert measure_edge(draft, sleeve, edge)[2] == pytest.approx(length, abs=0.001)
        assert measure_edge(draft, sleeve, "side_front")[2] == pytest.approx(
            measure_edge(draft, sleeve, "side_back")[2]
        )
    old = generate("sleeve", parameters={"armhole": 420})
    assert old["metrics_mm"]["cap_front"] == old["metrics_mm"]["cap_back"] == 210


@pytest.mark.parametrize(
    "params",
    [
        dict(front_armhole=225),
        dict(front_armhole=225, back_armhole=190, armhole=465),
        dict(front_armhole=372, back_armhole=48),
        dict(front_armhole=1200, back_armhole=950),
    ],
)
def test_inconsistent_or_unreachable_sleeve_arcs_do_not_revert_to_a_symmetric_cap(params):
    with pytest.raises(ValueError, match="armhole"):
        generate("sleeve", parameters=params)


def test_measured_bindings_require_an_existing_earlier_block(library):
    for rule, error in [
        (dict(from_block="skirt", measurement="waist"), "earlier block"),
        (dict(from_block="shell", measurement="unused"), "Unknown draft measurement"),
    ]:
        raw = library.by_id["combine.arc_waist"].model_dump()
        raw["dimensions"]["sleeves.armhole"] = rule
        with pytest.raises(ValueError, match=error):
            resolve(Combination.model_validate(raw), library.by_id, {}, {}, "Draft", False)
