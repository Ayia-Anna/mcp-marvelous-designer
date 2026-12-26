from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from mcp.server.mcpserver import MCPServer
from PIL import Image, ImageDraw

from md_mcp_server.cad.arrangement import plan_arrangement
from md_mcp_server.cad.blocks import generate
from md_mcp_server.protocol import BridgeRPCError
from md_mcp_server.tools import review_tools
from md_mcp_server.tools.common import ok_result
from md_mcp_server.vision.drape import assess, compare, inspect_frame, settling_improved


def test_sparse_indices_do_not_determine_sides():
    points = [
        dict(ArrangementIndex=i, ArrangementName=n)
        for i, n in [
            (71, "Leg_Front_L"),
            (28, "Leg_Front_R"),
            (92, "Leg_Back_L"),
            (45, "Leg_Back_R"),
        ]
    ]
    assert plan_arrangement(generate("trousers"), points, 1)["assignments"] == dict(
        FrontR="Leg_Front_L", FrontL="Leg_Front_R", BackL="Leg_Back_L", BackR="Leg_Back_R"
    )


def test_alternative_levels_never_cross_sides_or_replace_overrides():
    draft = generate("sleeve", arrangement_points={"SleeveL": "Arm_Outside_1_R"})
    points = [
        "Arm_Outside_1_L",
        "Arm_Outside_3_L",
        "Arm_Outside_3_L",
        "Arm_Outside_1_R",
        "Arm_Outside_2_R",
        "Arm_Outside_5_L",
        "Arm_Inside_2_L",
    ]
    plan = plan_arrangement(draft, points, 1)
    assert plan["assignments"]["SleeveR"] == "Arm_Outside_1_L"
    assert plan["alternative_points"] == {"SleeveR": ["Arm_Outside_5_L"]}


def test_custom_rig_and_override():
    d = generate("top", arrangement_points={"CollarBack": "P-904"})
    p = plan_arrangement(
        d,
        [
            "P-904",
            {"Name": "TorsoFrontCentre2"},
            {"name": "REAR TRUNK"},
            "手臂外侧左",
            "Arm.Right.Outer",
            "颈前",
        ],
        1,
    )
    assert p["assignments"] == dict(
        Front="TorsoFrontCentre2",
        Back="REAR TRUNK",
        SleeveR="手臂外侧左",
        SleeveL="Arm.Right.Outer",
        CollarBack="P-904",
        CollarFront="颈前",
    )
    assert p["sources"]["CollarBack"] == "explicit"


@pytest.mark.parametrize("count", [0, 1, 2])
def test_ambiguous_or_unsupported(count):
    p = plan_arrangement(
        generate("sleeve"),
        ["arm left", "arm L", "Arm_Outside_1_L", "Arm_Outside_1_L", "arm wrong right"],
        count,
    )
    assert not p["assignments"]
    assert p["unresolved"]["SleeveR"] == ("ambiguous" if count == 1 else "expected_one_avatar")


def frames(width=40):
    output = {}
    for i, name in enumerate(["front", "right", "back", "left"]):
        img = Image.new("RGB", (160, 160), "black")
        ImageDraw.Draw(img).rectangle((50, 20, 50 + width + i, 130), fill="white")
        output[name] = img
    return output


def test_detection_and_unsafe_view():
    a, b = frames(), frames(71)
    assert not assess(a)["warnings"]
    assert "framing_or_silhouette_shift" in compare(a, b, assess(a), assess(b))["risks"]
    im = a["back"]
    ImageDraw.Draw(im).rectangle((120, 50, 140, 72), fill="red")
    assert inspect_frame(im)["extra_components"] == 1
    ImageDraw.Draw(im).rectangle((60, 0, 70, 25), fill="red")
    assert "possible_clipping" in inspect_frame(im)["flags"]
    assert "missing_or_duplicate_views" in assess(dict.fromkeys(a, im))["warnings"]
    assert inspect_frame(Image.new("RGB", (80, 80)))["flags"]


def test_reject_single_regression():
    assert not settling_improved(
        dict(motion=dict.fromkeys("abcd", 0.08), risks=[]),
        dict(motion=dict(a=0.01, b=0.01, c=0.01, d=0.15), risks=[]),
    )


@pytest.mark.parametrize(
    "case", ["inspect", "stale", "skip", "accept", "reject", "camera", "concurrent", "timeout"]
)
async def test_review_transaction(case, monkeypatch):
    m = MCPServer("review")
    client = Mock()
    client.resolve_instance.return_value = SimpleNamespace(instance_id="rig")
    client.call.side_effect = [
        dict(revision="A", pattern_count=2, avatar_count=1),
        dict(revision="D", readback_counts={"patterns": 2}),
    ]
    sim = AsyncMock(
        side_effect=[
            ok_result(dict(revision="B", checkpoint_id="saved")),
            review_tools.error_result(BridgeRPCError("OUTCOME_UNKNOWN", "timeout"))
            if case == "timeout"
            else ok_result(dict(revision="C")),
        ]
    )
    review_tools.register_review_tool(m, client, None, sim)

    def observation(width):
        f = frames(width)
        return f, assess(f), "eA=="

    observations = [
        observation(40),
        observation(44),
        observation(45 if case == "accept" else 48),
        observation(40),
    ]
    if case == "skip":
        observations[0][1]["warnings"].append("possible_clipping")
    if case == "camera":
        observations[1] = OSError("capture")
        observations[2] = observation(40)
    if case == "concurrent":
        observations[1] = BridgeRPCError("STALE_TARGET", "changed")
    monkeypatch.setattr(review_tools, "_observe", Mock(side_effect=observations))
    result = await m.call_tool(
        "md_review_drape",
        dict(
            auto_correct=case != "inspect",
            expected_revision="X" if case == "stale" else "A",
            confirmed_placements={"Checked": "manual"} if case == "accept" else None,
        ),
    )
    if case in ("inspect", "stale", "skip"):
        sim.assert_not_awaited()
    if case in ("concurrent", "timeout", "stale"):
        assert result.is_error
        assert client.call.call_count == 1
        return
    assert not result.is_error
    data = result.structured_content
    if case in ("reject", "camera"):
        assert data["action"] == "restored" and data["revision"] == "D"
        method, params = client.call.call_args.args
        assert method == "checkpoint.restore" and params["checkpoint_id"] == "saved"
        assert params["expected_revision"] == ("C" if case == "reject" else "B")
    else:
        assert client.call.call_count == 1
        assert (
            data["action"]
            == dict(inspect="inspected", skip="skipped_unsafe", accept="kept_settling")[case]
        )
    if case == "accept":
        assert all(
            c.kwargs["confirmed_placements"] == {"Checked": "manual"} for c in sim.await_args_list
        )
    if sim.await_count == 2:
        assert [c.kwargs["create_checkpoint"] for c in sim.await_args_list] == [True, False]


@pytest.mark.parametrize("case", ["multi", "unknown", "stale", "home", "override"])
async def test_no_unplanned_write(case):
    from md_mcp_server.tools.template_tools import register_template_tools

    m = MCPServer("placements")
    client = Mock()
    client.resolve_instance.return_value = SimpleNamespace(instance_id="x")
    client.call.side_effect = [
        dict(revision="a", avatar_count=2 if case == "multi" else 1),
        dict(revision="b" if case == "stale" else "a", arrangement_points=["ARM_Left_Upper", "N7"]),
    ]
    batch = Mock(return_value=ok_result(dict(revision="b")))
    register_template_tools(m, batch, client)
    r = await m.call_tool(
        "md_build_pattern_template",
        dict(
            template="cushion" if case == "home" else "sleeve",
            auto_arrange=True,
            dry_run=False,
            expected_revision="a",
            arrangement_points={"SleeveL": "N7"} if case == "override" else None,
        ),
    )
    if case == "override":
        assert not r.is_error
        assert r.structured_content["draft"]["requested_arrangements"] == {
            "SleeveR": "ARM_Left_Upper",
            "SleeveL": "N7",
        }
        assert batch.call_args.kwargs["instance_id"] == "x"
    else:
        assert r.is_error
        batch.assert_not_called()


def test_shared_trim_needs_confirmation():
    points = ["Leg_Skirt_Front", "Leg_Skirt_Back"]
    plan = plan_arrangement(generate("circle_skirt"), points, 1)
    assert len(plan["require_explicit_roles"]) == 4
    confirmed = generate("circle_skirt", arrangement_points=plan["assignments"])
    assert not plan_arrangement(confirmed, points, 1)["require_explicit_roles"]
