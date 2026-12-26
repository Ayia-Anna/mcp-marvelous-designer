import math
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from mcp.server.mcpserver import MCPServer
from PIL import Image

from md_mcp_server.cad import compile_garment_batch
from md_mcp_server.cad.blocks import generate
from md_mcp_server.cad.blocks.pleats import folded_mesh
from md_mcp_server.cad.wardrobe import Layer, plan
from md_mcp_server.tools import review_tools


@pytest.mark.parametrize("kind", ["knife", "knife_reverse", "box", "inverted_box", "accordion"])
def test_fold_width_and_geometry(kind):
    repeats = 5
    a = generate(
        "pleated_skirt",
        parameters={
            "pleats_per_panel": repeats,
            "pleat_depth": 23,
            "pleat_type": kind,
            "waist_finish": "gather" if kind == "accordion" else "tucks",
        },
    )
    compile_garment_batch(a)
    fold = a["pleat_plans"]["PleatsFront"]
    assert not fold["fold_angles_applied"]
    assert list(fold["suggested_angles_deg"]) == fold["guides"]
    assert set(fold["suggested_angles_deg"].values()) == {0, 360}
    if kind.startswith("knife"):
        expected = [0, 360] if kind == "knife" else [360, 0]
        assert list(fold["suggested_angles_deg"].values()) == expected * repeats
    v = folded_mesh(fold, fold["length_mm"])["vertices_mm"][::2]
    assert sum(math.dist(a, b) for a, b in zip(v, v[1:], strict=False)) == pytest.approx(
        fold["flat_width_mm"], abs=0.001
    )
    assert v[-1][0] == pytest.approx(fold["folded_width_mm"])
    if kind != "accordion":
        assert not any(s["allow_gather_pleat"] for s in a["seams"])
        assert sum(s["pattern_a"] == s["pattern_b"] for s in a["seams"]) == repeats * (
            4 if "box" in kind else 2
        )


@pytest.mark.parametrize("mode", ["side_bust", "princess", "double_ended"])
@pytest.mark.parametrize("template", ["top", "bodice"])
def test_dart_conversion(mode, template):
    a = generate(template, parameters=dict(shaping=mode, dart_intake=16, apex_above_waist=145))
    report = compile_garment_batch(a).preflight_report
    assert not report["winding_remaps"]
    assert a["metrics_mm"]["finished_waist"] == 820
    if mode == "side_bust":
        assert a["metrics_mm"]["side_intake"] != 16
        with pytest.raises(ValueError, match="apex"):
            generate(template, parameters=dict(shaping=mode, dart_intake=16))
    else:
        assert "FrontPanelR" in a["edge_ids"]
        assert ("lower" in a["edge_ids"]["BackPanelL"]) == (mode == "double_ended")


def test_closure_variants():
    a = generate("jacket", parameters={"closure": "buttons", "facing_width": 44})
    compile_garment_batch(a)
    assert "FacingL" in a["edge_ids"]
    assert "buttonhole_0" in a["guide_labels"]["JacketL"]
    with pytest.raises(ValueError, match="overlap"):
        generate("jacket", parameters={"closure": "edge_stitches"})
    b = generate("jacket", parameters={"closure": "edge_stitches", "overlap": 0})
    assert len(b["seams"]) == 17
    c = generate("top", parameters={"fall_depth": 60})
    assert "FallFront" in c["edge_ids"]
    compile_garment_batch(c)


def test_layers_are_single_requests():
    stages = plan(
        [
            Layer(component="top"),
            Layer(
                component="jacket",
                collision_layer=2,
                parameters={"chest_ease": 80},
                colors={"*": "#121415", "Back": "#151313"},
            ),
        ],
        {},
        "mm",
        "Wardrobe",
        False,
    )["steps"]
    assert stages[0]["request"]["prefix"] != stages[1]["request"]["prefix"]
    assert stages[1]["request"]["layers"]["Back"] > stages[0]["request"]["layers"]["Back"]
    assert any("clearance" in s for s in stages[1]["warnings"])
    assert any("tonal" in s for s in stages[1]["warnings"])


@pytest.mark.parametrize("case", ["pass", "blocked", "rejected", "unchanged"])
async def test_first_layer_gate(monkeypatch, case):
    m = MCPServer("clearance")
    client = Mock()
    client.resolve_instance.return_value = SimpleNamespace(instance_id="rig")

    def scene(rev, z):
        return dict(
            revision=rev,
            avatar_count=1,
            pattern_count=1,
            patterns=[
                dict(
                    name="p",
                    arrangement=dict(
                        ArrangementName="point",
                        ArrangementOffsetX="0",
                        ArrangementOffsetY="80",
                        ArrangementOffsetZ=str(z),
                    ),
                )
            ],
        )

    client.call.side_effect = [
        scene("r", 80),
        dict(revision="r", arrangement_points=["point"]),
        dict(
            revision="s",
            checkpoint=dict(source_revision="r", checkpoint_id="base", project_path_changed=False),
        ),
        dict(revision="t"),
        dict(revision="u"),
        scene("u", 80 if case == "rejected" else 100),
        dict(revision="v", readback_counts={}),
    ]

    def obs(color):
        return (
            dict(back=Image.new("RGB", (90, 90), color)),
            dict(warnings=[], views=dict(back=dict(flags=[], bounds=(10, 10, 80, 80)))),
            "eA==",
        )

    monkeypatch.setattr(
        review_tools,
        "_observe",
        Mock(
            side_effect=[
                obs("white"),
                obs("white" if case == "unchanged" else "black"),
                obs("white"),
            ]
        ),
    )
    simulation = AsyncMock()
    review_tools.register_review_tool(m, client, None, simulation)
    r = await m.call_tool(
        "md_review_drape",
        dict(
            auto_correct=True,
            expected_revision="r",
            first_layer_patterns=["other" if case == "blocked" else "p"],
            visibility=dict(
                view="back", region=[0.1, 0.1, 0.7, 0.7], rgb=[0, 0, 0], patterns=["p"]
            ),
        ),
    )
    simulation.assert_not_awaited()
    if case == "blocked":
        assert r.is_error and client.call.call_count == 2
    else:
        assert r.structured_content["action"] == (
            "clearance_adjusted" if case == "pass" else "restored"
        )
        assert client.call.call_args_list[4].args[0] == "arrangement.reset"
