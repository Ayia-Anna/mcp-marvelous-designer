from itertools import product
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from mcp.server.mcpserver import MCPServer
from PIL import Image

from md_mcp_server.cad import compile_garment_batch
from md_mcp_server.cad.arrangement import apply_anchor_offsets
from md_mcp_server.cad.blocks import BOTTOMS, TOPS, catalog, generate
from md_mcp_server.tools import review_tools
from md_mcp_server.tools.common import ok_result
from md_mcp_server.vision.visibility import VisibilityGoal, reseat_targets


@pytest.mark.parametrize(("a", "b"), list(product(TOPS, BOTTOMS)))
def test_separates(a, b):
    name = a + "+" + b
    fields = catalog(name)["templates"][name]["fields"]
    assert "waist" in fields and f"{a}.waist_ease" in fields and f"{b}.waist_ease" in fields
    d = generate(name, parameters={f"{a}.waist_ease": 100, f"{b}.waist_ease": 30})
    compile_garment_batch(d)
    for piece in [a, b]:
        block = generate(piece)
        assert block["edge_ids"].items() <= d["edge_ids"].items()
    assert len(d["seams"]) == sum(len(generate(t)["seams"]) for t in (a, b))
    if b == "pleated_skirt":
        p = d["pleat_plans"]["PleatsFront"]
        assert p["folded_width_mm"] == 395
        assert p["take_up_mm"] == p["flat_width_mm"] - 395
        assert len(p["guides"]) == 2 * p["count"]
        assert not p["fold_angles_applied"]


@pytest.mark.parametrize("name", ["skirt", "bodice", "top", "sailor_blouse"])
def test_dart_geometry(name):
    d = generate(name, unit="cm", parameters={"dart_intake": 1.7})
    compile_garment_batch(d)
    self_seams = [
        s
        for s in d["seams"]
        if s["pattern_a"] == s["pattern_b"] and "dart_l_a" in d["edge_ids"][s["pattern_a"]]
    ]
    assert len(self_seams) == 4
    assert all(s["pairing"] == "start_to_end" for s in self_seams)
    for role in {s["pattern_a"] for s in self_seams}:
        metrics = d["metrics_mm"]
        assert metrics[role + "_flat_waist"] - metrics[role + "_closed_waist"] == 34
        assert metrics[role + "_closed_waist"] * 2 == 820


@pytest.mark.parametrize(
    "options", [dict(dart_spacing=600), dict(front_dart_length=35), dict(back_dart_length=300)]
)
def test_unsafe_dart(options):
    with pytest.raises(ValueError):
        generate("skirt", parameters=dict(dart_intake=20, **options))


def test_offset_uses_live_native_values():
    points = [
        dict(
            ArrangementName="point",
            ArrangementOffsetX="-3",
            ArrangementOffsetY="30",
            ArrangementOffsetZ="25",
        )
    ]
    patterns = [dict(ref="A", arrangement=dict(arrangement_name="point"))]
    assert apply_anchor_offsets(patterns, points, {"A": [0, -3, 10]}) == {"A": [-3, 27, 35]}
    for offsets in [{"A": [0, 0, True]}, {"B": [0, 0, 0]}, {"A": [1, 2]}]:
        with pytest.raises(ValueError):
            apply_anchor_offsets(patterns, points, offsets)


def test_region_and_ambiguous_pattern():
    with pytest.raises(ValueError):
        VisibilityGoal(view="back", region=[1, 0, 0, 1], rgb=[300, 2, 3])
    with pytest.raises(ValueError):
        reseat_targets({"patterns": [dict(name="p")] * 2}, ["p"])


@pytest.mark.parametrize("mode", ["keep", "rollback", "satisfied", "stale"])
async def test_targeted_reseat(monkeypatch, mode):
    m = MCPServer("test")
    client = Mock()
    client.resolve_instance.return_value = SimpleNamespace(instance_id="test")
    panel = dict(name="Piece", arrangement={"ArrangementName": "ANCHOR"})
    client.call.side_effect = [
        dict(pattern_count=2, avatar_count=1, patterns=[panel, dict(name="Other")], revision="r"),
        dict(revision="r", arrangement_points=[panel["arrangement"]]),
        dict(
            revision="s",
            checkpoint=dict(
                checkpoint_id="backup",
                project_path_changed=True,
                source_revision="changed" if mode == "stale" else "r",
            ),
        ),
        dict(revision="t", assigned_patterns=[{}]),
        dict(revision="u", readback_counts={}),
    ]
    sim = AsyncMock(side_effect=[ok_result(dict(revision="v")), ok_result(dict(revision="w"))])
    review_tools.register_review_tool(m, client, None, sim)

    def observation(visible):
        im = Image.new("RGB", (100, 100), "white")
        if visible:
            im.paste((10, 20, 30), (40, 40, 60, 60))
        return (
            {"back": im},
            dict(
                warnings=[],
                views={
                    "back": dict(size=im.size, bounds=(0, 0, 100, 100), flags=[], area_px=10000)
                },
            ),
            "eA==",
        )

    monkeypatch.setattr(
        review_tools,
        "_observe",
        Mock(
            side_effect=[
                observation(mode == "satisfied"),
                observation(True),
                observation(mode == "keep"),
                observation(False),
            ]
        ),
    )
    r = await m.call_tool(
        "md_review_drape",
        dict(
            auto_correct=True,
            expected_revision="r",
            visibility=dict(
                view="back", region=[0.4, 0.4, 0.6, 0.6], rgb=[10, 20, 30], patterns=["Piece"]
            ),
        ),
    )
    if mode in {"satisfied", "stale"}:
        assert bool(r.is_error) == (mode == "stale")
        sim.assert_not_awaited()
        assert all(c.args[0] != "arrangement.set" for c in client.call.call_args_list)
        return
    assert r.structured_content["action"] == ("kept_reseat" if mode == "keep" else "restored")
    assert all(not c.kwargs["create_checkpoint"] for c in sim.await_args_list)
    assert client.call.call_args_list[3].args[1]["assignments"] == [
        dict(pattern_name="Piece", arrangement_name="ANCHOR")
    ]


@pytest.mark.parametrize("name", ["sailor_blouse", "sailor_blouse+trousers"])
def test_sailor_inset(name):
    prefix = "sailor_blouse." if "+" in name else ""
    d = generate(name, parameters={prefix + "sailor_inset": 1, prefix + "dart_intake": 15})
    compile_garment_batch(d)
    assert "SailorV" in d["edge_ids"] and "SailorR" not in d["edge_ids"]
    assert not d["outer_groups"]
    for seam in d["seams"]:
        if seam["pattern_b"] in {"SailorV", "SailorBib"}:
            assert seam["pairing"] == "start_to_end"


@pytest.mark.parametrize(
    "name, role",
    [("bodice", "Back"), ("top", "SleeveL"), ("collar", "CollarFront"), ("skirt", "SkirtBack")],
)
def test_fabric_override_resolves_by_role(name, role, tmp_path):
    from md_mcp_server.tools.template_tools import _bind_presets

    d = generate(name, prefix="Unit")
    d["fabrics"] = _bind_presets(d["patterns"], {"*": "Base.zfab", role: "Contrast.zfab"})
    fabrics = {item["ref"]: item["builtin_name"] for item in d["fabrics"]}
    for filename in fabrics.values():
        (tmp_path / filename).touch()
    assert role in d["edge_ids"]
    for piece in d["patterns"]:
        expected = "Contrast.zfab" if piece["ref"] == role else "Base.zfab"
        assert fabrics[piece["fabric_ref"]] == expected
    compile_garment_batch(d, read_only_asset_roots=[str(tmp_path)])
