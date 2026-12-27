"""Pending channel stitches must survive piece staging without reserving unrelated edges."""

from collections import Counter
from copy import deepcopy

import pytest

from md_mcp_server.cad import compile_garment_batch
from md_mcp_server.cad.assembly import assembly_steps, select_stage
from md_mcp_server.cad.blocks import generate
from md_mcp_server.cad.wardrobe import Layer, plan

RING = {"Front", "Back", "SleeveL", "SleeveR"}
STRIPS = {r + "Opening" for r in RING} | {"FrontBelt", "BackBelt", "FrontJoin", "BackJoin"}


@pytest.mark.parametrize("casings", [0, 1])
@pytest.mark.parametrize("turn", [0, 10])
def test_ring_before_strips_and_pending_only_on_ready_pieces(casings, turn):
    d = generate(
        "gathered_raglan", prefix="Ring", parameters=dict(casings=casings, turn_depth=turn)
    )
    stages = assembly_steps(d)
    assert [set(g["roles"]) for g in stages] == ([RING, STRIPS] if casings else [RING])
    assert len(d["seams"]) == 8 + 8 * casings
    collected = []
    for i, stage in enumerate(stages, 1):
        piece = deepcopy(d)
        select_stage(piece, None, i)
        compile_garment_batch(piece)
        channels = piece["channel_plan"]
        assert not channels["internal_seams_applied"] and not channels["elastic_applied"]
        assert channels["rows"] == (d["channel_plan"]["rows"] if i == 1 else [])
        expected = {"turnback": 2} if turn else {}
        if i == 2:
            expected = {"casing": 16}
            assert set(piece["required_pieces"]) == {"Ring_" + role for role in RING}
        assert Counter(j["kind"] for j in channels["pending_joins"]) == expected
        assert (
            channels["pending_joins"]
            == piece.get("pending_joins", [])
            == stage.get("pending_joins", [])
        )
        collected.extend(channels["pending_joins"])
    assert len(collected) == len(d["channel_plan"]["pending_joins"])
    assert all(j in collected for j in d["channel_plan"]["pending_joins"])
    for join in collected:
        seam = join["seam_candidate"]
        assert seam["pairing"] == join["pairing"]
        assert "shared_support" not in seam
        for ref, side in (("first", "a"), ("second", "b")):
            end = join[ref]
            role = end["role"]
            assert seam["pattern_" + side] == "Ring_" + role
            if "guide" in end:
                assert seam["edge_" + side] == 0
                assert d["guide_labels"][role][seam["internal_" + side]] == end["guide"]
            else:
                assert "internal_" + side not in seam
                assert seam["edge_" + side] == d["edge_ids"][role][end["edge"]]


def test_strip_order_requires_a_fitted_host_even_in_custom_groups():
    d = generate("gathered_raglan", parameters={"casings": 1})
    for groups in ([sorted(STRIPS), sorted(RING)], [sorted(STRIPS | RING)]):
        with pytest.raises(ValueError, match="casing"):
            assembly_steps(d, groups)
    opening = {name for name in STRIPS if name.endswith("Opening")}
    groups = [sorted(RING), sorted(opening), sorted(STRIPS - opening)]
    select_stage(d, groups, 2)
    assert len(d["pending_joins"]) == 2 * len(opening)
    assert {j["second"]["role"] for j in d["channel_plan"]["pending_joins"]} == opening


def test_folded_hem_is_staged_with_the_panel_and_blocks_another_attachment():
    params = dict(top_band=16, hem_turn=15)
    d = generate("fullness_panel", parameters=params, prefix="Skirt")
    support = deepcopy(d)
    select_stage(support, None, 1)
    assert not support["channel_plan"]["pending_joins"] and "pending_joins" not in support
    select_stage(d, None, 2)
    (join,) = d["pending_joins"]
    assert join["seam_candidate"] == dict(
        pairing="start_to_start",
        pattern_a="Skirt_Panel",
        pattern_b="Skirt_Panel",
        edge_a=d["edge_ids"]["Panel"]["bottom"],
        edge_b=0,
        internal_b=d["guide_labels"]["Panel"].index("turnback"),
    )
    with pytest.raises(ValueError, match="reserved"):
        _plan(Layer(component="fullness_panel", parameters=params), _panel("Panel", "bottom", 400))


def _plan(*layers):
    return plan(list(layers), {}, "mm", "Sample", False)["steps"]


def _panel(role, label, width):
    return Layer(
        component="fullness_panel",
        parameters={"support_length": width},
        attachments=[
            dict(
                support_index=1,
                support_role=role,
                support_edge=label,
                role="Panel",
                edge="top",
                pairing="start_to_end",
            )
        ],
    )


@pytest.mark.parametrize(
    "role,label",
    [
        ("FrontJoin", "bottom"),
        ("BackJoin", "top"),
        ("SleeveLOpening", "bottom"),
        ("FrontBelt", "top"),
        ("SleeveR", "cuff_edge"),
    ],
)
def test_reserve_each_casing_edge_including_the_strip_on_a_shared_join(role, label):
    with pytest.raises(ValueError, match="reserved"):
        _plan(
            Layer(component="gathered_raglan", parameters={"casings": 1}), _panel(role, label, 400)
        )


def test_shared_waist_can_take_exactly_one_external_panel_per_face():
    host = Layer(component="gathered_raglan", parameters={"casings": 1})
    width = generate(host.component, parameters=host.parameters)["metrics_mm"]["flat_half_waist"]
    front = _panel("Front", "waist", width)
    back = _panel("Back", "waist", width)
    ring, a, b = _plan(host, front, back)
    assert ring["placement"] == "manual"
    assert sum(j["shared_support"] for j in ring["assembly"][1]["pending_joins"]) == 2
    for step, role in ((a, "Front"), (b, "Back")):
        (seam,) = step["assembly"][0]["external_seams"]
        assert seam["pattern_a"] == "Sample_1_" + role
    with pytest.raises(ValueError, match="already sewn"):
        _plan(host, front, back, front)
