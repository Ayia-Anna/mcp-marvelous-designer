"""Check local shaping, support choices and the scope of generated geometry."""

import pytest

from md_mcp_server.cad.blocks import generate
from md_mcp_server.knowledge import Knowledge


@pytest.fixture(scope="module")
def library():
    with pytest.MonkeyPatch.context() as env:
        env.delenv("MD_MCP_KNOWLEDGE_DIR", raising=False)
        return Knowledge.load()


@pytest.mark.parametrize(
    "query,template,target",
    [
        ("腰头粘衬", "trousers", "shaping.seat"),
        ("waistband interfacing", "skirt", "shaping.seat"),
        ("裤脚挂鞋", "trousers", "shaping.fork"),
        ("tapered leg", "trousers", "shaping.fork"),
        ("烫迹线", "trousers", "volume.crease"),
        ("trouser crease", "trousers", "volume.crease"),
        ("裤腰褶", "trousers", "volume.triplet"),
        ("腰口打褶", "dress", "volume.triplet"),
        ("local knife pleat", "sleeve", "volume.triplet"),
        ("局部回折", "curtain", "volume.triplet"),
    ],
)
def test_find_join_and_fit_methods(library, query, template, target):
    results = library.search(query, template, "", 4, 0, "technique")["results"]
    assert target in {row["id"] for row in results}


def test_optional_folds_are_reachable_but_not_implicit_in_plain_pieces(library):
    guides = library.guides(["combine.legs", "combine.waist"])["guides"]
    for guide in guides:
        assert {"volume.triplet", "shaping.tuck", "shaping.seat"} <= set(guide["techniques"])
    assert "shaping.tuck" in library.techniques["volume.triplet"].related
    assert "volume.triplet" in library.techniques["shaping.tuck"].related
    hints = library.for_draft("trousers", {"leg_opening": 510}, [])["knowledge"]["ids"]
    assert {"shaping.fork", "shaping.seat"} <= set(hints)
    assert not {"volume.triplet", "volume.crease"}.intersection(hints)


@pytest.mark.parametrize(
    "waist,hip,rise,depth,inseam,opening",
    [(1100, 1030, 317, 219, 742, 520), (510, 685, 204, 121, 395, 295)],
)
def test_lower_block_uses_the_chosen_waist_and_one_leg_opening(
    library, waist, hip, rise, depth, inseam, opening
):
    body = dict(waist=waist, hip=hip, rise=rise, hip_depth=depth)
    params = dict(waist_ease=17, hip_ease=47, leg_length=inseam, leg_opening=opening)
    plan = library.construction("combine.legs", body, {"base": params}, require_body=True)
    assert {"support.native", "support.release", "volume.crease"} <= set(plan["techniques"])
    (stage,) = plan["schedule"]
    assert stage["manual_before_settle"]
    assert set(stage["roles"]) == {"FrontR", "FrontL", "BackR", "BackL"}
    (step,) = plan["steps"]
    request = step["request"]
    draft = generate(
        request["template"],
        body=request["body"],
        parameters=request["parameters"],
        require_body=True,
    )
    metrics = draft["metrics_mm"]
    assert metrics["finished_waist"] == waist + params["waist_ease"]
    assert metrics["finished_hip"] == hip + params["hip_ease"]
    assert metrics["leg_opening"] == opening
    assert not draft["pleat_plans"]


@pytest.mark.parametrize("direction,exposed", [("knife", "top_1"), ("knife_reverse", "top_3")])
def test_local_return_budget_and_support_segment(library, direction, exposed):
    guide = library.guides(["volume.triplet"])["guides"][0]
    args = guide["example_call"]["arguments"]
    support, extended, ease = 168, 209, 5
    depth = (extended - support - ease) / 2
    params = dict(args["parameters"], repeat_count=1, pitch=depth, pleat_type=direction)
    draft = generate(args["template"], parameters=params)
    fold = draft["pleat_plans"]["Panel"]
    plain = extended - fold["flat_width_mm"]
    assert plain > 0
    assert plain + fold["folded_width_mm"] == support + ease
    assert fold["support_edges"] == [exposed]
    edges = draft["edge_ids"]["Panel"]
    paired = {frozenset((s["edge_a"], s["edge_b"])) for s in draft["seams"]}
    assert paired == {
        frozenset((edges["top_1"], edges["top_2"])),
        frozenset((edges["top_2"], edges["top_3"])),
    }
    assert all(seam["pairing"] == "start_to_end" for seam in draft["seams"])
    assert not fold["fold_angles_applied"] and not fold["turned_seams_verified"]
