"""Check that guidance describes the actual joins and optional pieces."""

import pytest

from md_mcp_server.cad.blocks import generate
from md_mcp_server.knowledge import Knowledge


@pytest.fixture(scope="module")
def library():
    with pytest.MonkeyPatch.context() as env:
        env.delenv("MD_MCP_KNOWLEDGE_DIR", raising=False)
        return Knowledge.load()


@pytest.mark.parametrize(
    "query,template,expected",
    [
        ("后过肩", "bodice", "component.back_yoke"),
        ("shirt yoke", "top", "component.back_yoke"),
        ("后背工字褶", "dress", "assembly.back_yoke"),
        ("back box pleat", "top", "assembly.back_yoke"),
        ("跨片袖窿", "sleeve", "assembly.sleeve"),
        ("split armhole", "top", "assembly.sleeve"),
        ("领座上口", "collar", "assembly.stand"),
        ("collar leaf", "top", "component.stand"),
        ("另裁门襟", "top", "component.placket"),
        ("shirt placket", "bodice", "component.placket"),
        ("衩条接克夫", "sleeve", "assembly.cuff"),
        ("cuff overlap", "top", "assembly.cuff"),
        ("腰头搭量", "skirt", "assembly.waistband"),
        ("belt loop", "trousers", "assembly.waistband"),
        ("fly facing", "trousers", "assembly.waistband"),
        ("裤脚前后差", "trousers", "shaping.fork"),
        ("大腿鼓包", "trousers", "shaping.fork"),
        ("baggy thighs", "trousers", "shaping.fork"),
        ("trouser break", "trousers", "shaping.fork"),
        ("后裤线", "trousers", "volume.crease"),
        ("rear trouser crease", "trousers", "volume.crease"),
    ],
)
def test_find_piece_or_method(library, query, template, expected):
    kind = "component" if expected.startswith("component.") else "technique"
    hits = library.search(query, template, "", 3, 0, kind)["results"]
    assert expected in {row["id"] for row in hits}


def test_optional_pieces_link_to_their_joins_without_changing_plain_drafts(library):
    yoke, arm, seat = library.guides(["component.back_yoke", "assembly.sleeve", "shaping.seat"])[
        "guides"
    ]
    assert {"assembly.back_yoke", "assembly.sleeve", "assembly.stand", "volume.triplet"} <= set(
        yoke["techniques"]
    )
    assert "assembly.back_yoke" in arm["related"]
    assert "assembly.waistband" in seat["related"]
    assert "assembly.waistband" in library.construction("style.trousers")["techniques"]
    assert "assembly.waistband" not in library.for_draft("trousers", {}, [])["knowledge"]["ids"]
    assert "assembly.back_yoke" not in library.for_draft("top", {}, [])["knowledge"]["ids"]


def paired_edges(draft):
    names = {
        (role, index): (role, name)
        for role, labels in draft["edge_ids"].items()
        for name, index in labels.items()
    }
    joins = {}
    for seam in draft["seams"]:
        left = names[seam["pattern_a"], seam["edge_a"]]
        right = names[seam["pattern_b"], seam["edge_b"]]
        assert left not in joins and right not in joins
        joins[left], joins[right] = right, left
    return joins


def test_mount_uses_upper_edge_and_preserves_gap_in_fall(library):
    guide = library.guides(["component.stand"])["guides"][0]
    assert "CollarFront.mount" in guide["interfaces"]["上口"]
    params = dict(
        front_neck=218,
        back_neck=162,
        collar_height=34,
        collar_flare=0,
        mount_width=28,
        fall_depth=54,
        fall_spread=22,
    )
    draft = generate("collar", parameters=params)
    stand = next(p for p in draft["patterns"] if p["ref"] == "CollarFront")
    i = draft["edge_ids"]["CollarFront"]["mount"]
    a, b = stand["points"][i : i + 2]
    assert a["y"] == b["y"] == params["collar_height"]
    assert abs(b["x"] - a["x"]) == params["mount_width"]
    joins = paired_edges(draft)
    assert ("CollarFront", "mount") not in joins and ("FallFront", "free_center") not in joins
    for side in "lr":
        assert joins["CollarFront", f"outer_{side}"] == ("FallFront", f"roll_{side}")


@pytest.mark.parametrize("opening", [360, 517])
def test_follow_both_leg_seams_to_measure_a_single_opening(opening):
    draft = generate("trousers", parameters={"leg_opening": opening})
    joins = paired_edges(draft)
    widths = {}
    for panel in draft["patterns"]:
        points = [p["x"] for p in panel["points"] if p["y"] == 0]
        widths[panel["ref"]] = max(points) - min(points)
    for front in ("FrontR", "FrontL"):
        back, edge = joins[front, "inseam"]
        assert edge == "inseam" and back.startswith("Back")
        assert joins[front, "outseam"] == (back, "outseam")
        assert widths[front] == widths[back] == pytest.approx(opening / 2)
        assert (front, "hem") not in joins and (back, "hem") not in joins
