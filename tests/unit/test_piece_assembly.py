from collections import Counter
from unittest.mock import Mock

import pytest
from mcp.server.mcpserver import MCPServer

from md_mcp_server.cad import compile_garment_batch
from md_mcp_server.cad.assembly import assembly_steps, select_stage
from md_mcp_server.cad.blocks import catalog, generate
from md_mcp_server.cad.wardrobe import Layer, plan
from md_mcp_server.tools.common import ok_result
from md_mcp_server.tools.template_tools import _stage, register_template_tools


def edges(seams, prefix=""):
    return Counter(
        tuple(
            sorted(
                dict(
                    s, pattern_a=prefix + s["pattern_a"], pattern_b=prefix + s["pattern_b"]
                ).items()
            )
        )
        for s in seams
    )


@pytest.mark.parametrize(
    "name,params",
    [(n, {}) for n in catalog()["templates"]]
    + [
        ("jacket", dict(lapel_construction="seamed", closure="continuous", overlap=0)),
        ("jacket", dict(lapel_construction="seamed", closure="buttons", facing_width=45)),
        ("top", dict(fall_depth=42)),
        ("drape_panel", dict(outline="half_ellipse")),
        ("tapered_band", dict(point_depth=0)),
        ("suspended_band", dict(point_depth=0)),
    ],
)
def test_each_piece_and_seam_once(name, params):
    def draft():
        return generate(name, prefix="Item", parameters=params)

    full = draft()
    assert not compile_garment_batch(full).preflight_report["winding_remaps"]
    actual = Counter()
    previous = set()
    for step in assembly_steps(full):
        a = draft()
        select_stage(a, None, step["piece_stage"])
        compile_garment_batch(a)
        assert previous == a["required_pieces"].keys()
        new = {p["name"] for p in a["patterns"]}
        assert not previous & new
        assert a["patterns"] == [p for p in full["patterns"] if p["name"] in new]
        for s in a["connections"]:
            ends = {s["pattern_a"], s["pattern_b"]}
            assert ends & previous and ends & new
        actual += edges(a["seams"], "Item_") + edges(a["connections"])
        previous.update(new)
    assert actual == edges(full["seams"], "Item_")
    assert previous == {p["name"] for p in full["patterns"]}


def test_order_and_closure():
    params = dict(lapel_construction="seamed", closure="continuous", overlap=0)
    groups = [
        ["JacketL", "Back", "JacketR", "SleeveL", "SleeveR"],
        ["ReverR", "ReverL"],
        ["NotchCollar"],
    ]
    a = generate("jacket", parameters=params)
    assert [len(s["connections"]) for s in assembly_steps(a, groups)] == [0, 2, 3]
    assert sum({s["pattern_a"], s["pattern_b"]} == {"JacketL", "JacketR"} for s in a["seams"]) == 1
    with pytest.raises(ValueError, match="overlap"):
        generate("jacket", parameters=params | dict(overlap=20))
    for bad in (groups[:-1], groups + [groups[0]], groups + [[]]):
        with pytest.raises(ValueError, match="once"):
            assembly_steps(a, bad)
    b = generate("top", parameters=dict(fall_depth=35))
    g = [s["roles"] for s in assembly_steps(b)]
    with pytest.raises(ValueError, match="Unsupported"):
        assembly_steps(b, [*g[:-2], g[-1], g[-2]])
    assert assembly_steps(generate("sleeve"), [["SleeveL"], ["SleeveR"]])[1][
        "check_independent_support"
    ] == ["SleeveR"]


def test_combination():
    a = generate("jacket+skirt")
    with pytest.raises(ValueError, match="wear_stage"):
        select_stage(a, None, 1)
    _stage(a, None, "jacket", True)
    select_stage(a, None, 2)
    assert set(a["edge_ids"]) == {"SleeveL", "SleeveR"}
    assert not any("Skirt" in name for name in a["required_pieces"])


def route_plan(path):
    return plan(
        [Layer(component="drape_panel", parameters={"length": 200}, support_path=path)],
        {},
        "cm",
        "Panel",
        False,
    )["steps"][0]


def test_contact_budget():
    a = route_plan(
        [
            dict(action="wrap", girth=80, turns=1.5, ease=5, support="torso"),
            dict(action="under", length=5, support="X"),
            dict(action="over", length=10, support="X"),
        ]
    )
    assert a["placement"] == "manual" and not a["request"]["auto_arrange"]
    path = a["support_path"]
    assert not path["placed_in_3d"] and path["unallocated_mm"] == 600
    assert path["path"][1]["start_mm"] == 1250
    assert path["support_segments"] == [1]


@pytest.mark.parametrize(
    "segment",
    [
        dict(action="wrap", girth=201, support="rail"),
        dict(action="under", length=20, support="X"),
        dict(action="rest", length=20),
        dict(action="knot", girth=30, support="A"),
        dict(action="wrap", girth=20, length=20, support="A"),
    ],
)
def test_bad_paths(segment):
    with pytest.raises(ValueError):
        route_plan([dict(action="rest", length=1, support="support"), segment])
    with pytest.raises(ValueError, match="support"):
        route_plan([dict(action="free", length=20)])


@pytest.mark.parametrize(
    "case", ["valid", "missing", "changed", "duplicated", "retry", "stale", "join_error"]
)
async def test_stage_write(case):
    m = MCPServer("assembly")
    client = Mock()
    client.resolve_instance.return_value.instance_id = "x"
    a = generate("suspended_band")
    pieces = [
        dict(name="suspended_band_" + role, line_count=len(e))
        for role, e in a["edge_ids"].items()
        if role != "Drop"
    ]
    if case == "missing":
        pieces.pop()
    if case == "changed":
        pieces[0]["line_count"] += 1
    if case == "duplicated":
        pieces.append(pieces[0])
    if case == "retry":
        pieces.append(dict(name="suspended_band_Drop", line_count=7))
    client.call.return_value = dict(
        patterns=pieces, revision="moved" if case == "stale" else "before"
    )
    batch = Mock(return_value=ok_result(dict(revision="after", checkpoint_id="pre_add")))
    join = Mock(return_value=ok_result(dict(revision="joined")))
    if case == "join_error":
        join.return_value.is_error = True
    register_template_tools(m, batch, client, join)
    result = await m.call_tool(
        "md_build_pattern_template",
        dict(template="suspended_band", piece_stage=2, dry_run=False, expected_revision="before"),
    )
    assert result.is_error == (case != "valid")
    if case in ("valid", "join_error"):
        assert [p["ref"] for p in batch.call_args.kwargs["patterns"]] == ["Drop"]
        assert join.call_args.kwargs["expected_revision"] == "after"
        assert len(join.call_args.kwargs["seams"]) == 1
        if case == "valid":
            assert result.structured_content["revision"] == "joined"
        else:
            assert "pre_add" in result.content[-1].text
    else:
        batch.assert_not_called()
        join.assert_not_called()


def test_order_does_not_force_higher_layers_or_overlap():
    a = plan(
        [
            Layer(component="top"),
            Layer(component="jacket", overlap_zones=[]),
            Layer(
                component="suspended_band",
                arrangement_points={"CarrierFront": "A", "CarrierBack": "B", "Drop": "C"},
            ),
        ],
        {},
        "mm",
        "Trial",
        False,
    )["steps"]
    assert a[0]["request"]["layers"]["Back"] == a[1]["request"]["layers"]["Back"] == 0
    assert not any("clearance" in message for message in a[1]["warnings"])
    assert a[2]["request"]["auto_arrange"] and a[2]["request"]["arrangement_points"]["Drop"] == "C"
    assert len(a[2]["assembly"]) == 2


async def test_cannot_reset_confirmed_placements():
    from md_mcp_server.tools.review_tools import register_review_tool

    m = MCPServer("support")
    client = Mock()
    register_review_tool(m, client, Mock(), Mock())
    result = await m.call_tool(
        "md_review_drape",
        dict(
            auto_correct=True,
            expected_revision="a",
            first_layer_patterns=["Testing"],
            confirmed_placements={"Testing": "manual"},
        ),
    )
    assert result.is_error and "manual placements" in result.content[0].text
    client.call.assert_not_called()


async def test_catalog_previews_without_host(tmp_path):
    from md_mcp_server.config import ServerConfig
    from md_mcp_server.server import create_server

    server, client = create_server(ServerConfig(state_dir=tmp_path))
    try:
        for name in sorted(catalog()["templates"]):
            result = await server.call_tool(
                "md_build_pattern_template",
                dict(template=name, dry_run=True, include_preview_on_dry_run=False),
            )
            assert not result.is_error, result.content
            assert result.structured_content["draft"]["template"] == name
    finally:
        client.close_all()
