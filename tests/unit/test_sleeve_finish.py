"""Offline retrieval and draft checks for sleeve fitting and wrist finishes."""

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


@pytest.mark.parametrize(
    "term, template, method",
    [
        ("大小袖", "jacket", "assembly.sleeve"),
        ("two-piece sleeves", "sleeve", "assembly.sleeve"),
        ("袖山起尖", "top", "assembly.sleeve"),
        ("armhole notch", "relaxed_top", "assembly.sleeve"),
        ("袖口捏褶", "fullness_panel", "assembly.cuff"),
        ("sleeve placket", "sleeve", "assembly.cuff"),
        ("袖衩", "sailor_blouse", "assembly.cuff"),
        ("cuff pleats", "gathered_raglan", "assembly.cuff"),
    ],
)
def test_sleeve_techniques_across_templates(library, term, template, method):
    hits = library.search(term, template, "", 1, 0, "technique")
    assert hits["results"][0]["id"] == method


async def test_guided_sleeve_previews_keep_arc_split_and_cuff_pairing(tmp_path, monkeypatch):
    monkeypatch.delenv("MD_MCP_KNOWLEDGE_DIR", raising=False)
    mcp, client = create_server(ServerConfig(state_dir=tmp_path))
    client.call = Mock(side_effect=AssertionError("Unexpected host call"))

    async def call(tool, **kwargs):
        reply = await mcp.call_tool(tool, kwargs)
        assert not reply.is_error, reply.content
        return reply.structured_content

    async def draft(guide, **values):
        example = guide["example_call"]
        args = example["arguments"].copy()
        assert args["dry_run"]
        args["parameters"] = args["parameters"] | values
        return await call(
            example["tool"], **args, include_preview_on_dry_run=False, include_dsl=True
        )

    try:
        guides = await call("md_get_construction_guide", ids=["assembly.sleeve", "assembly.cuff"])
        sleeve, cuff = guides["guides"]
        assert {"assembly.cuff", "assembly.join", "inspection.underarm"} <= set(sleeve["related"])
        assert {"assembly.sleeve", "assembly.join", "shaping.tuck"} <= set(cuff["related"])

        # At fixed seam lengths, changing arm ease must not erase an asymmetric split.
        measurements = []
        for ease in (40, 65):
            block = await draft(
                sleeve, armhole=460, front_armhole=215, back_armhole=245, arm_ease=ease
            )
            assert set(block["draft"]["edge_ids"]) == {"SleeveR", "SleeveL"}
            metrics = block["draft"]["metrics_mm"]
            assert metrics["cap_front"] == pytest.approx(215, abs=0.01)
            assert metrics["cap_back"] == pytest.approx(245, abs=0.01)
            measurements.append(metrics)
        narrow, wide = measurements
        assert narrow["finished_upper_arm"] < wide["finished_upper_arm"]
        assert narrow["cap_height"] > wide["cap_height"]

        # The base preview uses closed bands. Each sleeve end takes just its own band.
        block = await draft(cuff)
        for side in ("L", "R"):
            arm, band = "Sleeve" + side, "Cuff" + side
            edges = block["draft"]["edge_ids"]
            (join,) = [
                seam
                for seam in block["dsl"]["seams"]
                if seam["pattern_a"] == arm and seam["edge_a"] == edges[arm]["cuff"]
            ]
            assert (join["pattern_b"], join["edge_b"]) == (band, edges[band]["top"])
        client.call.assert_not_called()
    finally:
        client.close_all()
