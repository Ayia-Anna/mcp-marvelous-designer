"""Cross-level navigation, custom dimensions and preview-only assembly scheduling."""

import json
from unittest.mock import Mock

import pytest

from md_mcp_server.config import ServerConfig
from md_mcp_server.knowledge import Knowledge
from md_mcp_server.server import create_server


@pytest.fixture
def library(monkeypatch):
    monkeypatch.delenv("MD_MCP_KNOWLEDGE_DIR", raising=False)
    return Knowledge.load()


def test_traversal_and_generic_filter(library):
    for item in library.by_id.values():
        (guide,) = library.guides([item.id])["guides"]
        assert guide["kind"] == item.kind
        if item.kind in {"technique", "component"}:
            assert guide["used_by"]
        if item.kind == "component":
            assert guide["interfaces"] and guide["inputs"]
        if item.kind in {"combination", "style"}:
            assert guide["example_call"]["tool"] == "md_plan_construction"
            assert set(guide["techniques"]) <= library.techniques.keys()
    choices = library.search("", "", "", 12, 0, "style", "skirt")
    assert choices["total"] > 1
    assert all(x["category"] == "skirt" for x in choices["results"])
    assert "component.sector" in library.guides(["volume.radial"])["guides"][0]["used_by"]
    assert "combine.neckfall" in library.parents["component.sector"]
    with pytest.raises(ValueError):
        library.search("", "", "", 3, 0, "unknown")


def test_curve_binding_and_custom_gather(library):
    plain = library.construction("combine.neckfall")
    custom = library.construction(
        "combine.neckfall", {"neck_width": 184}, {"fall": {"fullness": 1.38}}
    )
    a, b = plain["joins"][0], custom["joins"][0]
    assert a["support_mm"] != b["support_mm"]
    assert b["attach_mm"] == pytest.approx(b["support_mm"] * 1.38, abs=0.05)
    assert custom["schedule"][1]["external_seams"][0]["allow_gather_pleat"]
    assert library.construction("combine.neckfall") == plain
    with pytest.raises(ValueError):
        library.construction("combine.neckfall", parameters={"fall": {"support_length": 50}})
    with pytest.raises(ValueError):
        library.construction("combine.neckfall", parameters={"extra": {}})


def test_pairing_schedule_and_asymmetric_edge_lengths(library):
    data = library.construction("combine.flare", {"hip": 1070})
    assert data["joins"][0]["support_mm"] != data["joins"][1]["support_mm"]
    assert [s["settle_after_review"] for s in data["schedule"]] == [True, False, True]
    for stage, join in zip(data["schedule"][1:], data["joins"][:2], strict=True):
        cut = stage["optional_surface_cut"]["spec_fields"]["pleats"]
        assert cut["top_cut_mm"] == pytest.approx(join["support_mm"], abs=0.001)
        assert cut["bottom_cut_mm"] > cut["top_cut_mm"]
    assert [len(s["external_seams"]) for s in data["schedule"]] == [0, 1, 3]
    with pytest.raises(ValueError):
        library.construction("combine.flare", parameters={"back": {"length": 330}})
    with pytest.raises(ValueError):
        library.construction("combine.flare", parameters={"front": {"close_sides": 1}})


def test_shared_support_never_claimed_as_free(library):
    assert library.construction("combine.tiers")["defaulted_bindings"] == ["waist"]
    with pytest.raises(ValueError):
        library.construction("combine.tiers", require_body=True)
    data = library.construction("combine.tiers", {"waist": 827}, require_body=True)
    assert len(data["manual_joins"]) == 2
    assert [j for s in data["schedule"] for j in s["manual_joins"]] == data["manual_joins"]
    assert all(j["support_mm"] == 843 for j in data["manual_joins"])
    assert not any(s["external_seams"] for s in data["schedule"])
    with pytest.raises(ValueError):
        library.construction("combine.tiers", parameters={"outer": {"top_band": 38}})


def test_non_marker_stage_and_interleaved_support(library):
    result = library.construction("combine.loop", parameters={"cloth": {"depth": 60}})
    preview = result["schedule"][-1]["instead_of_flat_build"]
    assert preview["arguments"]["dry_run"] and preview["arguments"]["spec"]["width_mm"] == 60
    stages = library.construction("combine.mounted")["schedule"]
    assert [s["wear_index"] for s in stages] == library.techniques["assembly.mount"].stage_layers
    assert stages[-1]["roles"] and "FallFront" in stages[-1]["roles"]
    assert not library.construction("combine.hanging")["steps"][0]["request"]["auto_arrange"]


def test_add_category_replace_and_rollback(library, tmp_path, monkeypatch):
    monkeypatch.setenv("MD_MCP_KNOWLEDGE_DIR", str(tmp_path))
    patch = tmp_path / "local.json"
    style = dict(
        id="style.sample",
        title="窄边试样",
        applies="测量物体",
        check="边缘对齐",
        terms=["sample"],
        category="object",
        combination="combine.boxed",
        revision=1,
        parameters={"base": {"depth": 95}},
    )
    part = library.by_id["component.box"].model_dump()

    def write(**changes):
        patch.write_text(
            json.dumps(
                dict(
                    schema_version=1,
                    styles=[style | changes],
                    components=[dict(part, revision=part["revision"] + 1, title="新版围边")],
                )
            ),
            encoding="utf-8",
        )
        return Knowledge.load()

    loaded = write()
    assert "object" in loaded.categories and loaded.by_id[part["id"]].title == "新版围边"
    assert loaded.construction("style.sample")["steps"][0]["request"]["parameters"]["depth"] == 95
    for invalid in (
        {"combination": "component.box"},
        {"title": "sample.png"},
        {"parameters": {"base": {"unknown": 5}}},
    ):
        bad = write(**invalid)
        assert bad.fallback and bad.by_id == library.by_id


async def test_mcp_all_stages_preview_without_host(library, tmp_path):
    mcp, client = create_server(ServerConfig(state_dir=tmp_path))
    client.call = Mock(side_effect=AssertionError("Unexpected host call"))
    try:
        for key, item in library.by_id.items():
            if item.kind not in ("combination", "style"):
                continue
            result = await mcp.call_tool("md_plan_construction", {"id": key})
            assert not result.is_error, key
            data = result.structured_content
            for stage in data["schedule"]:
                request = data["steps"][stage["wear_index"] - 1]["request"]
                assert request["dry_run"]
                preview = await mcp.call_tool(
                    "md_build_pattern_template",
                    dict(
                        request,
                        piece_stage=stage["piece_stage"],
                        auto_arrange=False,
                        include_preview_on_dry_run=False,
                    ),
                )
                assert not preview.is_error, (key, preview.content[0].text)
                assert set(preview.structured_content["draft"]["edge_ids"]) == set(stage["roles"])
        for key in ["component.shell", "missing.id"]:
            assert (await mcp.call_tool("md_plan_construction", {"id": key})).is_error
        client.call.assert_not_called()
    finally:
        client.close_all()
