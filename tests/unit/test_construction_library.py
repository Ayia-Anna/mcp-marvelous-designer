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


@pytest.mark.parametrize(
    "query, template",
    [
        ("布料选择", "pleated_skirt"),
        ("fabric selection", "pleat_grid"),
        ("府绸", "pleated_skirt"),
        ("poplin", "pleat_grid"),
        ("模拟参数", "fullness_panel"),
        ("simulation settings", "pleated_skirt"),
    ],
)
def test_material_trials_are_discoverable_across_components(library, query, template):
    results = library.search(query, template, "", 4, 0, "technique")["results"]
    assert results[0]["id"] == "inspection.material"
    for key in ("component.fold", "component.trim", "combine.repeat", "style.pleated"):
        guide = library.guides([key])["guides"][0]
        assert "inspection.material" in guide["techniques"]
    trial = library.techniques["inspection.material"]
    assert {
        "md_list_fabrics",
        "md_assign_fabric_preset",
        "md_simulate_drape",
        "md_check_surface_crossings",
    } <= set(trial.tools)
    assert (
        "inspection.material"
        in library.for_draft(template, {}, ["fabric_presets"])["knowledge"]["ids"]
    )


def test_pleated_configurations_are_substitutable_and_independent_of_trim(library):
    recipe = library.by_id["combine.pleated"]
    assert library.parents[recipe.id] == {"style.pleated"}
    assert {"combine.pleated", "combine.repeat"} <= library.parents["component.trim"]
    for query in ("百褶裙", "刀褶裙", "pleated skirt", "根边放褶", "上段锁褶"):
        hits = library.search(query, "", "", 6, 0, "style", "skirt")
        assert hits["results"][0]["id"] == "style.pleated"
    assert library.search("", "pleated_skirt", "", 6, 0, "style", "skirt")["total"] == 1
    for key in ("style.pleated", recipe.id):
        (guide,) = library.guides([key])["guides"]
        assert {"component.edge_band", "component.fold", "component.trim"} <= set(
            guide["components"]
        )
        assert {"volume.triplet", "volume.crease", "volume.lock", "assembly.trim"} <= set(
            guide["techniques"]
        )
        plans = library.construction(key)["configurations"]
        assert set(plans) == set(guide["configurations"]) == {"early_release", "upper_lock"}
        for name, option in plans.items():
            assert guide["configurations"][name]["example_call"]["arguments"] == {
                "id": key,
                "parameters": option["parameters"],
            }
            params = option["parameters"]["shell"]
            assert (params["lock_length"] > 0) == (name == "upper_lock")
            assert "trim_count" not in params
            params["lock_length"] = -1
        assert (
            library.construction(key)["configurations"]["early_release"]["parameters"]["shell"][
                "lock_length"
            ]
            == 0
        )


def test_configuration_validation_is_generic_and_atomic(library, tmp_path, monkeypatch):
    monkeypatch.setenv("MD_MCP_KNOWLEDGE_DIR", str(tmp_path))
    entry = library.by_id["combine.boxed"].model_dump()
    entry["revision"] += 1
    entry["configurations"] = {"narrow": {"title": "窄围边", "applies": "薄垫"}}

    def load(parameters):
        entry["configurations"]["narrow"]["parameters"] = parameters
        (tmp_path / "updates.json").write_text(
            json.dumps(dict(schema_version=1, combinations=[entry])), encoding="utf-8"
        )
        return Knowledge.load()

    loaded = load({"base": {"depth": 85}})
    (choice,) = loaded.search("窄围边", "", "", 5, 0, "combination")["results"]
    (guide,) = loaded.guides([choice["id"]])["guides"]
    call = guide["configurations"]["narrow"]["example_call"]
    result = loaded.construction(choice["id"], parameters=call["arguments"]["parameters"])
    assert result["steps"][0]["request"]["parameters"]["depth"] == 85
    for bad in ({"unknown": {"depth": 50}}, {"base": {"unknown": 2}}, {"base": {"depth": -1}}):
        failed = load(bad)
        assert failed.fallback and failed.by_id == library.by_id


async def test_mcp_pleat_assembly_and_transfer_to_free_header(library, tmp_path):
    mcp, client = create_server(ServerConfig(state_dir=tmp_path))
    client.call = Mock(side_effect=AssertionError("Unexpected host call"))

    async def call(tool, **arguments):
        response = await mcp.call_tool(tool, arguments)
        assert not response.is_error, response.content
        return response.structured_content

    try:
        search = await call("md_search_knowledge", query="pleated skirt", kind="style")
        option = search["results"][0]
        guides = await call("md_get_construction_guide", ids=[option["id"]])
        for query, expected in (
            ("原生折角写入", "volume.crease"),
            ("缝型切换", "assembly.join"),
            ("internal seam", "assembly.join"),
        ):
            lookup = await call("md_search_knowledge", query=query, kind="technique")
            assert lookup["results"][0]["id"] == expected
        how = await call(
            "md_get_construction_guide",
            ids=["volume.crease", "assembly.join", "volume.lock", "assembly.trim"],
        )
        crease, join, lock, trim = how["guides"]
        assert {
            "md_save_project",
            "md_prepare_fold_copy",
            "md_open_project",
            "md_capture_views",
        } <= set(crease["tools"])
        assert all("md_add_seamlines" in t["tools"] for t in (join, lock, trim))
        assert "md_prepare_seam_copy" in join["tools"]
        assert all("Turned" in t["limit"] for t in (join, crease))
        for name, config in guides["guides"][0]["configurations"].items():
            example = config["example_call"]
            body = dict(waist=800, hip=1080)
            shell = example["arguments"]["parameters"]["shell"]
            plan = await call(
                example["tool"],
                id=option["id"],
                body=body,
                parameters={
                    "shell": dict(
                        shell, pleat_count=14, pleat_type="knife_reverse", crease_spacing=2
                    )
                },
            )
            request = plan["steps"][0]["request"]
            assert request["dry_run"] and not request["auto_arrange"]
            assert request["body"] == body
            assert request["parameters"]["waist_finish"] == "triplet"
            preview = await call(
                "md_build_pattern_template", **request, include_preview_on_dry_run=False
            )
            ids = preview["knowledge"]["ids"]
            assert {"volume.crease", "volume.triplet"} <= set(ids)
            assert ("volume.lock" in ids) == (name == "upper_lock")
            assert "assembly.trim" not in ids
            draft = preview["draft"]
            assert len(draft["fold_edit_candidates"]) == 2
            panel = draft["pleat_plans"]["Pleats"]
            assert not panel["fold_angles_applied"] and not panel["turned_seams_verified"]
            joins = [j for j in panel["pending_joins"] if j["kind"] == "lock"]
            assert bool(joins) == (name == "upper_lock")
            band_stage, panel_stage = plan["schedule"]
            assert "pending_join_counts" not in band_stage
            assert panel_stage.get("pending_join_counts", {}).get("lock", 0) == len(joins)
        result = await call(
            "md_plan_construction",
            id="combine.repeat",
            parameters={
                "base": dict(
                    grid_mode="triplet",
                    pitch=28,
                    repeat_count=5,
                    length=300,
                    lock_length=60,
                    trim_count=1,
                )
            },
        )
        request = result["steps"][0]["request"]
        assert request["template"] == "pleat_grid"
        assert [s["pending_join_counts"] for s in result["schedule"]] == [{"lock": 5}, {"trim": 2}]
        preview = await call(
            "md_build_pattern_template", **request, include_preview_on_dry_run=False
        )
        assert {"volume.triplet", "volume.lock", "assembly.trim"} <= set(
            preview["knowledge"]["ids"]
        )
        assert set(preview["draft"]["edge_ids"]) == {"Panel", "Trim1"}
        joins = preview["draft"]["pleat_plans"]["Panel"]["pending_joins"]
        assert {"lock", "trim"} <= {j["kind"] for j in joins}
        for step in joins:
            candidate = step["seam_candidate"]
            assert {"pattern_a", "edge_a", "pattern_b", "edge_b"} <= candidate.keys()
            assert {"internal_a", "internal_b"} & candidate.keys()
        client.call.assert_not_called()
    finally:
        client.close_all()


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
