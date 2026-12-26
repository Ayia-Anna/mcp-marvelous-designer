import math

import pytest
from pydantic import ValidationError

from md_mcp_server.cad import compile_garment_batch
from md_mcp_server.cad.assembly import assembly_steps
from md_mcp_server.cad.blocks import generate
from md_mcp_server.cad.spatial import Wrap, draft_sheet
from md_mcp_server.cad.tension import Grip, Pull, Scale, schedule
from md_mcp_server.cad.wardrobe import Layer, plan


def test_local_take_up_and_release_order():
    p = Pull(pattern_name="A", edge=1, cut_mm=450, target_mm=300, strength=10)
    keep = p.model_copy(update={"edge": 3, "finish": "retain"})
    scale = Scale(pattern_name="B", axis="height", original_pct=94, temporary_pct=70)
    result = schedule([p, keep], [scale], [["Tab"], ["Base", "Band"]], 10)
    phases = result["phases"]
    assert result["edge_targets"][0]["ratio_pct"] == 67
    assert phases[-1]["updates"] == [dict(pattern_name=n, freeze=False) for n in ["Base", "Band"]]
    assert phases[-2]["updates"] == [dict(pattern_name="Tab", freeze=False)]
    assert phases[-3]["updates"][0]["edge_elastic"] == [dict(edge=1, enabled=False)]
    assert phases[-4]["updates"][1]["height_shrinkage_pct"] == 94
    seq = [100] + [
        s["updates"][0]["edge_elastic"][0]["ratio_pct"]
        for s in phases
        if s["action"] in ("load", "relax")
    ]
    assert min(seq) == 67 and seq[-1] == 100
    assert all(abs(a - b) <= 10 for a, b in zip(seq, seq[1:], strict=False))
    for bad in [
        ([p, p], [], []),
        ([p], [], [["A"]]),
        ([], [], [["Tab"], ["Tab"]]),
        ([], [], [[]]),
        ([], [], []),
    ]:
        with pytest.raises(ValueError):
            schedule(*bad, 10)


def test_clip_geometry_and_rejections():
    spec = dict(
        pattern_name="Scarf",
        helper_name="Grip_left",
        edge=0,
        cut_mm=55,
        start_mm=[103.5, 1112, 193],
        end_mm=[158.5, 1112, 193],
        tail_offset_mm=[0, -35, 0],
    )
    grip = Grip(**spec)
    plan = schedule([], [], [], 10, [grip])
    clip = plan["grips"][0]
    rows, _ = draft_sheet(Wrap(**clip["placement"]["spec"]))
    assert rows[-1][0][:3] == spec["start_mm"]
    assert rows[-1][-1][:3] == spec["end_mm"]
    assert clip["freeze_update"]["freeze"]
    assert plan["helper_release_order"] == ["Grip_left"]
    with pytest.raises(ValueError):
        schedule([], [], [], 10, [grip, grip])
    for change in [
        dict(tail_offset_mm=[12, 0, 0]),
        dict(cut_mm=25),
        dict(helper_name="Scarf"),
        dict(edge=True),
    ]:
        with pytest.raises(ValueError):
            schedule([], [], [], 10, [Grip(**(spec | change))])
    with pytest.raises(ValidationError):
        Pull(pattern_name="Test", edge=-1, cut_mm=450, target_mm=300, strength=10)


@pytest.mark.parametrize("azimuth", [0, 180])
def test_arc_preserves_developed_length(azimuth):
    spec = Wrap(
        form="arc",
        center_mm=[0, 640, 0],
        radius_mm=200,
        width_mm=160,
        azimuth_deg=azimuth,
        sweep_deg=170,
        cut_length_mm=780,
    )
    rows, report = draft_sheet(spec)
    assert report["length_mm"] == 780
    assert all(p[2] * (1 if azimuth == 0 else -1) > 0 for row in rows for p in row)
    with pytest.raises(ValueError):
        draft_sheet(spec.model_copy(update={"cut_length_mm": 500}))


def test_back_only_intake():
    d = generate(
        "skirt",
        parameters={"back_dart_extra": 18, "hem_flare": 26},
        body={"hip": 960, "waist": 710},
        prefix="Test",
    )
    arc = d["metrics_mm"]
    assert arc["SkirtBack_hip_arc"] + arc["SkirtFront_hip_arc"] == arc["finished_hip"]
    assert arc["SkirtBack_hip_arc"] - arc["SkirtFront_hip_arc"] == 36
    assert not any("dart" in key for key in d["edge_ids"]["SkirtFront"])
    assert arc["SkirtBack_closed_waist"] * 2 == arc["finished_waist"]
    assert len(compile_garment_batch(d).preflight_report["seams"]) == 4


@pytest.mark.parametrize("angle", [0, 25, 90, 180])
def test_radial_and_gather_budgets(angle):
    d = generate(
        "fullness_panel",
        unit="cm",
        parameters=dict(
            support_length=40,
            length=25,
            top_band=3,
            fullness=1.5,
            spread_deg=angle,
            guide_count=12,
            return_length=50,
        ),
    )
    assert d["metrics_mm"]["cut_top"] == pytest.approx(600, abs=0.1)
    assert d["metrics_mm"]["cut_bottom"] == pytest.approx(600 + 250 * math.radians(angle), abs=0.15)
    assert d["guide_labels"]["Panel"][:2] == ["ridge_1", "valley_2"]
    assert [s["roles"] for s in assembly_steps(d)] == [["Support"], ["Panel"], ["Return"]]
    assert all(s["allow_gather_pleat"] for s in compile_garment_batch(d).preflight_report["seams"])


def test_closed_panel_can_be_assembled_in_stages():
    d = generate(
        "fullness_panel",
        parameters=dict(close_sides=1, spread_deg=60, fullness=1.4, top_band=28, return_length=320),
    )
    self_seams = {s["pattern_a"] for s in d["seams"] if s["pattern_a"] == s["pattern_b"]}
    assert self_seams == {"Panel", "Support", "Return"}
    assert len(compile_garment_batch(d).preflight_report["seams"]) == 5
    assert [len(s["connections"]) for s in assembly_steps(d)] == [0, 1, 1]
    with pytest.raises(ValueError, match="equal side lengths"):
        generate("fullness_panel", parameters=dict(close_sides=1, extra_drop=10))


def test_external_gather_only_on_explicit_ratio():
    a = Layer(component="drape_panel", parameters=dict(length=420))
    link = dict(
        support_index=1,
        support_role="Panel",
        support_edge="bottom",
        role="Panel",
        edge="top",
        pairing="start_to_end",
    )

    def make(ratio):
        b = Layer(
            component="fullness_panel",
            parameters=dict(support_length=420, fullness=1.6, extra_drop=90),
            attachments=[dict(link, fullness=ratio)],
        )
        return plan([a, b], {}, "mm", "Test", True)

    assert make(1.6)["steps"][1]["assembly"][0]["external_seams"][0]["allow_gather_pleat"]
    for ratio in (1, 1.2):
        with pytest.raises(ValueError):
            make(ratio)
