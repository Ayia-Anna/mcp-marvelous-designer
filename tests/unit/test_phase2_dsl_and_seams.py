"""Phase 2 Layer 1 unit tests: seam solver, CW->CCW seam remapping, edge splitting, and DSL compiler."""

from __future__ import annotations

import pytest

from md_mcp_server.cad import (
    GarmentDSLCompileError,
    apply_straight_edge_splits,
    compile_garment_batch,
)


def test_dsl_compiler_minimal_two_panel_tube_with_cw_back_panel_remaps_seams_accurately() -> None:
    # Front panel is CCW: (0,0)->(260,0)[E0] -> (260,380)[E1: right up] -> (0,380)[E2] -> (0,0)[E3: left down]
    front_ccw = [
        {"x": 0.0, "y": 0.0, "type": 0},
        {"x": 260.0, "y": 0.0, "type": 0},
        {"x": 260.0, "y": 380.0, "type": 0},
        {"x": 0.0, "y": 380.0, "type": 0},
    ]
    # Back panel is CW: C0(0,0)->C1(0,380)[CW old E0: left UP] -> C2(260,380)[CW old E1: top right]
    # -> C3(260,0)[CW old E2: right DOWN] -> C0(0,0)[CW old E3: bottom left]
    back_cw = [
        {"x": 0.0, "y": 0.0, "type": 0},
        {"x": 0.0, "y": 380.0, "type": 0},
        {"x": 260.0, "y": 380.0, "type": 0},
        {"x": 260.0, "y": 0.0, "type": 0},
    ]

    # Notice: in caller's input frame, front.E1 goes UP (bottom->top) and back_cw.E0 ALSO goes UP (bottom->top)!
    # So in caller's input frame, matching bottom-to-bottom is `start_to_start` (True, True)!
    # After back_cw is normalized to CCW, old E0 (left edge) becomes new E3 (going DOWN top->bottom),
    # and direction_b MUST flip from True -> False so physical bottom-to-bottom alignment is preserved!
    compiled = compile_garment_batch(
        {
            "garment_name": "CW_Remap_Tube",
            "dry_run": True,
            "patterns": [
                {
                    "ref": "front",
                    "name": "Front_Panel",
                    "points": front_ccw,
                    "offset_2d_mm": [-320.0, 0.0],
                },
                {
                    "ref": "back",
                    "name": "Back_Panel",
                    "points": back_cw,
                    "offset_2d_mm": [60.0, 0.0],
                },
            ],
            "seams": [
                {
                    "pattern_a": "front",
                    "edge_a": 1,
                    "pattern_b": "back",
                    "edge_b": 0,
                    "pairing": "start_to_start",
                }
            ],
        }
    )

    assert len(compiled.preflight_report["winding_remaps"]) == 1
    remap = compiled.preflight_report["winding_remaps"][0]
    assert remap["pattern_name"] == "Back_Panel"
    assert remap["old_to_new_edge_map"] == {0: 3, 1: 2, 2: 1, 3: 0}

    seam_out = compiled.bridge_payload["seams"][0]
    assert seam_out["edge_a"] == 1
    assert seam_out["edge_b"] == 3
    assert seam_out["direction_a"] is True
    assert seam_out["direction_b"] is False


def test_auto_2d_antiparallel_infers_facing_edges_and_rejects_rotated_ambiguity() -> None:
    rect = [
        {"x": 0.0, "y": 0.0, "type": 0},
        {"x": 200.0, "y": 0.0, "type": 0},
        {"x": 200.0, "y": 300.0, "type": 0},
        {"x": 0.0, "y": 300.0, "type": 0},
    ]
    # Facing vertical edges: left.E1 goes UP (0->300), right.E3 goes DOWN (300->0) => cos = -1.0 => (True, False)
    compiled = compile_garment_batch(
        {
            "dry_run": True,
            "patterns": [
                {"ref": "left_p", "name": "Left_P", "points": rect, "offset_2d_mm": [-250.0, 0.0]},
                {"ref": "right_p", "name": "Right_P", "points": rect, "offset_2d_mm": [50.0, 0.0]},
            ],
            "seams": [
                {
                    "pattern_a": "left_p",
                    "edge_a": 1,
                    "pattern_b": "right_p",
                    "edge_b": 3,
                    "pairing": "auto_2d_antiparallel",
                }
            ],
        }
    )
    s0 = compiled.bridge_payload["seams"][0]
    assert (s0["direction_a"], s0["direction_b"]) == (True, False)

    # Diagonal 45-degree edge sewn to vertical edge must reject auto_2d_antiparallel!
    diag = [
        {"x": 0.0, "y": 0.0, "type": 0},
        {"x": 212.13, "y": 212.13, "type": 0},
        {"x": 0.0, "y": 300.0, "type": 0},
    ]
    with pytest.raises(GarmentDSLCompileError, match="rotated/non-parallel"):
        compile_garment_batch(
            {
                "dry_run": True,
                "patterns": [
                    {"ref": "a", "name": "A", "points": rect},
                    {"ref": "b", "name": "B", "points": diag, "offset_2d_mm": [300.0, 0.0]},
                ],
                "seams": [
                    {
                        "pattern_a": "a",
                        "edge_a": 1,
                        "pattern_b": "b",
                        "edge_b": 0,
                        "pairing": "auto_2d_antiparallel",
                    }
                ],
            }
        )


def test_seam_length_ratio_guard_and_allow_gather_pleat() -> None:
    bodice = [
        {"x": 0.0, "y": 0.0, "type": 0},
        {"x": 200.0, "y": 0.0, "type": 0},
        {"x": 200.0, "y": 300.0, "type": 0},
        {"x": 0.0, "y": 300.0, "type": 0},
    ]
    ruffle = [
        {"x": 0.0, "y": 0.0, "type": 0},
        {"x": 420.0, "y": 0.0, "type": 0},
        {"x": 420.0, "y": 100.0, "type": 0},
        {"x": 0.0, "y": 100.0, "type": 0},
    ]
    # 420mm ruffle bottom sewn to 200mm bodice bottom (ratio = 2.1)
    with pytest.raises(GarmentDSLCompileError, match="arc-length ratio"):
        compile_garment_batch(
            {
                "dry_run": True,
                "patterns": [
                    {"ref": "bodice", "name": "Bodice", "points": bodice},
                    {
                        "ref": "ruffle",
                        "name": "Ruffle",
                        "points": ruffle,
                        "offset_2d_mm": [0.0, -150.0],
                    },
                ],
                "seams": [{"pattern_a": "ruffle", "edge_a": 2, "pattern_b": "bodice", "edge_b": 0}],
            }
        )

    ok_compiled = compile_garment_batch(
        {
            "dry_run": True,
            "patterns": [
                {"ref": "bodice", "name": "Bodice", "points": bodice},
                {
                    "ref": "ruffle",
                    "name": "Ruffle",
                    "points": ruffle,
                    "offset_2d_mm": [0.0, -150.0],
                },
            ],
            "seams": [
                {
                    "pattern_a": "ruffle",
                    "edge_a": 2,
                    "pattern_b": "bodice",
                    "edge_b": 0,
                    "allow_gather_pleat": True,
                }
            ],
        }
    )
    assert ok_compiled.preflight_report["seams"][0]["approx_length_ratio"] == pytest.approx(2.1)


def test_straight_edge_splits_insert_collinear_corners_for_partial_sewing() -> None:
    rect = [
        {"x": 0.0, "y": 0.0, "type": 0},
        {"x": 200.0, "y": 0.0, "type": 0},
        {"x": 200.0, "y": 400.0, "type": 0},
        {"x": 0.0, "y": 400.0, "type": 0},
    ]
    # Split right edge (edge 1: (200,0)->(200,400)) at 0.25 and 0.75 => sub-edges of 100mm, 200mm, 100mm
    split = apply_straight_edge_splits(rect, [{"edge": 1, "ratios": [0.75, 0.25]}])
    assert len(split) == 6
    compiled = compile_garment_batch(
        {
            "dry_run": True,
            "patterns": [{"ref": "p", "name": "Placket_Front", "points": split}],
        }
    )
    seg_lens = [
        s["approx_arc_length_mm"] for s in compiled.preflight_report["patterns"][0]["segments"]
    ]
    assert seg_lens == pytest.approx([200.0, 100.0, 200.0, 100.0, 200.0, 400.0])


_PANEL = [[0, 0], [100, 0], [100, 100], [0, 100]]


@pytest.mark.parametrize(
    "fields",
    [
        {"edge_splits": [{"edge": True, "ratios": [0.3]}]},
        {"edge_splits": [{"edge": 1, "ratios": [0.3]}, {"edge": 1, "ratios": [0.5]}]},
        {"internal_shapes": [{"points": _PANEL, "closed": "false"}]},
        {"freeze": "false"},
        {"fabric_index": True},
        {"mesh_type": "unknown"},
        {"layer": 1.5},
    ],
)
def test_dry_run_rejects_malformed_pattern_fields(fields):
    with pytest.raises(GarmentDSLCompileError):
        compile_garment_batch(
            {"dry_run": True, "patterns": [dict(name="A", points=_PANEL, **fields)]}
        )


def test_reference_cannot_shadow_another_pattern_name():
    with pytest.raises(GarmentDSLCompileError, match="conflicts"):
        compile_garment_batch(
            {
                "patterns": [
                    dict(ref="front", name="A", points=_PANEL),
                    dict(ref="A", name="B", points=_PANEL),
                ]
            }
        )


def test_open_internal_line_accepts_two_points():
    shape = dict(points=[[10, 10], [80, 80]], closed=False)
    result = compile_garment_batch(
        {"patterns": [dict(name="A", points=_PANEL, internal_shapes=[shape])]}
    )
    assert result.bridge_payload["patterns"][0]["internal_shapes"] == [shape]
