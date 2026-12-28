import pytest

from md_mcp_server.cad.blocks import upper
from md_mcp_server.cad.blocks.darts import shoulder_darts
from md_mcp_server.cad.blocks.draft import Draft
from md_mcp_server.cad.geometry_validator import sample_spline


def _block(**options):
    dims = dict(
        chest=920,
        chest_ease=100,
        waist=760,
        waist_ease=60,
        shoulder_span=390,
        neck_width=160,
        armhole_depth=220,
        bodice_length=430,
        shoulder_drop=35,
        front_neck_depth=90,
        back_neck_depth=30,
    )
    d = Draft()
    upper.bodice(d, dims | options)
    return d


def test_zero_rounding_preserves_the_original_sparse_spline():
    original = _block()
    assert original.pieces["Front"].chain("arm_r") == [
        (255, 210),
        (213, 228.5),
        (190.2, 284),
        (195, 395),
    ]
    assert _block(underarm_rounding=0).lower("Test") == original.lower("Test")


@pytest.mark.parametrize(
    "params",
    [
        dict(
            front_back_balance=21,
            front_dart_intake=12,
            back_dart_intake=8,
            front_dart_length=110,
            back_dart_length=130,
            dart_spacing=140,
        ),
        dict(shoulder_span=490, armhole_depth=320, bodice_length=570),
        dict(shoulder_span=320, armhole_depth=132),
    ],
)
def test_rounding_preserves_stations_and_never_dips_below_the_pit(params):
    drafts = [_block(**params, underarm_rounding=t) for t in (0, 0.5, 1)]
    old = drafts[0].lower("Test")
    for d in drafts[1:]:
        out = d.lower("Test")
        assert out["edge_ids"] == old["edge_ids"]
        assert out["seams"] == old["seams"]
    for face, original in drafts[0].pieces.items():
        slopes = []
        for d in drafts:
            p = d.pieces[face]
            curve = p.chain("arm_r")
            for end in (0, -1):
                assert curve[end] == original.chain("arm_r")[end]
            assert p.chain("arm_l") == [(-x, y) for x, y in reversed(curve)]
            for edge in ("side_l", "side_r", "shoulder_l", "shoulder_r"):
                assert p.chain(edge) == original.chain(edge)
            (a, b), (x, y) = curve[:2]
            slopes.append((y - b) / (a - x))
            heights = [v for _, v in sample_spline(curve, 48)]
            assert heights == sorted(heights)
        assert slopes[0] > slopes[1] > slopes[2] >= 0
        assert slopes[2] <= 0.050001


def test_rounded_arcs_are_remeasured_individually_before_fitting_a_sleeve():
    d = _block(front_back_balance=20, underarm_rounding=1)
    shoulder_darts(
        d,
        dict(
            back_shoulder_intake=6,
            back_shoulder_length=108,
            back_shoulder_position=0.32,
            armhole_depth=220,
            dart_curve=0,
        ),
    )
    upper.sleeves(d, dict(upper_arm=290, arm_ease=60, cuff=225, sleeve_length=545))
    d.lower("Test")
    assert d.metrics["front_armhole"] != d.metrics["back_armhole"]
    for face in ("Front", "Back"):
        arc = d.pieces[face].length("arm_r")
        assert d.metrics[face.lower() + "_armhole"] == pytest.approx(arc)
        for sleeve in ("SleeveL", "SleeveR"):
            cap = d.pieces[sleeve].length("cap_" + face.lower())
            assert cap == pytest.approx(arc, abs=0.001)


@pytest.mark.parametrize("bad", [-0.1, 1.01, True, float("nan")])
def test_rounding_is_a_finite_fraction(bad):
    with pytest.raises(ValueError, match="underarm_rounding"):
        _block(underarm_rounding=bad)
