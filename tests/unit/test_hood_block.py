"""Hood base alignment, orientation and support sharing."""

from collections import Counter

import pytest

from md_mcp_server.cad import compile_garment_batch
from md_mcp_server.cad.blocks import CATALOG, hood, neckline, upper
from md_mcp_server.cad.blocks.draft import Draft


def _body(**changes):
    d = Draft()
    params = {k: field.default for k, field in CATALOG["bodice"].fields.items()}
    params.update(neck_partition="both", front_neck_shape="round")
    params.update(changes)
    upper.bodice(d, params)
    neckline.partition(d, params)
    return d


@pytest.mark.parametrize(
    "neck,front,back,height,depth",
    [(115, 40, 10, 235, 192), (175, 78, 44, 370, 286), (208, 112, 30, 450, 285)],
)
def test_each_base_arc_fits_its_own_support(neck, front, back, height, depth):
    d = _body(neck_width=neck, front_neck_depth=front, back_neck_depth=back)
    d.metrics["front_neck"] = 1  # The actual curves supersede stale measurements.
    hood.add_hood(d, dict(hood_depth=depth, hood_height=height))
    compile_garment_batch(d.lower("Trial"))
    a, b = d.pieces["HoodR"], d.pieces["HoodL"]
    assert a.start == (0, 0)
    assert 0 < a.edges["neck_front"][-1][0] < d.metrics["hood_base_span"]
    assert a.edges["neck_back"][-1][1] == d.metrics["hood_nape_rise"] > 0
    assert a.edges["crown"][-1][1] == height
    assert d.metrics["hood_crown"] == pytest.approx(b.length("crown"))
    assert d.metrics["hood_face_opening"] == pytest.approx(2 * b.length("face"))
    for edge in a.edges:
        assert b.chain(edge) == [(-x, y) for x, y in reversed(a.chain(edge))]
    expected = [
        ("Front", "neck_r", "HoodR", "neck_front"),
        ("Front", "neck_l", "HoodL", "neck_front"),
        ("Back", "neck_l", "HoodR", "neck_back"),
        ("Back", "neck_r", "HoodL", "neck_back"),
    ]
    neck_total = 0
    for role, support, side, label in expected:
        assert (role, support, side, label, False, False) in d.joins
        length = d.pieces[role].length(support)
        assert d.pieces[side].length(label) == pytest.approx(length, abs=1e-6)
        neck_total += length
    assert d.metrics["hood_neck"] == pytest.approx(neck_total)
    assert not any("face" in join for join in d.joins)
    assert not d.shared_supports


def test_lining_returns_on_shell_without_closing_opening_or_resewing_body():
    d = _body()
    hood.add_hood(d, dict(hood_height=360, hood_depth=278, hood_lining=1))
    compile_garment_batch(d.lower("Trial"))
    counts = Counter(key for a, e, b, f, _, _ in d.joins for key in ((a, e), (b, f)))
    assert d.shared_supports == {
        (role, edge) for role in ("HoodR", "HoodL") for edge in ("neck_front", "neck_back")
    }
    assert {key for key, n in counts.items() if n > 1} == d.shared_supports
    assert all(counts[key] == 2 for key in d.shared_supports)
    for suffix in ("R", "L"):
        outer, lining = "Hood" + suffix, "HoodLining" + suffix
        assert (outer, "face", lining, "face", False, False) in d.joins
        for edge in d.pieces[lining].edges:
            assert counts[lining, edge] == 1
            assert d.pieces[lining].chain(edge) == [
                (-x, y) for x, y in reversed(d.pieces[outer].chain(edge))
            ]
    assert ("HoodLiningR", "crown", "HoodLiningL", "crown", False, False) in d.joins


@pytest.mark.parametrize(
    "change",
    [
        {"hood_lining": 2},
        {"hood_lining": True},
        {"hood_depth": float("nan")},
        {"hood_height": 0},
        {"hood_height": 40, "hood_depth": 500},
    ],
)
def test_invalid_hood_rejected_before_adding_seams(change):
    d = _body()
    joins = list(d.joins)
    with pytest.raises(ValueError):
        hood.add_hood(d, dict(hood_height=350, hood_depth=290) | change)
    assert set(d.pieces) == {"Front", "Back"} and d.joins == joins


def test_missing_or_asymmetric_support_cannot_be_silently_mirrored():
    opts = dict(hood_height=360, hood_depth=278)
    with pytest.raises(ValueError, match="centre neck"):
        hood.add_hood(_body(neck_partition="front"), opts)
    d = _body()
    d.pieces["Front"].edges["neck_l"][0] = (-10, 300)
    with pytest.raises(ValueError, match="equal"):
        hood.add_hood(d, opts)


def test_standalone_pair_has_only_one_crown_seam_and_four_free_half_arcs():
    d = Draft()
    hood.standalone(d, dict(front_neck=312, back_neck=186, hood_height=360, hood_depth=280))
    compile_garment_batch(d.lower("Trial"))
    assert set(d.pieces) == {"HoodR", "HoodL"}
    assert d.joins == [("HoodR", "crown", "HoodL", "crown", False, False)]
    assert not d.shared_supports
    assert d.metrics["hood_neck"] == 498
    for p in d.pieces.values():
        assert p.length("neck_front") == pytest.approx(156)
        assert p.length("neck_back") == pytest.approx(93)
    a, b = d.pieces["HoodR"], d.pieces["HoodL"]
    assert a.chain("neck_front")[0] == b.chain("neck_front")[-1] == (0, 0)
    assert a.chain("neck_back")[-1] == a.chain("crown")[0]
    assert b.chain("neck_back")[0] == b.chain("crown")[-1]


def test_standalone_matches_attached_panels_at_the_same_support_lengths():
    attached = _body(neck_width=195, front_neck_depth=104, back_neck_depth=32)
    opts = dict(hood_height=335, hood_depth=255)
    hood.add_hood(attached, opts)
    separate = Draft()
    hood.standalone(
        separate,
        opts | {k: attached.metrics[k] for k in ("front_neck", "back_neck")},
    )
    for role, part in separate.pieces.items():
        for edge in part.edges:
            for actual, target in zip(
                part.chain(edge), attached.pieces[role].chain(edge), strict=True
            ):
                assert actual == pytest.approx(target)


@pytest.mark.parametrize(
    "change",
    [
        {"hood_lining": 1},
        {"front_neck": 0},
        {"back_neck": True},
        {"front_neck": float("inf")},
        {"hood_depth": float("nan")},
        {"hood_height": 60, "hood_depth": 500},
    ],
)
def test_standalone_rejects_invalid_geometry_and_reserved_attachments(change):
    d = Draft()
    with pytest.raises(ValueError):
        hood.standalone(
            d, dict(front_neck=310, back_neck=190, hood_height=350, hood_depth=270) | change
        )
    assert not d.pieces and not d.joins
