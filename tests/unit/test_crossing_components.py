"""Localization of proper crossings in synthetic, unwelded OBJ exports."""

import importlib

from md_mcp_server.vision.crossings import crossings, thin_mesh


def _mesh(tmp_path, vertices, faces):
    path = tmp_path / "cloth.obj"
    path.write_text(
        "".join(f"v {x} {y} {z}\n" for x, y, z in vertices)
        + "".join(f"f {a} {b} {c}\n" for a, b, c in faces)
    )
    return thin_mesh(path)


BASE = [(0, 0, 0), (12, 0, 0), (0, 12, 0), (2, 2, -2), (2, 2, 2), (4, 2, 0)]
FACES = [(1, 2, 3), (4, 5, 6)]


def test_components_use_indices_and_follow_unhit_faces(tmp_path):
    # Vertex 7 coincides with vertex 6. It is a distinct OBJ vertex until joined.
    vertices = BASE + [BASE[-1]]
    a = _mesh(tmp_path, vertices, [*FACES, (1, 2, 7)])
    b = _mesh(tmp_path, vertices, [*FACES, (1, 2, 7), (1, 4, 6)])
    for mesh, within, labels in [(a, 0, [1, 4]), (b, 1, [1, 1])]:
        report = crossings(mesh, components=True)
        assert report["triangle_pairs"] == 1
        assert report["within_component_pairs"] == within
        assert report["between_component_pairs"] == 1 - within
        assert report["component_pairs"] == [
            dict(
                components=labels,
                triangle_pairs=1,
                bounds_mm=[[2, 2], [2, 2], [0, 0]],
                examples_mm=[[2, 2, 0]],
            )
        ]
        assert not report["component_pairs_truncated"]
        assert report == crossings(mesh[::-1], components=True)


def test_witnesses_cover_distant_hits_and_dont_depend_on_face_order(tmp_path):
    vertices = [(0, 0, 0), (200, 0, 0), (0, 10, 0), (4, 2, 0)]
    faces = [(1, 2, 3)]
    for x in [*range(2, 24), 120]:
        vertices.extend([(x, 2, -2), (x, 2, 2)])
        faces.append((len(vertices) - 1, len(vertices), 4))
    cloth = _mesh(tmp_path, vertices, faces)
    report = crossings(cloth, components=True)
    assert report == crossings(cloth[::-1], components=True)
    assert report["triangle_pairs"] == report["between_component_pairs"] == 23
    assert len(report["examples_mm"]) == 12 and [120, 2, 0] in report["examples_mm"]
    (pair,) = report["component_pairs"]
    assert pair["bounds_mm"] == [[2, 120], [2, 2], [0, 0]]
    assert pair["triangle_pairs"] == 23 and pair["components"] == [1, 4]
    assert len(pair["examples_mm"]) == 3 and [120, 2, 0] in pair["examples_mm"]


def test_pair_summary_limits_keep_exact_totals(tmp_path, monkeypatch):
    vertices, faces = [], []
    for group in range(10):
        offset = len(vertices)
        vertices.extend((x + group * 30, y, z) for x, y, z in BASE)
        faces.append((1 + offset, 2 + offset, 3 + offset))
        faces.extend([(4 + offset, 5 + offset, 6 + offset)] * (group + 1))
    mesh = _mesh(tmp_path, vertices, faces)
    result = crossings(mesh, components=True)
    assert result["triangle_pairs"] == result["between_component_pairs"] == 55
    assert result["component_pairs_truncated"]
    assert [r["triangle_pairs"] for r in result["component_pairs"]] == list(range(10, 2, -1))
    module = importlib.import_module("md_mcp_server.vision.crossings")
    monkeypatch.setattr(module, "_MAX_GROUPS", 5)
    overflow = crossings(mesh, components=True)
    assert overflow == dict(result, component_pairs=[])


def test_no_component_scan_for_clean_legacy_or_avatar_queries(tmp_path, monkeypatch):
    module = importlib.import_module("md_mcp_server.vision.crossings")

    def unexpected(*_):
        raise AssertionError("unexpected topology traversal")

    monkeypatch.setattr(module, "_component_labels", unexpected)
    mesh = _mesh(tmp_path, BASE, FACES)
    for cloth in [[], mesh[:1]]:
        result = crossings(cloth, components=True)
        assert result["triangle_pairs"] == result["within_component_pairs"] == 0
        assert result["between_component_pairs"] == 0
        assert result["examples_mm"] == result["component_pairs"] == []
    legacy = dict(triangle_pairs=1, examples_mm=[[2, 2, 0]])
    assert crossings(mesh) == legacy
    # Separate export numbering can overlap. It is not evidence of connectivity.
    avatar = _mesh(tmp_path, BASE[3:], FACES[:1])
    assert crossings(mesh[:1], avatar, components=True) == legacy
