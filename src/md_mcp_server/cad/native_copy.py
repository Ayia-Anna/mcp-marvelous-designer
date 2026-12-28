"""Preview and publish a bounded set of changes to a fresh, editable project."""

import hashlib
import json
import math
import struct
from bisect import bisect_right
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..vision.crossings import cross, crossings, sub
from .fold_copy import (
    _MAX_LINES,
    _NATIVE_ERRORS,
    StaleFoldPreview,
    _parts,
    _publish_copy,
    _read_project,
    _Record,
    _rewrite,
)
from .native_properties import PatternProperties, inspect_properties, property_changes
from .native_seams import inspect_seams, seam_changes
from .panel_surface import FollowPanel, LocalOffset, MaterialSurface, Placement, map_panel
from .spatial import bounds


class NativeEdit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    pattern_name: str = Field(min_length=1, max_length=256)
    placement: Placement | None = None
    properties: PatternProperties | None = None
    clearance_mm: float | None = Field(default=None, ge=0, le=100, allow_inf_nan=False)
    max_push_mm: float | None = Field(default=None, gt=0, le=200, allow_inf_nan=False)

    @model_validator(mode="after")
    def valid(self):
        if not self.pattern_name.strip() or (self.properties is None and self.placement is None):
            raise ValueError("Supply a named placement or property edit.")
        if self.clearance_mm is not None and self.placement is None:
            raise ValueError("Clearance only applies to a new placement.")
        if self.clearance_mm is None and self.max_push_mm is not None:
            raise ValueError("max_push_mm needs clearance_mm.")
        return self


def _index(pac):
    editor = _Record(pac, 0, len(pac)).mapping()["mapPatternEditor"].mapping()
    patterns = editor["mapPatternList"].mapping()["listPattern"].records(512)
    entries = {}
    for item in patterns:
        p = item.mapping()
        label = p["mapElement"].mapping()["qsNameUTF8"].raw(15, 1024).decode("utf8")
        entries.setdefault(label, []).append(p)
    return entries


def _lookup(entries, name):
    matches = entries.get(name, [])
    if len(matches) != 1 or "mapFabricShape2D" not in matches[0]:
        raise ValueError(f"Select one uniquely named fabric panel, got {name!r}.")
    return matches[0]


def _bool(slot):
    raw = slot.raw(1, 1)
    if raw not in (b"\0", b"\1"):
        raise ValueError("Invalid cloth flag.")
    return bool(raw[0])


def _state(p):
    dynamics = p["mapPatternDynamics"].mapping()
    return dict(
        draped=_bool(p["bDraped"]),
        frozen=_bool(dynamics["bFreeze"]),
        solidified=_bool(dynamics["bSolidified"]),
        pinned=bool(p["listPin"].records(65536)),
    )


def _vertices(slot, n, size):
    data = slot.raw(15, 4 * n * size)
    if len(data) != 4 * n * size:
        raise ValueError("Native vertex array size mismatch.")
    points = list(struct.iter_unpack(f"<{size}f", data))
    if not all(abs(v) <= 1e7 for p in points for v in p):
        raise ValueError("Invalid or nonfinite native positions.")
    return points


@dataclass
class _Mesh:
    uv: list
    xyz: list
    faces: list

    @classmethod
    def read(cls, p, max_vertices=300000, max_faces=600000):
        m = p["mapFabricShape2D"].mapping()["mapMesh2D"].mapping()
        (n,) = struct.unpack("<I", m["uiVertexCount2D"].raw(5, 4))
        (nf,) = struct.unpack("<I", m["uiTriangleCount"].raw(5, 4))
        if not 3 <= n <= 300000 or not 1 <= nf <= 600000:
            raise ValueError("Unsupported panel mesh size.")
        if n > max_vertices or nf > max_faces:
            raise ValueError("Reduce the number or density of panels in one placement.")
        tri = m["baTri"].raw(15, 12 * nf)
        if len(tri) != 12 * nf:
            raise ValueError("Mismatched triangle count.")
        faces = list(struct.iter_unpack("<III", tri))
        if any(max(f) >= n or len(set(f)) != 3 for f in faces):
            raise ValueError("Invalid triangle index.")
        return cls(_vertices(m["baRest"], n, 2), _vertices(p["baPosition3D"], n, 3), faces)

    def report(self):
        return dict(
            vertices=len(self.uv),
            triangles=len(self.faces),
            material_bounds_mm=bounds(self.uv),
            world_bounds_mm=bounds(self.xyz),
        )

    def check(self):
        peak = 0
        for i, j, k in self.faces:
            a, b, c = self.xyz[i], self.xyz[j], self.xyz[k]
            if math.hypot(*cross(sub(b, a), sub(c, a))) < 1e-7:
                raise ValueError("Placement collapses a face. Change stations or clearance.")
            for s, t in ((i, j), (j, k), (k, i)):
                length = math.dist(self.uv[s], self.uv[t])
                if length < 1e-6:
                    raise ValueError("Collapsed material edge.")
                peak = max(peak, math.dist(self.xyz[s], self.xyz[t]) / length)
        if peak > 10:
            raise ValueError("Initial edge stretch exceeds 10x. Review stations and offsets.")
        return peak


def inspect_native(policy, source_path, pattern_names=None, include_seams=True):
    path = policy.project_path("project.open", source_path)
    try:
        _, pac = _parts(_read_project(path))
        entries = _index(pac)
        names = (
            pattern_names
            if pattern_names is not None
            else [
                name
                for name, group in entries.items()
                if any("mapFabricShape2D" in p for p in group)
            ]
        )
        if len(set(names)) != len(names) or len(names) > 128:
            raise ValueError("Select at most 128 distinct panel names.")
        reports = []
        budget = _MAX_LINES
        for name in names:
            p = _lookup(entries, name)
            info = inspect_properties(p)
            budget -= len(info["lines"])
            if budget < 0:
                raise ValueError("Inspect fewer panels per request.")
            reports.append(dict(pattern_name=name, **_state(p), **_Mesh.read(p).report(), **info))
        return dict(
            patterns=reports,
            seams=inspect_seams(pac) if include_seams else None,
            note="Read stored flags, not effective simulation constraints. Internal joins may display Turned in MD regardless of the stored flag.",
        )
    except _NATIVE_ERRORS as exc:
        raise ValueError("Unsupported or damaged native project.") from exc


def _ordered(edits):
    lookup = {e.pattern_name: e for e in edits}
    if len(lookup) != len(edits):
        raise ValueError("Combine changes for each pattern into one edit.")
    seen = set()
    visiting = set()

    def visit(e):
        name = e.pattern_name
        if name in visiting:
            raise ValueError("Cyclic panel attachment.")
        if name in seen:
            return
        visiting.add(name)
        if isinstance(e.placement, FollowPanel) and e.placement.host in lookup:
            yield from visit(lookup[e.placement.host])
        visiting.remove(name)
        seen.add(name)
        yield e

    for e in edits:
        yield from visit(e)


def _crossing_report(meshes, entries):
    """Include every moved panel and its explicit supporting surfaces, in one index space."""
    if not meshes:
        return None
    # Include settled layers even when only an outer group moves.
    # Do not load unseen groups before checking their budgets.
    omitted = []
    face_total = sum(len(m.faces) for m in meshes.values())
    vertex_total = sum(len(m.xyz) for m in meshes.values())
    for name, group in entries.items():
        if len(group) > 1:
            omitted.append(name)
            continue
        if name in meshes or "mapFabricShape2D" not in group[0]:
            continue
        p = group[0]
        if not _bool(p["bDraped"]):
            omitted.append(name)
            continue
        m = p["mapFabricShape2D"].mapping()["mapMesh2D"].mapping()
        (count,) = struct.unpack("<I", m["uiTriangleCount"].raw(5, 4))
        (size,) = struct.unpack("<I", m["uiVertexCount2D"].raw(5, 4))
        if count + face_total > 300000 or size + vertex_total > 350000:
            omitted.append(name)
            continue
        meshes[name] = _Mesh.read(p)
        face_total += count
        vertex_total += size
    names = list(meshes)
    if face_total > 300000:
        return dict(
            checked=False,
            patterns=names,
            reason="Preview exceeds the 300000 face diagnostic limit.",
        )
    tris = []
    offsets = []
    first = 0
    for mesh in meshes.values():
        offsets.append(first)
        for face in mesh.faces:
            ids = tuple(i + first for i in face)
            pts = tuple(mesh.xyz[i] for i in face)
            axes = list(zip(*pts, strict=True))
            box = tuple(min(a) for a in axes) + tuple(max(a) for a in axes)
            tris.append((ids, pts, box))
        first += len(mesh.xyz)
    try:
        report = crossings(tris, components=True)
    except ValueError as exc:
        return dict(checked=False, patterns=names, reason=str(exc))
    for row in report["component_pairs"]:
        row["patterns"] = [names[bisect_right(offsets, v - 1) - 1] for v in row["components"]]
    return dict(checked=True, patterns=names, omitted=omitted, **report)


def _plan(pac, edits, seams, skin, preview):
    entries = _index(pac)
    patches, groups = seam_changes(pac, seams)
    reports = []
    surfaces = {}
    selected = {}
    hosts = {e.placement.host for e in edits if isinstance(e.placement, FollowPanel)}
    remaining = 350000
    faces_left = 650000

    def read(p):
        nonlocal remaining, faces_left
        mesh = _Mesh.read(p, remaining, faces_left)
        remaining -= len(mesh.xyz)
        faces_left -= len(mesh.faces)
        return mesh

    for edit in _ordered(edits):
        name = edit.pattern_name
        p = _lookup(entries, name)
        info = dict(pattern_name=name)
        if edit.properties:
            changes, info["properties"] = property_changes(p, edit.properties)
            patches.extend(changes)
        spec = edit.placement
        if spec:
            state = _state(p)
            if state["pinned"] or state["frozen"] or state["solidified"]:
                raise ValueError(f"Refusing to move constrained panel {name!r}.")
            mesh = read(p)
            info.update(kind=spec.kind, previous=mesh.report(), was_draped=state["draped"])
            if isinstance(spec, FollowPanel):
                if spec.host not in surfaces:
                    host = _lookup(entries, spec.host)
                    if not _state(host)["draped"]:
                        raise ValueError(
                            "Place the support first or supply its placement in the same request."
                        )
                    base = read(host)
                    if preview:
                        selected[spec.host] = base
                    surfaces[spec.host] = MaterialSurface(base.uv, base.xyz, base.faces)
                mesh.xyz = surfaces[spec.host].follow(mesh.uv, spec)
            elif isinstance(spec, LocalOffset):
                if not state["draped"]:
                    raise ValueError("A local offset requires an already placed panel.")
                mesh.xyz = spec.apply(mesh.uv, mesh.xyz)
            else:
                mesh.xyz = map_panel(mesh.uv, spec)
            if edit.clearance_mm is not None:
                if skin is None:
                    raise ValueError("Supply the current avatar revision for clearance.")
                mesh.xyz, info["clearance"] = skin.clear(
                    mesh.xyz, mesh.faces, edit.clearance_mm, edit.max_push_mm or 35.0
                )
            raw = bytearray(12 * len(mesh.uv))
            for i, point in enumerate(mesh.xyz):
                struct.pack_into("<fff", raw, i * 12, *point)
            mesh.xyz = _vertices(_Record(raw, 0, len(raw), 15), len(mesh.uv), 3)
            info.update(placed=mesh.report(), max_edge_ratio=mesh.check())
            patches.extend([(p["baPosition3D"].start, bytes(raw)), (p["bDraped"].start, b"\1")])
            if preview:
                selected[name] = mesh
            if name in hosts:
                surfaces[name] = MaterialSurface(mesh.uv, mesh.xyz, mesh.faces)
        reports.append(info)
    end = 0
    for pos, data in sorted(patches):
        if pos < end or not data or pos + len(data) > len(pac):
            raise ValueError("Overlapping or invalid native slots.")
        end = pos + len(data)
    return dict(patches), reports, groups, _crossing_report(selected, entries)


def prepare_native(
    policy,
    source_path,
    output_path,
    edits,
    seams,
    dry_run=True,
    preview_id=None,
    capture=None,
    check_live=None,
):
    if (
        not (edits or seams)
        or len(edits) > 128
        or sum(len(e.properties.lines) for e in edits if e.properties) > _MAX_LINES
    ):
        raise ValueError("Use at most 128 panels, 4096 lines and 4096 seam groups.")
    source = policy.project_path("project.open", source_path)
    target = policy.project_path("project.save", output_path, preflight=True)
    if target.exists():
        raise FileExistsError("Choose a fresh output path.")
    data = _read_project(source)
    skin = None
    binding = None
    if any(e.clearance_mm is not None for e in edits):
        if not capture or not check_live:
            raise ValueError("Provide expected_revision for a clearance check.")
        skin, binding = capture()
    digest = hashlib.sha256(b"native-placement-v1\0")
    digest.update(data)
    digest.update(
        json.dumps(
            [
                str(source),
                str(target),
                binding,
                [e.model_dump() for e in edits],
                [s.model_dump() for s in seams],
            ],
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    )
    signature = digest.hexdigest()
    if not dry_run and signature != preview_id:
        raise StaleFoldPreview("Preview the same project, surface, target and edits first.")
    try:
        zpac, pac = _parts(data)
        patches, panels, groups, preview_hits = _plan(pac, edits, seams, skin, dry_run)
        if not patches:
            raise ValueError("All requested settings already match.")
        if not dry_run:
            output = _rewrite(data, zpac, pac, patches)
    except _NATIVE_ERRORS as exc:
        raise ValueError("Unsupported or damaged native project.") from exc
    if skin is not None:
        check_live()
    if not dry_run:
        if (
            policy.project_path("project.open", source_path) != source
            or _read_project(source) != data
        ):
            raise StaleFoldPreview("The source changed during placement.")
        _publish_copy(policy, output_path, target, output)
    return dict(
        dry_run=dry_run,
        preview_id=signature,
        source_path=str(source),
        output_path=str(target),
        verified_slots=len(patches),
        created=not dry_run,
        md_verified=False,
        experimental=True,
        patterns=panels,
        placement_crossings=preview_hits,
        seams=groups,
        clearance_revision=binding[1] if binding else None,
        guidance="Dry-run placement_crossings checks transverse intersections only on listed panels, including available settled layers. Check omitted names. Inspect pairs, world bounds, edge stretch, before/after and remaining_vertices. Local vertex clearance assumes outward normals. No collision or fit guarantee. Open the copy with md_open_project, check md_capture_views and md_check_surface_crossings before simulation and after release. Thumbnails are unchanged.",
    )
