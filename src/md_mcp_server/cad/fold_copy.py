"""Bounded, preview-gated offline edits in a fresh MD 2025.1.107 copy."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import stat
import struct
import zlib
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .._plugin.md_bridge.policy import SecurityPolicy

VERSION = (2025, 1, 107)
_MAX_FILE = 96 * 1024 * 1024
_MAX_EXPANDED = 2 * _MAX_FILE
_MAX_ENTRIES = 512
_MAX_LINES = 4096
_NATIVE_ERRORS = (KeyError, struct.error, zlib.error, BadZipFile, NotImplementedError, RuntimeError)


class InternalElastic(BaseModel):
    """Ratios are fractions of the original length, including when disabled."""

    model_config = ConfigDict(extra="forbid", strict=True)
    expected_enabled: bool
    expected_ratio: float = Field(ge=0.01, le=1)
    enabled: bool
    ratio: float = Field(ge=0.01, le=1)


class LineAngle(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    index: int = Field(ge=0, lt=_MAX_LINES)
    expected_angle: int | None = Field(default=None, ge=0, le=360)
    angle: int | None = Field(default=None, ge=0, le=360)
    elastic: InternalElastic | None = None

    @model_validator(mode="after")
    def check_properties(self):
        if (self.expected_angle is None) != (self.angle is None):
            raise ValueError("Supply both expected_angle and angle.")
        if self.angle is None and self.elastic is None:
            raise ValueError("Supply an angle change, an elastic change or both.")
        return self


class FoldEdit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    pattern_name: str = Field(min_length=1, max_length=256)
    expected_line_count: int = Field(ge=1, le=_MAX_LINES)
    lines: list[LineAngle] = Field(min_length=1, max_length=_MAX_LINES)


class SeamEdit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    index: int = Field(ge=0, lt=_MAX_LINES)
    expected_name: str = Field(min_length=1, max_length=256)
    expected_pair_count: int = Field(ge=1, le=_MAX_LINES)
    expected_turned: bool
    turned: bool


class StaleFoldPreview(ValueError):
    pass


@dataclass(frozen=True)
class _Record:
    """A bounded slice of a tagged, length-prefixed record. No generic object loading."""

    data: bytes
    start: int
    size: int
    kind: int = 22

    def child(self, offset, size, kind):
        if offset < self.start or offset + size > self.start + self.size:
            raise ValueError("Field outside containing record.")
        return _Record(self.data, offset, size, kind)

    def raw(self, kind, limit):
        if self.kind != kind or self.size > limit:
            raise ValueError("Unexpected native property type or size.")
        return self.data[self.start : self.start + self.size]

    def mapping(self):
        if self.kind != 22 or not self.size:
            raise ValueError("Expected a native map.")
        n = self.data[self.start]
        header = self.start + 1
        cursor = header + 6 * n
        self.child(header, 6 * n, 0)
        sizes = struct.unpack_from(f"<{n}I", self.data, header + 2 * n)
        fields = {}
        for i, size in enumerate(sizes):
            length = self.data[header + i]
            tag = self.data[header + n + i]
            key = self.child(cursor, length, 0).raw(0, 255).decode("ascii")
            if not key or key in fields:
                raise ValueError("Ambiguous native property.")
            cursor += length
            fields[key] = self.child(cursor, size, tag)
            cursor += size
        if cursor != self.start + self.size:
            raise ValueError("Native record size mismatch.")
        return fields

    def records(self, limit):
        if self.kind != 20 or self.size < 4:
            raise ValueError("Expected a native record list.")
        (n,) = struct.unpack_from("<I", self.data, self.start)
        if n == 0 and self.size == 4:
            return []
        if not 0 < n <= limit or self.size < 5 + 4 * n or self.data[self.start + 4] != 22:
            raise ValueError("Unsupported native record list.")
        sizes = struct.unpack_from(f"<{n}I", self.data, self.start + 5)
        cursor = self.start + 5 + 4 * n
        items = []
        for size in sizes:
            items.append(self.child(cursor, size, 22))
            cursor += size
        if cursor != self.start + self.size:
            raise ValueError("Native list size mismatch.")
        return items


def _sine(angle):
    return math.sin(math.radians((angle - 180) / 2))


def _elastic_fields(shape):
    # One distinct endpoint pair and exactly one straight segment certify an open line.
    points = shape["listPoint"].records(_MAX_LINES)
    segments = shape["listLine"].records(_MAX_LINES)
    if (
        len(points) != 2
        or len(segments) != 1
        or ("bClosed" in shape and shape["bClosed"].raw(1, 1) != b"\0")
        or ("bPartialPropertyExist" in shape and shape["bPartialPropertyExist"].raw(1, 1) != b"\0")
    ):
        raise ValueError("Elastic requires one open straight internal segment.")
    segment = segments[0].mapping()
    if (
        segment["iLineType"].raw(4, 4) != struct.pack("<i", 0)
        or segment["uiStartPointIndex"].raw(5, 4) != struct.pack("<I", 0)
        or segment["uiEndPointIndex"].raw(5, 4) != struct.pack("<I", 1)
        or segment["bEditable"].raw(1, 1) != b"\1"
        or segment["bLockState"].raw(1, 1) != b"\0"
    ):
        raise ValueError("Expected an editable straight line from point zero to one.")
    ends = [struct.unpack("<ff", p.mapping()["v2Position"].raw(10, 8)) for p in points]
    if ends[0] == ends[1] or not all(math.isfinite(v) for point in ends for v in point):
        raise ValueError("Invalid internal line endpoints.")
    (strength,) = struct.unpack("<f", segment["fRubberBandK"].raw(6, 4))
    if not math.isfinite(strength) or strength <= 0:
        raise ValueError("Cannot verify the existing elastic strength.")
    return segment["bRubberBand"], segment["fRubberBandRatio"], strength


def _elastic_changes(shape, edit: InternalElastic):
    flag, ratio, _ = _elastic_fields(shape)
    if flag.raw(1, 1) != bytes([edit.expected_enabled]) or ratio.raw(6, 4) != struct.pack(
        "<f", edit.expected_ratio
    ):
        raise ValueError("Old internal elastic state or ratio mismatch.")
    return {flag.start: bytes([edit.enabled]), ratio.start: struct.pack("<f", edit.ratio)}


def _internal_records(pac):
    editor = _Record(pac, 0, len(pac)).mapping()["mapPatternEditor"].mapping()
    patterns = editor["mapPatternList"].mapping()["listPattern"].records(512)
    by_name = {}
    for record in patterns:
        pattern = record.mapping()
        label = pattern["mapElement"].mapping()["qsNameUTF8"].raw(15, 1024).decode("utf8")
        # Buttons can occur among fabric pieces. Retain names for ambiguity checks.
        by_name.setdefault(label, []).append(pattern.get("listInnerShape"))
    return by_name


def _internal_lines(by_name, name):
    matches = by_name.get(name, [])
    if len(matches) != 1 or matches[0] is None:
        raise ValueError(f"Missing or ambiguous pattern {name!r}.")
    return matches[0].records(_MAX_LINES)


def _internal_shape(lines, index):
    if not 0 <= index < len(lines):
        raise ValueError(f"Unknown internal shape {index}.")
    shape = lines[index].mapping()
    if shape["bHole"].raw(1, 1) != b"\0" or shape["bButtonShape"].raw(1, 1) != b"\0":
        raise ValueError("Holes and button shapes are unsupported.")
    return shape


def _changes(pac, edits):
    by_name = _internal_records(pac)
    seen = set()
    patches = {}
    for edit in edits:
        name = edit.pattern_name
        if name in seen:
            raise ValueError(f"Repeated pattern {name!r}.")
        seen.add(name)
        lines = _internal_lines(by_name, name)
        if edit.expected_line_count != len(lines):
            raise ValueError(f"Internal shape count mismatch for {name!r}.")
        indices = set()
        for line in edit.lines:
            if line.index in indices:
                raise ValueError("Repeated internal shape index.")
            indices.add(line.index)
            shape = _internal_shape(lines, line.index)
            if line.angle is not None:
                slot = shape["fInnerRestSineAngle"]
                (sine,) = struct.unpack("<f", slot.raw(6, 4))
                if not -1 <= sine <= 1 or abs(sine - _sine(line.expected_angle)) > 5e-7:
                    raise ValueError(
                        f"Old angle mismatch for {name!r}, internal shape {line.index}."
                    )
                patches[slot.start] = struct.pack("<f", _sine(line.angle))
            if line.elastic is not None:
                patches.update(_elastic_changes(shape, line.elastic))
    return patches


def _check_boundary(line):
    # MD can report Turned for internal sewing even when the stored flag is false.
    if "uiShapeIndex" in line or line["uiDepth"].raw(5, 4) != struct.pack("<I", 1):
        raise ValueError("Only contour-to-contour seam groups are supported.")


def _seam_changes(pac, edits, expected_group_count):
    editor = _Record(pac, 0, len(pac)).mapping()["mapPatternEditor"].mapping()
    key = "mapSeamLinePairGroup"
    first, mirror = editor[key], editor[key + "WithHalfSymmetry"]
    if first.raw(22, _MAX_FILE) != mirror.raw(22, _MAX_FILE):
        raise ValueError("Seam mirrors differ; cannot establish correspondence.")
    patches = {}
    for branch in (first, mirror):
        groups = branch.mapping()["listSeamLinePairGroup"].records(_MAX_LINES)
        if len(groups) != expected_group_count:
            raise ValueError("Seam group count mismatch.")
        names = [
            g.mapping()["mapElement"].mapping()["qsNameUTF8"].raw(15, 1024).decode("utf8")
            for g in groups
        ]
        if len(set(names)) != len(names) or any(not name.strip() for name in names):
            raise ValueError("Missing or ambiguous seam name.")
        for edit in edits:
            index = edit.index
            if index >= len(groups) or names[index] != edit.expected_name:
                raise ValueError(f"Seam group index/name mismatch at {index}.")
            if edit.expected_turned == edit.turned:
                raise ValueError("Turned must change.")
            group = groups[index].mapping()
            pairs = group["mapSeamLinePairList"].mapping()["listSeamLinePair"].records(_MAX_LINES)
            if len(pairs) != edit.expected_pair_count:
                raise ValueError(f"Seam pair count mismatch at {index}.")
            fields = [group["mapSeamLinePairProperty"].mapping()]
            for pair in pairs:
                item = pair.mapping()
                for side in ("mapSeamLine0", "mapSeamLine1"):
                    _check_boundary(item[side].mapping()["mapParamLine"].mapping())
                fields.append(item)
            for side in ("listParamLineGroup0", "listParamLineGroup1"):
                lines = group[side].records(_MAX_LINES)
                if not lines:
                    raise ValueError("Missing seam group contour.")
                for line in lines:
                    _check_boundary(line.mapping())
            for item in fields:
                flag = item["bOffsetOnBoundary"]
                if flag.start in patches:
                    raise ValueError("Repeated seam group index.")
                if flag.raw(1, 1) != bytes([edit.expected_turned]):
                    raise ValueError(f"Turned state mismatch at seam group {index}.")
                patches[flag.start] = bytes([edit.turned])
    return patches


def _archive_start(data, container):
    if len(data) < 100 or data[:16] != (f" {container}       CLO ").encode("ascii"):
        raise ValueError(f"Expected native {container} header.")
    (version,) = struct.unpack_from("<I", data, 16)
    start, size = struct.unpack_from("<II", data, 32)
    if (
        version != 11
        or start + size != len(data)
        or size < 22
        or data[start : start + 4] != b"PK\x03\x04"
    ):
        raise ValueError("Unsupported project container layout.")
    # The product version follows two variable-length strings.
    (author_len,) = struct.unpack_from("<I", data, 64)
    (product_len,) = struct.unpack_from("<I", data, 80 + author_len)
    offset = 84 + author_len + product_len
    if offset + 12 > start or struct.unpack_from("<III", data, offset) != VERSION:
        raise ValueError("Only files saved in MD 2025.1.107 are supported.")
    # Reject split, ZIP64 and oversized directories before building a ZipFile.
    magic, disk, other, count, total, length, pos, comment = struct.unpack_from(
        "<4s4H2IH", data, len(data) - 22
    )
    if (
        magic != b"PK\x05\x06"
        or disk
        or other
        or comment
        or count != total
        or not 1 <= count <= _MAX_ENTRIES
        or length > 1024 * 1024
        or pos + length + 22 != size
    ):
        raise ValueError("Unsupported embedded ZIP directory.")
    return start


def _member(data, container, suffix, replacement=None):
    """Read a single expected member, or rebuild in memory without extracting paths."""
    start = _archive_start(data, container)
    with ZipFile(io.BytesIO(data[start:])) as archive:
        entries = archive.infolist()
        if len(entries) > _MAX_ENTRIES or sum(e.file_size for e in entries) > _MAX_EXPANDED:
            raise ValueError("Archive exceeds fold copy budget.")
        targets = []
        for e in entries:
            # Only ordinary deflate options, data descriptors and UTF-8 names.
            if (
                e.flag_bits & ~0x80E
                or e.compress_type not in (ZIP_DEFLATED, ZIP_STORED)
                or e.file_size > _MAX_FILE
                or stat.S_ISLNK(e.external_attr >> 16)
                or e.orig_filename != e.filename
                or any(c in e.filename for c in "/\\:")
                or e.filename in (".", "..")
            ):
                raise ValueError("Unsupported path, size, compression or protected archive entry.")
            if e.filename.lower().endswith(suffix):
                targets.append(e)
        if len(targets) != 1:
            raise ValueError(f"Expected exactly one {suffix} member.")
        if replacement is None:
            return archive.read(targets[0])
        out = io.BytesIO()
        with ZipFile(out, "w", allowZip64=False) as writer:
            for e in entries:
                writer.writestr(copy(e), replacement if e is targets[0] else archive.read(e))
                if out.tell() + start > _MAX_FILE:
                    raise ValueError("Rebuilt archive exceeds fold copy budget.")
        payload = out.getvalue()
        if len(payload) + start > _MAX_FILE:
            raise ValueError("Rebuilt project exceeds fold copy budget.")
        return data[:36] + struct.pack("<I", len(payload)) + data[40:start] + payload


def _parts(data):
    zpac = _member(data, "ZPRJ", ".zpac")
    return zpac, _member(zpac, "ZPAC", ".pac")


def _read_project(source):
    if source.stat().st_size > _MAX_FILE:
        raise ValueError("Source project exceeds fold copy budget.")
    with source.open("rb") as inp:
        data = inp.read(_MAX_FILE + 1)
    if len(data) > _MAX_FILE:
        raise ValueError("Source project exceeds fold copy budget.")
    return data


def inspect_internal_elastic(
    policy: SecurityPolicy, source_path: str, pattern_name: str, indices: list[int]
):
    if not pattern_name.strip() or len(pattern_name) > 256:
        raise ValueError("Supply one exact pattern name.")
    if (
        not 1 <= len(indices) <= 64
        or any(type(i) is not int or not 0 <= i < _MAX_LINES for i in indices)
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("Specify 1..64 distinct zero-based internal shape indices.")
    source = policy.project_path("project.open", source_path)
    result = []
    try:
        _, pac = _parts(_read_project(source))
        lines = _internal_lines(_internal_records(pac), pattern_name)
        for index in indices:
            flag, ratio, strength = _elastic_fields(_internal_shape(lines, index))
            raw_flag = flag.raw(1, 1)
            raw_ratio = ratio.raw(6, 4)
            (value,) = struct.unpack("<f", raw_ratio)
            # Shorten common decimals only if they reproduce the exact stored float32.
            rounded = round(value, 6)
            if struct.pack("<f", rounded) == raw_ratio:
                value = rounded
            if raw_flag not in (b"\0", b"\1") or not 0.01 <= value <= 1:
                raise ValueError(f"Unsupported elastic state at internal shape {index}.")
            result.append(
                dict(
                    index=index,
                    expected_enabled=raw_flag == b"\1",
                    expected_ratio=value,
                    strength=strength,
                )
            )
    except _NATIVE_ERRORS as exc:
        raise ValueError("Unsupported or damaged native project.") from exc
    return dict(pattern_name=pattern_name, expected_line_count=len(lines), lines=result)


def _rewrite(data, zpac, pac, patches):
    edited = bytearray(pac)
    for pos, value in patches.items():
        edited[pos : pos + len(value)] = value
    inner = _member(zpac, "ZPAC", ".pac", bytes(edited))
    output = _member(data, "ZPRJ", ".zpac", inner)
    if _parts(output)[1] != edited:
        raise ValueError("Native fold copy round-trip mismatch.")
    return output


def prepare_fold_copy(
    policy: SecurityPolicy,
    source_path: str,
    output_path: str,
    edits: list[FoldEdit],
    dry_run: bool = True,
    preview_id: str | None = None,
):
    if not 1 <= len(edits) <= 128 or sum(len(item.lines) for item in edits) > _MAX_LINES:
        raise ValueError("Use 1..128 patterns and at most 4096 edits.")
    return _prepare_copy(policy, source_path, output_path, edits, dry_run, preview_id)


def prepare_seam_copy(
    policy: SecurityPolicy,
    source_path: str,
    output_path: str,
    expected_group_count: int,
    edits: list[SeamEdit],
    dry_run: bool = True,
    preview_id: str | None = None,
):
    if (
        type(expected_group_count) is not int
        or not 1 <= len(edits) <= expected_group_count <= _MAX_LINES
        or sum(e.expected_pair_count for e in edits) > _MAX_LINES
    ):
        raise ValueError("Use 1..4096 seam groups and at most 4096 selected pairs.")
    return _prepare_copy(
        policy, source_path, output_path, edits, dry_run, preview_id, expected_group_count
    )


def _prepare_copy(
    policy, source_path, output_path, edits, dry_run, preview_id, expected_group_count=None
):
    seam = expected_group_count is not None
    source = policy.project_path("project.open", source_path)
    target = policy.project_path("project.save", output_path, preflight=True)
    if target.exists():
        raise FileExistsError("Choose a new output path.")
    data = _read_project(source)
    digest = hashlib.sha256(data)
    if seam:
        digest.update(b"seam-copy\0" + struct.pack("<I", expected_group_count))
    planned = [e.model_dump(exclude_none=True) for e in edits]
    digest.update(
        json.dumps(
            [str(source), str(target), planned],
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    )
    signature = digest.hexdigest()
    if not dry_run and preview_id != signature:
        raise StaleFoldPreview("Preview this exact project, target and set of edits first.")
    try:
        zpac, pac = _parts(data)
        patches = _seam_changes(pac, edits, expected_group_count) if seam else _changes(pac, edits)
        if not dry_run:
            output = _rewrite(data, zpac, pac, patches)
    except _NATIVE_ERRORS as exc:
        raise ValueError("Unsupported or damaged native project.") from exc
    if not dry_run:
        _publish_copy(policy, output_path, target, output)
    result = dict(
        dry_run=dry_run,
        preview_id=signature,
        source_path=str(source),
        output_path=str(target),
        edits=planned,
        verified_slots=len(patches),
        created=not dry_run,
        experimental=True,
        md_verified=False,
        guidance="Check the zero-based internal shape order. Open the new copy with md_open_project, inspect edited angles and elastic settings in MD, then capture views and test simulation. Saved thumbnails and 3D positions are unchanged.",
    )
    if seam:
        result.update(
            expected_group_count=expected_group_count,
            guidance="Verify each group against native_seams in md_capture_views. Open the new copy with md_open_project, check Turned again, then test simulation. Saved thumbnails and positions are unchanged.",
        )
    return result


def _publish_copy(policy, output_path, target, output):
    if policy.project_path("project.save", output_path) != target:
        raise StaleFoldPreview("Output directory changed. Preview again.")
    # Use exclusive publication on the same volume. Never replace existing files.
    with TemporaryDirectory(dir=target.parent) as folder:
        staged = Path(folder) / "project.zprj"
        staged.write_bytes(output)
        if staged.read_bytes() != output:
            raise OSError("Could not verify staged project.")
        os.link(staged, target)
