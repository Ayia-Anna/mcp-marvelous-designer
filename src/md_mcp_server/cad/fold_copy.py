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

from pydantic import BaseModel, ConfigDict, Field

from .._plugin.md_bridge.policy import SecurityPolicy

VERSION = (2025, 1, 107)
_MAX_FILE = 96 * 1024 * 1024
_MAX_EXPANDED = 2 * _MAX_FILE
_MAX_ENTRIES = 512
_MAX_LINES = 4096


class LineAngle(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    index: int = Field(ge=0, lt=_MAX_LINES)
    expected_angle: int = Field(ge=0, le=360)
    angle: int = Field(ge=0, le=360)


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


def _changes(pac, edits):
    editor = _Record(pac, 0, len(pac)).mapping()["mapPatternEditor"].mapping()
    patterns = editor["mapPatternList"].mapping()["listPattern"].records(512)
    by_name = {}
    for record in patterns:
        pattern = record.mapping()
        label = pattern["mapElement"].mapping()["qsNameUTF8"].raw(15, 1024).decode("utf8")
        by_name.setdefault(label, []).append(pattern["listInnerShape"])
    seen = set()
    patches = {}
    for edit in edits:
        name = edit.pattern_name
        if name in seen or len(by_name.get(name, [])) != 1:
            raise ValueError(f"Missing, repeated or ambiguous pattern {name!r}.")
        seen.add(name)
        lines = by_name[name][0].records(_MAX_LINES)
        if edit.expected_line_count != len(lines):
            raise ValueError(f"Internal shape count mismatch for {name!r}.")
        for line in edit.lines:
            if line.index >= len(lines):
                raise ValueError(f"Unknown internal shape {line.index} in {name!r}.")
            shape = lines[line.index].mapping()
            if shape["bHole"].raw(1, 1) != b"\0" or shape["bButtonShape"].raw(1, 1) != b"\0":
                raise ValueError("Holes and button shapes cannot receive a fold.")
            slot = shape["fInnerRestSineAngle"]
            if slot.start in patches:
                raise ValueError("Repeated fold index.")
            (sine,) = struct.unpack("<f", slot.raw(6, 4))
            if not -1 <= sine <= 1 or abs(sine - _sine(line.expected_angle)) > 5e-7:
                raise ValueError(f"Old angle mismatch for {name!r}, internal shape {line.index}.")
            patches[slot.start] = struct.pack("<f", _sine(line.angle))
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
    if source.stat().st_size > _MAX_FILE:
        raise ValueError("Source project exceeds fold copy budget.")
    with source.open("rb") as inp:
        data = inp.read(_MAX_FILE + 1)
    if len(data) > _MAX_FILE:
        raise ValueError("Source project exceeds fold copy budget.")
    digest = hashlib.sha256(data)
    if seam:
        digest.update(b"seam-copy\0" + struct.pack("<I", expected_group_count))
    digest.update(
        json.dumps(
            [str(source), str(target), [e.model_dump() for e in edits]],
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
    except (
        KeyError,
        struct.error,
        zlib.error,
        BadZipFile,
        NotImplementedError,
        RuntimeError,
    ) as exc:
        raise ValueError("Unsupported or damaged native project.") from exc
    if not dry_run:
        if policy.project_path("project.save", output_path) != target:
            raise StaleFoldPreview("Output directory changed. Preview again.")
        # Use exclusive publication on the same volume. Never replace existing files.
        with TemporaryDirectory(dir=target.parent) as folder:
            staged = Path(folder) / "project.zprj"
            staged.write_bytes(output)
            if staged.read_bytes() != output:
                raise OSError("Could not verify staged project.")
            os.link(staged, target)
    result = dict(
        dry_run=dry_run,
        preview_id=signature,
        source_path=str(source),
        output_path=str(target),
        edits=[e.model_dump() for e in edits],
        verified_slots=len(patches),
        created=not dry_run,
        experimental=True,
        md_verified=False,
        guidance="Check the zero-based internal shape order. Open the new copy with md_open_project, inspect the angles and md_capture_views, then test simulation. Saved thumbnails and 3D positions are unchanged.",
    )
    if seam:
        result.update(
            expected_group_count=expected_group_count,
            guidance="Verify each group against native_seams in md_capture_views. Open the new copy with md_open_project, check Turned again, then test simulation. Saved thumbnails and positions are unchanged.",
        )
    return result
