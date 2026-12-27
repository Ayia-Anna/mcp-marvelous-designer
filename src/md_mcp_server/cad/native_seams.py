"""Inspect native seams and plan fixed-width writes to a verified project copy."""

import math
import struct
from functools import lru_cache

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .fold_copy import _MAX_FILE, _MAX_LINES, _Record, _sine


class SeamProperties(BaseModel):
    """One zero-based seam group. Turned denotes its stored offset flag, even on internal joins."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    index: int = Field(ge=0, lt=_MAX_LINES)
    expected_name: str | None = Field(default=None, min_length=1, max_length=256)
    angle: float | None = Field(default=None, ge=0, le=360)
    bending_scale: float | None = Field(default=None, ge=0, le=10)
    turned: bool | None = None

    @model_validator(mode="after")
    def _has_changes(self):
        if self.angle is None and self.bending_scale is None and self.turned is None:
            raise ValueError("Supply a seam angle, bending scale or Turned flag.")
        return self


def _name(record):
    return record["mapElement"].mapping()["qsNameUTF8"].raw(15, 1024).decode("utf8")


def _index(field):
    return struct.unpack("<I", field.raw(5, 4))[0]


def _line_reader(editor):
    patterns = editor["mapPatternList"].mapping()["listPattern"].records(512)

    @lru_cache(maxsize=512)
    def pattern_info(index):
        if index >= len(patterns):
            raise ValueError("Unknown pattern in seam path.")
        pattern = patterns[index].mapping()
        return _name(pattern), pattern["mapShape2D"], pattern["listInnerShape"].records(_MAX_LINES)

    @lru_cache(maxsize=_MAX_LINES)
    def shape_info(index, internal):
        name, outline, inside = pattern_info(index)
        if internal is not None and internal >= len(inside):
            raise ValueError("Unknown internal shape in seam path.")
        shape = outline if internal is None else inside[internal]
        return name, len(shape.mapping()["listLine"].records(_MAX_LINES))

    def read(line):
        depth = _index(line["uiDepth"])
        if depth not in (1, 2) or ("uiShapeIndex" in line) != (depth == 2):
            raise ValueError("Unknown seam path depth.")
        pattern = _index(line["uiSelfIndex"])
        internal = _index(line["uiShapeIndex"]) if depth == 2 else None
        name, count = shape_info(pattern, internal)
        start, end = _index(line["uiStartIndex"]), _index(line["uiEndIndex"])
        if max(start, end) >= count:
            raise ValueError("Unknown segment in seam path.")
        return dict(
            pattern_name=name,
            pattern_index=pattern,
            internal_index=internal,
            start_edge=start,
            end_edge=end,
        )

    return read


def _state(fields):
    sine, scale, flag = fields
    angle = struct.unpack("<f", sine)[0]
    k = struct.unpack("<f", scale)[0]
    if not -1 <= angle <= 1 or not math.isfinite(k) or k < 0 or flag not in (b"\0", b"\1"):
        raise ValueError("Invalid native seam angle, scale or Turned flag.")
    degrees = 180 + 2 * math.degrees(math.asin(angle))
    if struct.pack("<f", _sine(round(degrees))) == sine:
        degrees = round(degrees)
    if struct.pack("<f", round(k, 6)) == scale:
        k = round(k, 6)
    return dict(angle=degrees, bending_scale=k, turned=bool(flag[0]))


def _slots(fields):
    return fields["fRestSineAngle"], fields["fBKScale"], fields["bOffsetOnBoundary"]


def _values(slots):
    angle, scale, flag = slots
    return angle.raw(6, 4), scale.raw(6, 4), flag.raw(1, 1)


def _plan(pac, edits):
    editor = _Record(pac, 0, len(pac)).mapping()["mapPatternEditor"].mapping()
    group_key = "mapSeamLinePairGroup"
    first, mirror = editor[group_key], editor[group_key + "WithHalfSymmetry"]
    # Identical maps imply identical record boundaries and relative offsets.
    if first.raw(22, _MAX_FILE) != mirror.raw(22, _MAX_FILE):
        raise ValueError("Seam mirrors differ. Symmetry correspondence cannot be verified.")
    delta = mirror.start - first.start
    groups = first.mapping()["listSeamLinePairGroup"].records(_MAX_LINES)
    read = _line_reader(editor)
    patches, rows = [], []
    remaining = _MAX_LINES
    for index in range(len(groups)) if edits is None else edits:
        if index >= len(groups):
            raise ValueError(f"Unknown seam group {index}.")
        group = groups[index].mapping()
        name = _name(group)
        pairs = group["mapSeamLinePairList"].mapping()["listSeamLinePair"].records(remaining)
        if not pairs:
            raise ValueError(f"Empty seam group {index}.")
        remaining -= len(pairs)
        sides = []
        for side in range(2):
            paths = group[f"listParamLineGroup{side}"].records(len(pairs))
            sides.append([read(line.mapping()) for line in paths])
        slots = [_slots(group["mapSeamLinePairProperty"].mapping())]
        values = _values(slots[0])
        before = _state(values)
        pair_paths = [set(), set()]
        for record in pairs:
            pair = record.mapping()
            slots.append(_slots(pair))
            if _values(slots[-1]) != values:
                raise ValueError(f"Seam pair properties disagree with group {index}.")
            for side in range(2):
                line = pair[f"mapSeamLine{side}"].mapping()["mapParamLine"].mapping()
                pair_paths[side].add(tuple(read(line).values()))
        if any(
            {tuple(path.values()) for path in paths} != pair_paths[s]
            for s, paths in enumerate(sides)
        ):
            raise ValueError(f"Seam pair paths disagree with group {index}.")
        row = dict(
            index=index,
            name=name,
            pair_count=len(pairs),
            sides=sides,
            internal=any(path["internal_index"] is not None for paths in sides for path in paths),
        )
        if edits is None:
            rows.append(row | before)
            continue
        edit = edits[index]
        if edit.expected_name is not None and edit.expected_name != name:
            raise ValueError(f"Unexpected seam group name at index {index}.")
        if (
            group["mapElement"].mapping()["bEditable"].raw(1, 1) != b"\1"
            or group["bEditLink"].raw(1, 1) != b"\0"
        ):
            raise ValueError(f"Locked or linked seam group {index}.")
        after = (
            values[0] if edit.angle is None else struct.pack("<f", _sine(edit.angle)),
            values[1] if edit.bending_scale is None else struct.pack("<f", edit.bending_scale),
            values[2] if edit.turned is None else bytes([edit.turned]),
        )
        for fields in slots:
            for field, old, new in zip(fields, values, after, strict=True):
                if old != new:
                    patches.extend([(field.start, new), (field.start + delta, new)])
        rows.append(row | dict(before=before, after=_state(after)))
    return patches, rows


def _checked_plan(pac, edits=None):
    try:
        return _plan(pac, edits)
    except (KeyError, struct.error) as exc:
        raise ValueError("Incomplete or unsupported native seam data.") from exc


def inspect_seams(pac: bytes) -> list[dict]:
    """Read both contour and internal groups. Host UI may override Turned on internal joins."""
    return _checked_plan(pac)[1]


def seam_changes(
    pac: bytes, edits: list[SeamProperties]
) -> tuple[list[tuple[int, bytes]], list[dict]]:
    """Validate requested groups, every included pair and both mirrors before returning patches."""
    if len(edits) > _MAX_LINES:
        raise ValueError("Too many seam groups.")
    selected = {edit.index: edit for edit in edits}
    if len(selected) != len(edits):
        raise ValueError("Repeated seam group index.")
    if not selected:
        return [], []
    return _checked_plan(pac, selected)
