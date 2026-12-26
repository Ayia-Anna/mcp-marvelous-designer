"""Guarded operations for whole internal segments and assigned cloth textures."""

from __future__ import annotations

import math
import struct
from pathlib import Path

from .errors import (
    ERR_GEOMETRY_INVALID,
    ERR_SEAMLINE_TOPOLOGY_ERROR,
    ERR_UNSUPPORTED_CAPABILITY,
    BridgeMethodError,
)


def line_target(packet, pattern, child, edge):
    """Resolve a straight internal segment against current native line order."""
    try:
        name = pattern["name"]
        [panel] = [p for p in packet["PatternList"] if p["Name"] == name]
        if child is None:
            shape_id = panel["ID"]
            lengths = pattern["line_lengths_mm"]
            if not 0 <= edge < len(lengths):
                raise ValueError
            length = lengths[edge]
        else:
            if type(child) is not int or child < 0 or edge < 0:
                raise ValueError
            line = panel["InternalLineList"][child]
            if line.get("ShapeType") != 1 or line.get("IsClosed") is not False:
                raise ValueError
            shape_id = line["ID"]
            a, b = line["LineList"][edge]["PointList"]
            if any(q["PointType"] != "Straight" for q in (a, b)):
                raise ValueError
            length = math.dist(*[(q["Position"]["x"], q["Position"]["y"]) for q in (a, b)])
        if not shape_id or not math.isfinite(length) or length <= 0:
            raise ValueError
        return shape_id, length
    except (ValueError, TypeError, IndexError, KeyError) as exc:
        raise BridgeMethodError(
            ERR_SEAMLINE_TOPOLOGY_ERROR,
            "Check native pattern, open internal shape index and straight segment index in 2D readback.",
        ) from exc


def add_segment(api, a, ca, ea, b, cb, eb, da, db):
    if ca is None:
        return api.AddSeamlinePairGroup(a, ea, b, cb, eb, da, db)
    if cb is None:
        return api.AddSeamlinePairGroup(b, eb, a, ca, ea, db, da)
    return api.AddSeamlinePairGroup(a, ca, ea, b, cb, eb, da, db)


def verify_targets(packet, before, expected):
    try:
        groups = packet["SeamLinePairGroupList"]
        if len(groups) != before + len(expected):
            raise ValueError
        for group, pair in zip(groups[before:], expected, strict=True):
            if pair is None:
                continue
            [info] = group["PairList"]
            if sorted(pair) != sorted([info["First"]["ShapeID"], info["Second"]["ShapeID"]]):
                raise ValueError
    except (KeyError, ValueError, TypeError) as exc:
        raise BridgeMethodError(
            ERR_SEAMLINE_TOPOLOGY_ERROR,
            "Internal sewing targets differ from the verified selection.",
        ) from exc


def validate_texture(path):
    if (
        path.suffix.lower() != ".png"
        or not path.is_file()
        or not 32 < path.stat().st_size <= 32 * 1024**2
    ):
        raise ValueError("Expected a local PNG up to 32 MiB.")
    with path.open("rb") as f:
        header = f.read(24)
    if header[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" or not all(
        0 < v <= 8192 for v in struct.unpack(">II", header[16:])
    ):
        raise ValueError("Invalid PNG header or dimensions.")


def texture_handler(bridge):
    def handle(params):
        def execute(rev):
            idx = params.get("fabric_index")
            patterns = bridge._collect_patterns_snapshot()
            if (
                type(idx) is not int
                or idx < 0
                or not any(p["fabric_index"] == idx for p in patterns)
            ):
                raise BridgeMethodError(ERR_GEOMETRY_INVALID, "Choose an assigned fabric index.")
            try:
                path = bridge.policy.validate_read_path(params["path"], must_exist=True)
                validate_texture(path)
            except (ValueError, KeyError, OSError, TypeError) as exc:
                raise BridgeMethodError(ERR_GEOMETRY_INVALID, str(exc)) from exc
            api = bridge.host.get("fabric_api")
            base = "BaseTextureMapImage"
            setter = getattr(api, "Set" + base + "GivenFilePathW", None) or getattr(
                api, "Set" + base + "GivenFilePath", None
            )
            getter = getattr(api, "Get" + base + "FilePathW", None) or getattr(
                api, "Get" + base + "FilePath", None
            )
            if not callable(setter) or not callable(getter):
                raise BridgeMethodError(
                    ERR_UNSUPPORTED_CAPABILITY, "Texture assignment is unavailable."
                )
            backup = bridge.checkpoints.create_checkpoint(
                label="pre_texture",
                source_revision=rev,
                snapshot_counts=bridge._snapshot_counts(patterns=patterns),
            )
            try:
                status = setter(str(path), idx)
                readback = getter(idx)
                if (
                    status is False
                    or not isinstance(readback, str)
                    or Path(readback).name != path.name
                ):
                    raise ValueError(f"Base texture not confirmed by host ({readback!r}).")
                bridge.write_seq += 1
                return dict(
                    checkpoint_id=backup.checkpoint_id,
                    revision=bridge.compute_composite_revision(),
                    fabric_index=idx,
                    texture_name=path.name,
                    affected_patterns=[p["name"] for p in patterns if p["fabric_index"] == idx],
                )
            except Exception as exc:
                raise BridgeMethodError(
                    ERR_GEOMETRY_INVALID, str(exc), data=bridge._rollback_after_failure(backup)
                ) from exc

        return bridge._run_idempotent_mutation("fabric.texture", params, execute)

    return handle
