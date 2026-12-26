"""Resolve optional native setters and report only observable arrangement state."""

from __future__ import annotations

from .errors import ERR_GEOMETRY_INVALID, ERR_UNSUPPORTED_CAPABILITY, BridgeMethodError
from .inputs import point_name, validate_binding


class BindingResolver:
    """One point list per request. A later request may target a different avatar."""

    def __init__(self, api):
        self.api = api
        self.by_index = {}
        self.by_name = {}
        self.loaded = False

    def _load(self, getter):
        points = getter()
        if not isinstance(points, (list, tuple)):
            raise BridgeMethodError(
                ERR_UNSUPPORTED_CAPABILITY, "Cannot inspect arrangement points."
            )
        for i, point in enumerate(points):
            index = (
                point.get("index", point.get("ArrangementIndex", i))
                if isinstance(point, dict)
                else i
            )
            if isinstance(index, str) and index.isdecimal() and len(index) <= 10:
                index = int(index)
            if type(index) is not int or not 0 <= index < 2**31:
                continue
            label = point_name(point)
            self.by_index[index] = (index, label) if index not in self.by_index else None
            if label:
                self.by_name[label] = index if label not in self.by_name else None
        self.loaded = True

    def prepare(self, spec):
        try:
            validate_binding(spec)
        except ValueError as exc:
            raise BridgeMethodError(ERR_GEOMETRY_INVALID, str(exc)) from exc
        for field, method in (
            (None, "SetArrangement"),
            ("position_offset", "SetArrangementPosition"),
            ("orientation", "SetArrangementOrientation"),
        ):
            if (field is None or spec.get(field) is not None) and not callable(
                getattr(self.api, method, None)
            ):
                raise BridgeMethodError(ERR_UNSUPPORTED_CAPABILITY, f"{method} unavailable.")

        index = spec.get("arrangement_index")
        name = (spec.get("arrangement_name") or "").strip()
        getter = getattr(self.api, "GetArrangementList", None)
        if not callable(getter):
            if index is not None:
                return index, None
            raise BridgeMethodError(
                ERR_UNSUPPORTED_CAPABILITY, "Cannot inspect arrangement points."
            )
        if not self.loaded:
            self._load(getter)
        binding = self.by_index.get(self.by_name.get(name) if name else index)
        if binding is None:
            raise BridgeMethodError(
                ERR_GEOMETRY_INVALID,
                f"Missing or ambiguous arrangement point {name or index!r}.",
                suggestion="Inspect available points with md_list_arrangement_points.",
            )
        return binding


def apply_binding(api, target, spec, binding):
    index, name = binding
    pattern = target["index"]
    calls = [(api.SetArrangement, (index,))]
    if spec.get("position_offset") is not None:
        calls.append((api.SetArrangementPosition, tuple(map(int, spec["position_offset"]))))
    if spec.get("orientation") is not None:
        calls.append((api.SetArrangementOrientation, (spec["orientation"],)))
    for setter, args in calls:
        if setter(pattern, *args) is False:
            raise BridgeMethodError(
                ERR_GEOMETRY_INVALID, f"Host rejected arrangement for pattern {pattern}."
            )

    readback = None
    for method, arg in (
        ("GetArrangementOfPattern", pattern),
        ("GetArrangementOfPatternW", target["name"]),
    ):
        if method.endswith("W") and target.get("ambiguous_name"):
            break
        getter = getattr(api, method, None)
        if callable(getter):
            try:
                readback = getter(arg)
            except Exception:
                continue
            if readback is not None:
                break

    info = readback if isinstance(readback, dict) else {}
    raw_index = info.get("ArrangementIndex", info.get("index"))
    actual_name = point_name(readback)
    checks = []
    if raw_index is not None:
        checks.append(str(raw_index) == str(index))
    if actual_name and name:
        checks.append(actual_name == name)
    report = dict(
        arrangement_index=index,
        readback_arrangement=readback,
        binding_readback_matches=all(checks) if checks else None,
    )
    if spec.get("position_offset") is not None:
        xyz = info.get("offset", [info.get("ArrangementOffset" + k) for k in "XYZ"])
        try:
            report["offset_readback_matches"] = (
                list(map(float, xyz)) == list(spec["position_offset"])
                if isinstance(xyz, (tuple, list)) and len(xyz) == 3
                else None
            )
        except (ValueError, TypeError, OverflowError):
            report["offset_readback_matches"] = None
    return report
