"""Match template roles to the active rig without using world coordinates."""

import re
import unicodedata
from collections import Counter

_ALIASES = dict(
    torso="body",
    trunk="body",
    chest="body",
    rear="back",
    outer="outside",
    left="l",
    right="r",
    centre="center",
    middle="center",
    upperarm="arm",
)
_CN = {
    "躯干": "body",
    "身体": "body",
    "手臂": "arm",
    "手腕": "wrist",
    "外侧": "outside",
    "中心": "center",
    "正面": "front",
    "背面": "back",
    "左": "l",
    "右": "r",
    "前": "front",
    "后": "back",
    "腰": "waist",
    "腿": "leg",
    "裙": "skirt",
    "颈": "neck",
    "领": "collar",
}


def _tokens(name):
    name = unicodedata.normalize("NFKC", name)
    for word, token in _CN.items():
        name = name.replace(word, f" {token} ")
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name).casefold()
    return tuple(
        sorted(
            _ALIASES.get(t, t)
            for t in re.findall(r"[^\W\d_]+|\d+", name)
            if t not in {"point", "arrangement", "ap"}
        )
    )


def _targets(role, roles, dims):
    # The back is drafted looking at the wearer's back. Front and sleeves
    # use the opposite viewpoint. L/R in the rig always follow the wearer.
    side = "L" if role.endswith("R") else "R"
    if role in ("FrontPanelL", "FrontPanelR", "BackPanelL", "BackPanelR"):
        face = role.split("Panel")[0]
        anchor = side if face == "Front" else role[-1]
        return [f"body {face} 2 {anchor}", f"body {face} {anchor}"]
    if role in ("Front", "Back"):
        level = 3 if "JacketL" in roles else 2
        return [f"body {role} center {level}", f"body {role} center", f"body {role}"]
    if role in ("FrontL", "FrontR", "BackR", "BackL"):
        return [f"leg {role[:-1]} {role[-1] if role.startswith('Back') else side}"]
    if role in ("FacingL", "FacingR"):
        return [f"body front 2 {side}", f"body front {side}"]
    if role in ("JacketL", "JacketR", "SailorL", "SailorR", "ReverL", "ReverR"):
        level = 3 if role.startswith("Jacket") else 1
        return [f"body front {level} {side}", f"body front {side}"]
    if role in ("SleeveL", "SleeveR"):
        return [f"arm outside 1 {side}", f"upper arm {side}", f"arm outside {side}", f"arm {side}"]
    if role in ("CuffL", "CuffR"):
        if dims["sleeve_length"] < dims["bodice_length"]:
            return [f"arm outside 2 {side}", f"arm outside {side}"]
        return [f"wrist outside {side}", f"wrist {side}"]
    for face in ("Front", "Back"):
        if role in {p + face for p in ("Pleats", "Flare", "Skirt", "Trim", "Wrap")}:
            return [f"leg skirt {face}", f"skirt {face}"]
        if role == "Band" + face:
            return [f"body {face} waist", f"waist {face}"]
        if role == "Fall" + face:
            return [f"body {face} center 1", f"body {face} center"]
        if role == "Collar" + face:
            return [f"neck {face}"]
    return {
        "SailorV": ["body front center 1", "body front center", "body front"],
        "SailorBib": ["body back center 1", "body back center", "body back"],
        "NotchCollar": ["neck collar", "neck"],
    }.get(role, [])


def _anchor_family(tokens):
    levels = [token for token in tokens if token.isdigit()]
    if len(levels) == 1 and len(tokens) >= 3:
        return tuple(token for token in tokens if not token.isdigit())
    return None


def plan_arrangement(draft, points, avatar_count):
    def point_name(point):
        if isinstance(point, dict):
            return point.get("name") or point.get("Name") or point.get("ArrangementName")
        return point

    names = Counter(
        name for name in map(point_name, points) if isinstance(name, str) and name.strip()
    )
    indexed = {}
    for name in names:
        indexed.setdefault(_tokens(name), []).append(name)
    roles = draft["edge_ids"].keys()
    dims = {k.split(".")[-1]: v for k, v in draft["dimensions_mm"].items()}
    chosen, unresolved, sources, hints = {}, {}, {}, {}
    for role in sorted(roles):
        override = draft["requested_arrangements"].get(role)
        if avatar_count != 1:
            unresolved[role] = "expected_one_avatar"
            continue
        targets = _targets(role, roles, dims)
        hints[role] = targets
        if override:
            matches = [override] if override in names else []
        else:
            matches = next((indexed[_tokens(t)] for t in targets if _tokens(t) in indexed), [])
        if len(matches) == 1 and names[matches[0]] == 1:
            chosen[role] = matches[0]
            sources[role] = "explicit" if override else "semantic"
        else:
            unresolved[role] = "ambiguous" if matches else "missing_or_unsupported"
    shared = sorted(k for k, v in Counter(chosen.values()).items() if v > 1)
    confirm = sorted(
        role for role, point in chosen.items() if point in shared and sources[role] != "explicit"
    )
    # Offer other levels on the same side for inspection. Numbering is rig-specific.
    families = {}
    for tokens, candidates in indexed.items():
        family = _anchor_family(tokens)
        if family and len(candidates) == 1 and names[candidates[0]] == 1:
            families.setdefault(family, set()).add(candidates[0])
    alternatives = {}
    for role, point in chosen.items():
        if sources[role] == "semantic":
            family = _anchor_family(_tokens(point))
            options = families.get(family, set()) - set(chosen.values())
            if options:
                alternatives[role] = sorted(options)
    return dict(
        assignments=chosen,
        alternative_points=alternatives,
        sources=sources,
        semantic_targets=hints,
        unresolved=unresolved,
        shared_points=shared,
        require_explicit_roles=confirm,
    )


def apply_anchor_offsets(patterns, points, offsets):
    """Use host-native offsets only. Do not infer units or persist them across rigs."""
    known = {p["ref"] for p in patterns}
    if offsets.keys() - known:
        raise ValueError("Unknown piece in anchor_offsets.")
    by_name = {
        p["ArrangementName"]: p for p in points if isinstance(p, dict) and p.get("ArrangementName")
    }
    requested = {}
    for piece in patterns:
        role = piece["ref"]
        if role not in offsets:
            continue
        delta = offsets[role]
        if len(delta) != 3 or any(type(n) is not int or abs(n) > 1000 for n in delta):
            raise ValueError("Use three integer anchor deltas within ±1000 native units.")
        try:
            binding = piece["arrangement"]
            anchor = by_name[binding["arrangement_name"]]
            base = [int(anchor["ArrangementOffset" + k]) for k in "XYZ"]
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"Cannot resolve native anchor offsets for {role}.") from exc
        absolute = [x + y for x, y in zip(base, delta, strict=True)]
        if not all(-(2**31) <= n < 2**31 for n in absolute):
            raise ValueError("Arrangement offset overflow.")
        binding["position_offset"] = absolute
        requested[role] = absolute
    return requested
