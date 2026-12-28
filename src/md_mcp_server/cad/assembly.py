"""Partition a single draft by support, preserving original edge numbers and 2D offsets."""

from collections import Counter


def suggested(roles):
    # Insets replace part of the body. Loose overlays can wait until the body settles.
    groups = []
    roles = set(roles)
    trims = sorted(r for r in roles if r.startswith("Trim") and r[4:].isdigit())
    if {"Band", "Pleats"} <= roles and roles == {"Band", "Pleats", *trims}:
        return [["Band"], ["Pleats"]] + ([trims] if trims else [])
    if trims and roles == {"Panel", *trims}:
        return [["Panel"], trims]
    if "Panel" in roles and roles <= {"Support", "Panel", "Return"}:
        return [[r] for r in ("Support", "Panel", "Return") if r in roles]
    for labels in (
        {"Pocket"},
        {"HoodLiningL", "HoodLiningR"},
        {"HoodL", "HoodR"},
        {"HemFront", "HemBack"},
        {"WrapFront"},
        {"FallFront", "FallBack"},
        {"NotchCollar"},
        {"ReverL", "ReverR"},
        {"SailorL", "SailorR", "SailorBib"} if "SailorV" not in roles else set(),
        {"CollarFront", "CollarBack"},
        {"CollarFacing", "CollarLeftFacing", "CollarRightFacing"},
        {"CuffL", "CuffR"},
        {"SleeveL", "SleeveR"},
        {"FacingL", "FacingR"},
        {"TrimFront", "TrimBack"},
        {"Cover"},
        {"Drop"},
    ):
        group = roles & labels
        if group and group != roles:
            groups.insert(0, sorted(group))
            roles -= group
    return [sorted(roles), *groups]


def _join_plans(info):
    yield from info.get("pleat_plans", {}).values()
    if "channel_plan" in info:
        yield info["channel_plan"]


def pending_joins(info):
    """Include both ends even when a plan lives on the other piece."""
    for plan in _join_plans(info):
        yield from plan.get("pending_joins", ())


def assembly_steps(info, groups=None):
    roles = set(info["edge_ids"])
    casings = {join["second"]["role"] for join in pending_joins(info) if join["kind"] == "casing"}
    if groups is None:
        if info.get("template") == "gathered_raglan":
            # Both sleeve heads complete the opening. Strips depend on that ring.
            groups = [sorted(roles - casings)]
            if casings:
                groups.append(sorted(casings))
        else:
            groups = suggested(roles)
    if not all(groups) or Counter(x for group in groups for x in group) != Counter(roles):
        raise ValueError("Assign each role once in nonempty piece_groups.")
    rank = {name: i for i, g in enumerate(groups) for name in g}
    if casings and min(rank[r] for r in casings) <= max(rank[r] for r in roles - casings):
        raise ValueError("Fit the entire opening before attaching casing strips in a later group.")
    stages = [
        dict(piece_stage=i + 1, roles=group, connections=[]) for i, group in enumerate(groups)
    ]
    graph = {role: set() for role in roles}
    for seam in info["seams"]:
        a, b = seam["pattern_a"], seam["pattern_b"]
        graph[a].add(b)
        graph[b].add(a)
        if rank[a] != rank[b]:
            stages[max(rank[a], rank[b])]["connections"].append(
                dict(seam, pattern_a=f"{info['prefix']}_{a}", pattern_b=f"{info['prefix']}_{b}")
            )
    # These joins involve internal lines. Surface them on the first stage
    # containing both pieces without presenting them as already sewn edges.
    for join in pending_joins(info):
        if (
            join["kind"] == "patch_pocket"
            and rank[join["second"]["role"]] < rank[join["first"]["role"]]
        ):
            raise ValueError("Build the pocket support before or with its patch.")
        stage = max(rank[join[key]["role"]] for key in ("first", "second"))
        stages[stage].setdefault("pending_joins", []).append(join)

    # A disconnected item (e.g. the other sleeve in a pair) needs its own support.
    # Within a connected item, avoid islands that depend on pieces still absent.
    def flood(seeds, allowed):
        found = set(seeds)
        queue = list(found)
        while queue:
            for other in (graph[queue.pop()] & allowed) - found:
                queue.append(other)
                found.add(other)
        return found

    previous = set()
    for step in stages:
        current = set(step["roles"])
        unsupported = current - flood(previous, previous | current)
        blocked = unsupported & flood(previous, roles)
        if blocked:
            raise ValueError(
                f"Unsupported group {sorted(blocked)}. Couple it to its supporting pieces or change order."
            )
        step["check_independent_support"] = sorted(unsupported)
        previous.update(current)
    return stages


def select_stage(info, groups, index):
    if info["components"] and "wear_stage" not in info:
        if groups is not None or index is not None:
            raise ValueError("Select wear_stage before dividing a combination into piece groups.")
        return
    stages = assembly_steps(info, groups)
    info["assembly"] = stages
    if index is None:
        return
    if not 1 <= index <= len(stages):
        raise ValueError("piece_stage is one-based and must exist in assembly.")
    step = stages[index - 1]
    current = set(step["roles"])
    info["piece_stage"] = index
    info["required_pieces"] = {
        f"{info['prefix']}_{r}": len(info["edge_ids"][r])
        for stage in stages[: index - 1]
        for r in stage["roles"]
    }
    info["connections"] = step["connections"]
    if "pending_joins" in step:
        info["pending_joins"] = step["pending_joins"]
    info["patterns"] = [p for p in info["patterns"] if p["ref"] in current]
    if "cap_seats" in info:
        info["cap_seats"] = [seat for seat in info["cap_seats"] if seat["role"] in current]
    filter_fold_edits(info)
    info["seams"] = [
        s for s in info["seams"] if s["pattern_a"] in current and s["pattern_b"] in current
    ]
    for key in ("edge_ids", "guide_labels", "pleat_plans", "requested_arrangements"):
        info[key] = {k: v for k, v in info[key].items() if k in current}
    if "channel_plan" in info:
        channel = info["channel_plan"]
        channel["rows"] = [row for row in channel["rows"] if row["role"] in current]
    for plan in _join_plans(info):
        if "pending_joins" in plan:
            plan["pending_joins"] = [
                join for join in plan["pending_joins"] if join in step.get("pending_joins", ())
            ]
    info["unassigned_roles"] = sorted(current - info["requested_arrangements"].keys())
    info["outer_groups"] = [
        sorted(set(g) & current) for g in info["outer_groups"] if current.intersection(g)
    ]


def filter_fold_edits(info):
    if "fold_edit_candidates" in info:
        current = {p["name"] for p in info["patterns"]}
        info["fold_edit_candidates"] = [
            edit for edit in info["fold_edit_candidates"] if edit["pattern_name"] in current
        ]
