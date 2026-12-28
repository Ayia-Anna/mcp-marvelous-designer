"""Resolve individual construction requests in wear order with an explicit design review."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .assembly import assembly_steps, pending_joins
from .blocks import UNITS, generate
from .geometry_validator import estimate_arc_length
from .routing import Span, route


class Attachment(BaseModel):
    """One free edge on an earlier component and one on this component."""

    model_config = ConfigDict(extra="forbid")
    support_index: int = Field(ge=1, le=7, description="One-based earlier wear_index")
    support_role: str
    support_edge: str
    role: str
    edge: str
    pairing: Literal["start_to_start", "start_to_end"]
    fullness: float = Field(
        default=1,
        ge=1,
        le=4,
        strict=True,
        description="Joining edge / support length. Above one permits intentional gathering.",
    )


class Layer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    component: Literal[
        "bodice",
        "sleeve",
        "two_piece_sleeve",
        "collar",
        "turnover_collar",
        "gathered_raglan",
        "relaxed_top",
        "hood_pair",
        "neck_facing",
        "top",
        "sailor_blouse",
        "jacket",
        "skirt",
        "ruched_wrap",
        "pleated_skirt",
        "circle_skirt",
        "trousers",
        "dress",
        "drape_panel",
        "fullness_panel",
        "tapered_band",
        "suspended_band",
        "mounted_drop",
        "pleat_grid",
        "cushion",
        "slipcover",
        "curtain",
        "sheet",
        "fitted_sheet",
        "pillowcase",
        "duvet_cover",
    ]
    attachments: list[Attachment] = Field(default_factory=list, max_length=64)
    placement: Literal["auto", "anchors", "manual", "attached", "supported", "wrapped"] = "auto"
    arrangement_points: dict[str, str] | None = None
    piece_groups: list[list[str]] | None = None
    support_path: list[Span] | None = None
    overlap_zones: list[Literal["waist", "chest", "hip"]] | None = None
    collision_layer: int | None = Field(default=None, ge=0, le=100)
    role_layers: dict[str, Annotated[int, Field(strict=True, ge=0, le=100)]] = Field(
        default_factory=dict,
        description="Per-role collision layers for local overlaps. Restore prior values after fitting.",
    )
    parameters: dict[str, Any] = Field(default_factory=dict)
    drape: Literal["soft", "balanced", "structured"] = "balanced"
    fabric_presets: dict[str, str] = Field(default_factory=dict)
    colors: dict[str, str] = Field(
        default_factory=dict,
        description="Intended #RRGGBB per role or *. Design only, use matching fabrics.",
    )


def _luma(value):
    if (
        len(value) != 7
        or not value.startswith("#")
        or any(c not in "0123456789abcdefABCDEF" for c in value[1:])
    ):
        raise ValueError("Use #RRGGBB swatches.")
    return sum(
        w * int(value[i : i + 2], 16)
        for i, w in zip((1, 3, 5), (0.2126, 0.7152, 0.0722), strict=True)
    )


def measure_edge(draft, role, label):
    idx = draft["edge_ids"].get(role, {}).get(label)
    if idx is None:
        raise ValueError(f"Unknown edge {role}.{label}.")
    piece = next(p for p in draft["patterns"] if p["ref"] == role)
    name = piece["name"]
    points = piece["points"]
    corners = [i for i, p in enumerate(points) if p["type"] == 0] + [len(points)]
    chain = (points + points[:1])[corners[idx] : corners[idx + 1] + 1]
    return name, idx, estimate_arc_length([(p["x"], p["y"]) for p in chain])


def _free_edge(draft, role, label, used):
    name, idx, length = measure_edge(draft, role, label)
    plan = draft["pleat_plans"].get(role, {})
    open_return = not plan.get("waist_partner") and label in plan.get("support_edges", ())
    if any(
        join[side]["role"] == role
        and join[side].get("edge") == label
        and not (
            join.get("shared_support")
            and join["kind"] == "casing"
            and side == "first"
            and role in ("Front", "Back")
            and label == "waist"
        )
        for join in pending_joins(draft)
        for side in ("first", "second")
    ):
        raise ValueError(f"Edge reserved for an internal join: {name}.{label}.")
    taken = any(
        s["pattern_" + side] == role and s["edge_" + side] == idx
        for s in draft["seams"]
        for side in "ab"
    )
    if (name, idx) in used or (taken and not open_return):
        raise ValueError(f"Edge already sewn: {name}.{label}.")
    used.add((name, idx))
    return name, idx, length


def _attach(attachments, drafts, draft, assembly, used):
    for link in attachments:
        if link.support_index > len(drafts):
            raise ValueError("Choose a support from an earlier layer.")
        if (
            draft["template"] == "turnover_collar"
            and link.role.endswith("Facing")
            and drafts[link.support_index - 1]["template"] in {"bodice", "dress"}
        ):
            raise ValueError("Attach the load-bearing collar to the body. Keep its Facing free.")
        a, ia, la = _free_edge(
            drafts[link.support_index - 1], link.support_role, link.support_edge, used
        )
        b, ib, lb = _free_edge(draft, link.role, link.edge, used)
        if abs(la * link.fullness - lb) > max(0.5, 0.02 * min(la * link.fullness, lb)):
            raise ValueError(f"Attachment lengths differ: {la:.2f} vs {lb:.2f} mm.")
        if link.fullness > 1 and not la < lb <= 4 * la:
            raise ValueError("Gather the longer attaching edge, at most four times its support.")
        if draft["template"] == "fullness_panel" and link.role == "Panel" and link.edge == "top":
            if (
                abs(la - draft["dimensions_mm"]["support_length"]) > max(0.5, 0.02 * la)
                or link.fullness != draft["options"]["fullness"]
            ):
                raise ValueError("Match the panel support_length and fullness to the attachment.")
        step = next(step for step in assembly if link.role in step["roles"])
        seam = dict(pattern_a=a, edge_a=ia, pattern_b=b, edge_b=ib, pairing=link.pairing)
        if link.fullness > 1:
            seam["allow_gather_pleat"] = True
        step.setdefault("external_seams", []).append(seam)


def plan(layers, body, unit, prefix, require_body):
    if not 1 <= len(layers) <= 8:
        raise ValueError("Supply one to eight garments in actual dressing order.")
    steps = []
    previous = {}
    drafts = []
    used = set()
    for i, item in enumerate(layers):
        request = dict(
            template=item.component,
            parameters=item.parameters,
            body=body,
            unit=unit,
            prefix=f"{prefix}_{i + 1}",
            require_body=require_body,
            auto_arrange=False,
            dry_run=True,
        )
        if item.arrangement_points:
            request["arrangement_points"] = item.arrangement_points
        draft = generate(
            **{k: v for k, v in request.items() if k not in ("dry_run", "auto_arrange")}
        )
        assembly = assembly_steps(draft, item.piece_groups)
        _attach(item.attachments, drafts, draft, assembly, used)
        drafts.append(draft)
        if item.piece_groups is not None:
            request["piece_groups"] = item.piece_groups
        roles = set(draft["edge_ids"])
        placement = item.placement
        if placement == "auto":
            placement = (
                "manual"
                if (
                    draft["category"] != "apparel"
                    or "Pleats" in roles
                    or item.component
                    in {
                        "turnover_collar",
                        "neck_facing",
                        "two_piece_sleeve",
                        "gathered_raglan",
                        "relaxed_top",
                        "hood_pair",
                    }
                )
                and not item.arrangement_points
                else "anchors"
            )
        request["auto_arrange"] = placement == "anchors"
        path = None
        if item.support_path is not None:
            if item.component not in {"drape_panel", "tapered_band"}:
                raise ValueError("Use support_path on a continuous panel or strip.")
            path = route(item.support_path, UNITS[unit], draft["dimensions_mm"]["length"])
        if item.role_layers.keys() - roles:
            raise ValueError(f"Unknown collision layer role. Choose from {sorted(roles)}.")
        if (item.colors.keys() | item.fabric_presets.keys()) - roles - {"*"}:
            raise ValueError(f"Use roles from {item.component}: {sorted(roles)}")
        if item.fabric_presets:
            if "*" not in item.fabric_presets and item.fabric_presets.keys() != roles:
                raise ValueError("Assign every fabric or set *.")
            request["fabric_presets"] = item.fabric_presets
        outer = {role for group in draft["outer_groups"] for role in group}
        base = item.collision_layer if item.collision_layer is not None else 0
        request["layers"] = {role: base + int(role in outer) for role in sorted(roles)}
        request["layers"].update(item.role_layers)
        dims = draft["dimensions_mm"]
        warnings = []
        if not item.attachments and item.component in (
            "collar",
            "hood_pair",
            "turnover_collar",
            "neck_facing",
            "sleeve",
            "two_piece_sleeve",
            "mounted_drop",
        ):
            warnings.append(
                "Standalone piece. Verify independent support or add matching seams to the carrier before release."
            )
        if draft["defaulted_body"]:
            warnings.append(
                "Some dimensions are examples. Verify body measurements before fitting."
            )
        if (
            placement == "anchors"
            and draft["category"] == "drape"
            and roles - set(item.arrangement_points or {})
        ):
            warnings.append(
                "Supply explicit arrangement_points for all drape roles or use manual placement."
            )
        if placement != "anchors":
            warnings.append(
                "Place and verify the actual support and free edges before confirming these pattern names for simulation."
            )
        for zone in ("chest", "hip", "waist"):
            if item.overlap_zones is not None and zone not in item.overlap_zones:
                continue
            if zone not in dims or zone + "_ease" not in dims:
                continue
            if zone == "hip" and item.component == "pleated_skirt":
                continue
            if zone == "waist" and item.component == "relaxed_top" and dims["body_extension"]:
                # The ease field controls the extended lower edge, not a waist section.
                warnings.append(
                    "Check the waist separately. Compare the extended hem and band to the "
                    "body and any inner layers at their actual heights."
                )
                continue
            circumference = dims[zone] + dims[zone + "_ease"]
            if zone in previous and circumference <= previous[zone]:
                warnings.append(
                    f"Check {zone} clearance where layers overlap. Outer allowance is no larger."
                )
            previous[zone] = max(previous.get(zone, 0), circumference)
        if draft["pleat_plans"] and item.drape == "soft":
            warnings.append("Soft cloth may lose crease definition. Inspect the free hem.")
        swatches = [_luma(c) for c in set(item.colors.values())]
        if len(swatches) > 1 and max(swatches) - min(swatches) < 35:
            warnings.append("Low tonal separation. Inspect adjacent panels in grayscale.")
        if len(swatches) > 4:
            warnings.append("Review competing accents at seams and edges.")
        length = dims.get("length", dims.get("skirt_length", dims.get("leg_length", 0))) or (
            dims.get("bodice_length", 0) + dims.get("jacket_extension", 0)
        )
        if item.component == "relaxed_top":
            length += dims["body_extension"] + dims["hem_height"]
        if item.component in ("sleeve", "two_piece_sleeve"):
            length = dims["sleeve_length"]
        steps.append(
            dict(
                request=request,
                placement=placement,
                support_path=path,
                assembly=assembly,
                pattern_names=[p["name"] for p in draft["patterns"]],
                wear_index=i + 1,
                colors=item.colors,
                nominal_length_mm=length,
                drape_review={
                    "soft": "Check pooling and stretch. Start with low bending resistance.",
                    "balanced": "Check grain, side seam balance and recovery.",
                    "structured": "Check silhouette and buckling with higher bending resistance.",
                }[item.drape],
                warnings=warnings,
                finishing=draft["finishing"],
            )
        )
        if "cap_seats" in draft:
            steps[-1]["cap_seats"] = draft["cap_seats"]
    return dict(
        steps=steps,
        colors_applied=False,
        material_physics_applied=False,
        procedure=[
            "Preview one request. Consider piece_stage for each supported group in assembly. Inspect four views and simulate with fresh revisions between builds.",
            "If a group has external_seams, verify both free edges and call md_add_seamlines with them before simulation. These joins are not built by the template.",
            "For pending_joins, verify the internal guides and free openings before adding each missing seam. Do not release an unattached panel.",
            "Global reset affects ALL pieces. Only use it before any part is fitted. Verify support and coverage.",
            "Preserve prior garments. Add the next request only after reviewing the previous result.",
            "Use collision layers only for consistent nesting. Inspect crossing order, closures, silhouette and free edges.",
        ],
    )
