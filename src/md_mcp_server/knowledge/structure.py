"""Typed parts and reusable assemblies. Resolve dimensions before scheduling any joins."""

from collections import Counter
from math import radians
from typing import Annotated, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from ..cad.blocks import BODY, generate
from ..cad.wardrobe import Attachment, Layer, measure_edge, plan

Key = Annotated[
    str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*$", max_length=80)
]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]
Slug = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,39}$")]
Values = dict[Slug, dict[str, float | int | str]]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Entry(Record):
    kind: ClassVar[str]
    id: Key
    revision: int = Field(ge=1)
    title: Text
    terms: list[Text] = Field(min_length=1)
    applies: Text
    check: Text

    def summary(self):
        return dict(
            kind=self.kind,
            id=self.id,
            revision=self.revision,
            title=self.title,
            applies=self.applies,
        )


class Component(Entry):
    kind = "component"
    techniques: list[Key] = Field(min_length=1)
    templates: list[Slug] = Field(min_length=1)
    inputs: list[Text] = Field(min_length=1)
    interfaces: dict[Text, Text] = Field(min_length=1)


class Join(Record):
    support: Text
    attach: Text
    pairing: Literal["start_to_start", "start_to_end"] = "start_to_end"
    gather: bool | None = None
    shared_support: bool = False


class Dimension(Record):
    measurement: Slug
    # A prior draft can supply a measured seam arc or a finished span in mm.
    # Without a source block the measurement comes from the body as before.
    from_block: Slug | None = None
    ease_mm: float = Field(ge=0, le=700, default=0)
    factor: float = Field(gt=0, le=4, default=1)


class Configuration(Record):
    """An alternative within one assembly, expressed in ordinary block parameters."""

    title: Text
    applies: Text
    parameters: Values = Field(min_length=1)


class Combination(Entry):
    kind = "combination"
    components: list[Key] = Field(min_length=1)
    techniques: list[Key] = Field(default_factory=list)
    steps: list[Text] = Field(min_length=1)
    limit: Text
    configurations: dict[Slug, Configuration] = Field(default_factory=dict, max_length=16)
    layers: dict[Slug, Layer] = Field(default_factory=dict, max_length=8)
    # Reference existing interleaved examples, keeping only one authoritative stage order.
    layer_recipe: Key | None = None
    joins: list[Join] = Field(default_factory=list, max_length=64)
    dimensions: dict[Text, Dimension] = Field(default_factory=dict)
    manual_steps: dict[Slug, list[Text]] = Field(default_factory=dict)
    settle_together: list[list[Slug]] = Field(default_factory=list)
    surface_forms: dict[Slug, Literal["open_loop", "shoulder_wrap", "threaded_loop"]] = Field(
        default_factory=dict
    )


class Style(Entry):
    kind = "style"
    category: Slug
    combination: Key
    parameters: Values = Field(default_factory=dict)

    def summary(self):
        return dict(super().summary(), category=self.category, combination=self.combination)


def _prepare(recipe, records, body, overrides, require_body):
    source = records[recipe.layer_recipe] if recipe.layer_recipe else None
    if source:
        if not source.layers or recipe.layers or recipe.joins or recipe.dimensions:
            raise ValueError("Layer recipes must reference one complete plan.")
        layers = {f"part{i}": layer for i, layer in enumerate(source.layers, 1)}
    else:
        layers = recipe.layers
    if not layers or overrides.keys() - layers.keys():
        raise ValueError(f"Use named blocks from {list(layers)}.")
    layers = {key: layer.model_copy(deep=True) for key, layer in layers.items()}
    for key, values in overrides.items():
        layers[key].parameters.update(values)
    if recipe.manual_steps.keys() - layers.keys():
        raise ValueError("Unknown manual step block.")
    defaulted = set()
    derived = {}
    keys = list(layers)
    for path, rule in recipe.dimensions.items():
        key, param = path.split(".")
        field = rule.measurement
        if key not in layers:
            raise ValueError("Unknown dimension binding.")
        if rule.from_block is not None:
            if rule.from_block not in layers or keys.index(rule.from_block) >= keys.index(key):
                raise ValueError("A measured dimension requires an earlier block.")
            derived.setdefault(key, {})[param] = rule
            continue
        if field not in BODY:
            raise ValueError("Unknown dimension binding.")
        if param in overrides.get(key, {}):
            continue
        if field not in body:
            if require_body:
                raise ValueError(f"Missing body measurement: {field}")
            defaulted.add(field)
        layers[key].parameters[param] = (
            body.get(field, BODY[field].default) + rule.ease_mm
        ) * rule.factor
    return source, layers, defaulted, derived


def _bind(layers, joins, body, overrides, require_body, derived):
    """Bind real curve lengths. Ordinary joins still go through the wardrobe free-edge validator."""
    if not joins and not derived:
        return []
    keys = list(layers)
    drafts = {}
    measurements = []
    pending = {k: [] for k in keys}
    occupied = set()
    for join in joins:
        a, ra, ea = join.support.split(".")
        b, rb, eb = join.attach.split(".")
        if keys.index(a) >= keys.index(b):
            raise ValueError("A join needs an earlier support.")
        if join.attach in occupied or (not join.shared_support and join.support in occupied):
            raise ValueError("Join reuses an occupied edge.")
        occupied.update((join.support, join.attach))
        pending[b].append((join, a, ra, ea, rb, eb))
    for key, layer in layers.items():
        links = derived.get(key, {})
        for param, rule in links.items():
            support = drafts[rule.from_block]
            value = support["metrics_mm"].get(
                rule.measurement, support["dimensions_mm"].get(rule.measurement)
            )
            if value is None:
                raise ValueError(f"Unknown draft measurement: {rule.from_block}.{rule.measurement}")
            if param not in overrides.get(key, {}):
                layer.parameters[param] = (value + rule.ease_mm) * rule.factor
        lengths = []
        for _join, a, ra, ea, rb, eb in pending[key]:
            _, idx, length = measure_edge(drafts[a], ra, ea)
            lengths.append((idx, length))
            if (layer.component, rb, eb) == ("fullness_panel", "Panel", "top"):
                if "support_length" not in overrides.get(key, {}) and "support_length" not in links:
                    layer.parameters["support_length"] = length
        draft = drafts[key] = generate(
            layer.component,
            body=body,
            parameters=layer.parameters,
            prefix=key,
            require_body=require_body,
        )
        for (join, a, ra, ea, rb, eb), (idx, la) in zip(pending[key], lengths, strict=True):
            _, ib, lb = measure_edge(draft, rb, eb)
            ratio = lb / la
            is_top = (layer.component, rb, eb) == ("fullness_panel", "Panel", "top")
            gather = (
                join.gather
                if join.gather is not None
                else is_top and draft["options"]["fullness"] > 1
            )
            if gather and not 1 < ratio <= 4:
                raise ValueError("A gathered edge must be longer than its support, up to 4x.")
            fullness = ratio if gather else 1
            if is_top:
                fullness = draft["options"]["fullness"]
                if (fullness > 1) != gather or abs(
                    la - draft["dimensions_mm"]["support_length"]
                ) > max(0.5, la * 0.02):
                    raise ValueError("Panel and join must agree on gathering and support length.")
            if abs(lb - la * fullness) > max(0.5, 0.02 * min(lb, la * fullness)):
                raise ValueError(f"Unmatched join: {join.support} and {join.attach}.")
            measurements.append(
                dict(
                    **join.model_dump(exclude={"gather"}),
                    gather=gather,
                    support_mm=round(la, 3),
                    attach_mm=round(lb, 3),
                    fullness=fullness,
                )
            )
            if join.shared_support:
                if any(
                    s["pattern_" + side] == rb and s["edge_" + side] == ib
                    for s in draft["seams"]
                    for side in "ab"
                ) or any((att.role, att.edge) == (rb, eb) for att in layer.attachments):
                    raise ValueError("Shared supports still require a free attaching edge.")
                if not any(
                    s["pattern_" + side] == ra and s["edge_" + side] == idx
                    for s in drafts[a]["seams"]
                    for side in "ab"
                ):
                    raise ValueError("Shared support requires a pre-existing internal join.")
                # Never promise a free edge on a previously sewn band.
                continue
            layer.attachments.append(
                Attachment(
                    support_index=keys.index(a) + 1,
                    support_role=ra,
                    support_edge=ea,
                    role=rb,
                    edge=eb,
                    pairing=join.pairing,
                    fullness=fullness,
                )
            )
    return measurements


def _surface_cut(step):
    """Develop a simple open panel onto an independently positioned arc."""
    request = step["request"]
    params = request["parameters"]
    if (
        request["template"] != "fullness_panel"
        or not params.get("support_length")
        or not params.get("length")
        or any(
            params.get(k)
            for k in (
                "top_band",
                "return_length",
                "guide_count",
                "close_sides",
                "extra_drop",
                "hem_turn",
            )
        )
    ):
        return None
    top = params["support_length"] * params.get("fullness", 1)
    drop = params["length"]
    bottom = top + drop * radians(params.get("spread_deg", 0))
    return dict(
        tool="md_place_surface_sheet",
        spec_fields=dict(
            form="pleated_arc",
            fall_mm=drop,
            pleats=dict(
                kind="plain",
                count=1,
                relief_mm=0,
                cut="sector",
                top_cut_mm=top,
                bottom_cut_mm=bottom,
            ),
        ),
        measure_first=["center_mm", "radius_mm", "azimuth_deg", "sweep_deg", "pleats.flare_mm"],
        check="Optional replacement for this flat panel only. Set spatial limits from the fitted edge. Check trace_edges and edge_review before remapping every seam. Do not reuse flat edge indices.",
    )


def resolve(recipe, records, body, overrides, prefix, require_body):
    source, layers, defaulted, derived = _prepare(recipe, records, body, overrides, require_body)
    measurements = _bind(layers, recipe.joins, body, overrides, require_body, derived)
    result = plan(list(layers.values()), body, "mm", prefix, require_body)
    result.pop("procedure")  # The ordinary wear order may interleave here.
    steps = result["steps"]
    keys = list(layers)
    schedule = (
        source.stage_order(steps)
        if source and source.stage_layers
        else [
            dict(wear_index=s["wear_index"], piece_stage=g["piece_stage"], roles=g["roles"])
            for s in steps
            for g in s["assembly"]
        ]
    )
    for key, step in zip(keys, steps, strict=True):
        step["block"] = key
    if recipe.surface_forms.keys() - layers.keys():
        raise ValueError("Unknown surface block.")
    for stage in schedule:
        step = steps[stage["wear_index"] - 1]
        stage["block"] = step["block"]
        if work := recipe.manual_steps.get(step["block"]):
            stage["manual_before_settle"] = list(work)
        group = step["assembly"][stage["piece_stage"] - 1]
        stage["external_seams"] = group.get("external_seams", [])
        # Keep the full candidate segments once, in the corresponding assembly group.
        if pending := group.get("pending_joins"):
            stage["pending_join_counts"] = dict(Counter(join["kind"] for join in pending))
        targets = {f"{step['block']}.{role}" for role in stage["roles"]}
        stage["manual_joins"] = [
            m
            for m in measurements
            if m["shared_support"] and m["attach"].rsplit(".", 1)[0] in targets
        ]
        if cut := _surface_cut(step):
            stage["optional_surface_cut"] = cut
        if form := recipe.surface_forms.get(step["block"]):
            if (
                step["placement"] != "wrapped"
                or len(step["pattern_names"]) != 1
                or stage["external_seams"]
            ):
                raise ValueError("Surface alternatives require one unsewn wrapped panel.")
            params = step["request"]["parameters"]
            spec = {"form": form}
            if form == "open_loop" and "depth" in params:
                spec["width_mm"] = params["depth"]
            if form == "shoulder_wrap" and "depth" in params:
                spec["fall_mm"] = params["depth"]
            stage["instead_of_flat_build"] = dict(
                tool="md_place_surface_sheet",
                arguments=dict(spec=spec, name=step["pattern_names"][0], dry_run=True),
                check="Compare preview length, clearance and balance to the cut. Adjust fall and support section before adding a single sheet.",
            )
        stage["settle_after_review"] = True
    for batch in recipe.settle_together:
        indices = [i for i, s in enumerate(schedule) if s["block"] in batch]
        if (
            len(set(batch)) < 2
            or set(batch) - layers.keys()
            or indices != list(range(min(indices), max(indices) + 1))
        ):
            raise ValueError("Joint settling requires contiguous groups.")
        for i in indices[:-1]:
            schedule[i]["settle_after_review"] = False
    return dict(
        **result,
        schedule=schedule,
        joins=measurements,
        defaulted_bindings=sorted(defaulted),
        manual_joins=[m for m in measurements if m["shared_support"]],
        dry_run=True,
        unit="mm",
        execution=(
            "Follow schedule. Preview with piece_stage. For offline or markerless previews "
            "set auto_arrange=false. Verify placement on the actual support before settling. "
            "Hold groups marked false until the next review. Complete manual_before_settle work "
            "and resolve shared supports before settling. "
            "For pending_join_counts, verify and complete that assembly group's pending_joins before release. "
            "Recheck edge IDs after import. Review four views and intersections again after release."
        ),
    )
