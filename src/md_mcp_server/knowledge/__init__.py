"""Validated construction techniques, indexed without a host or network connection."""

import json
import os
import re
import unicodedata
from importlib.resources import files
from pathlib import Path
from typing import Annotated

from pydantic import Field, StringConstraints

from ..cad.blocks import CATALOG, generate
from ..cad.tension import Grip, Pull, Scale, schedule
from ..cad.wardrobe import Layer, plan
from .structure import Combination, Component, Entry, Key, Record, Style, Text, resolve

# Supplement schema validation for public knowledge and machine-local updates.
# Check decoded text so string boundaries, escapes and full-width punctuation agree.
_SOURCE = re.compile(
    r"(?i)://|www\.|[a-z]:[\\/]|[/\\]{2}|(?:^|\s)(?:[~/\\]|\.\.?[/\\])|"
    r"\.[ \t]*(?:md|zprj|zpac|avt|zfab|obj|fbx|abc|blend|zip|7z|rar|mp[34]|wav|mov|"
    r"srt|vtt|png|jpe?g|webp|psd|pdf)(?![a-z0-9_])|"
    r"\b(?=[a-z0-9]{11,}\b)(?=[a-z0-9]*\d)[a-z][a-z0-9]+\b|\d{1,2}:\d{2}|"
    r"[\w.-]+@[\w.-]+|教程|来源|第.{1,4}集"
)


def _has_reference_metadata(value):
    if isinstance(value, str):
        return bool(_SOURCE.search(unicodedata.normalize("NFKC", value)))
    if isinstance(value, list):
        return any(map(_has_reference_metadata, value))
    if isinstance(value, dict):
        return any(map(_has_reference_metadata, value)) or any(
            map(_has_reference_metadata, value.values())
        )
    return False


class Part(Record):
    component: str
    parameters: dict[str, float | int | str] = Field(default_factory=dict)


class Tension(Record):
    grips: list[Grip] = Field(default_factory=list)
    pulls: list[Pull] = Field(default_factory=list)
    scales: list[Scale] = Field(default_factory=list)
    release_groups: list[list[str]] = Field(default_factory=list)
    max_delta_pct: int = 10


class Technique(Entry):
    kind = "technique"
    inputs: list[Text]
    steps: list[Text] = Field(min_length=1)
    fixes: dict[Text, Text] = Field(min_length=1)
    limit: Text
    related: list[Key] = Field(default_factory=list)
    templates: list[str] = Field(default_factory=list)
    default_for: list[str] | None = None
    signals: list[Text] = Field(default_factory=list)
    tools: list[Annotated[str, StringConstraints(pattern=r"^md_[a-z0-9_]+$")]] = Field(
        default_factory=list
    )
    preview: Part | None = None
    layers: list[Layer] | None = None
    stage_layers: list[int] | None = None
    tension: Tension | None = None

    def stage_order(self, steps):
        """Resolve interleaved components without reordering stages within one component."""
        pending = {s["wear_index"]: iter(s["assembly"]) for s in steps}
        present = set()
        result = []
        for index in self.stage_layers:
            stage = next(pending[index], None) if index in pending else None
            if not stage:
                raise ValueError("Invalid stage selection")
            seams = stage.get("external_seams", [])
            if any(seam["pattern_a"] not in present for seam in seams):
                raise ValueError("Attachment before support")
            prefix = steps[index - 1]["request"]["prefix"]
            present.update(f"{prefix}_{role}" for role in stage["roles"])
            result.append(
                dict(
                    wear_index=index,
                    piece_stage=stage["piece_stage"],
                    roles=stage["roles"],
                    join_external_before_simulation=bool(seams),
                )
            )
        if any(next(it, None) for it in pending.values()):
            raise ValueError("Incomplete stage order")
        return result

    def next_call(self):
        if self.tension:
            return dict(
                tool="md_plan_tension",
                arguments=self.tension.model_dump(mode="json", exclude_unset=True),
            )
        if self.preview:
            return dict(
                tool="md_build_pattern_template",
                arguments=dict(
                    template=self.preview.component,
                    parameters=self.preview.parameters,
                    dry_run=True,
                    unit="mm",
                    auto_arrange=False,
                ),
            )
        if self.layers:
            return dict(
                tool="md_plan_layers",
                arguments=dict(
                    layers=[item.model_dump(exclude_unset=True) for item in self.layers],
                    unit="mm",
                ),
            )
        return None

    def validate_links(self, ids):
        if self.id in self.related or set(self.related) - ids:
            raise ValueError("Invalid related technique")
        if set(self.templates) - CATALOG.keys():
            raise ValueError("Unknown template")
        if set(self.default_for or []) - set(self.templates):
            raise ValueError("Unknown default template")
        if sum(e is not None for e in (self.preview, self.layers, self.tension)) > 1:
            raise ValueError("Ambiguous example")
        if self.tension:
            t = self.tension
            schedule(t.pulls, t.scales, t.release_groups, t.max_delta_pct, t.grips)
        if self.preview is not None:
            if self.preview.component not in self.templates:
                raise ValueError("Invalid preview target")
            generate(self.preview.component, parameters=self.preview.parameters)
        if self.layers is not None:
            steps = plan(self.layers, {}, "mm", "Preview", False)["steps"]
            if self.stage_layers is not None:
                return self.stage_order(steps)
        elif self.stage_layers is not None:
            raise ValueError("Missing layers")


class Pack(Record):
    schema_version: int = Field(ge=1, le=1)
    techniques: list[Technique] = Field(default_factory=list, max_length=256)
    components: list[Component] = Field(default_factory=list, max_length=256)
    combinations: list[Combination] = Field(default_factory=list, max_length=256)
    styles: list[Style] = Field(default_factory=list, max_length=256)


def _no_duplicates(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key")
    return result


def _read(resource):
    with resource.open("rb") as stream:
        raw = stream.read(1_000_001)
    if len(raw) > 1_000_000:
        raise ValueError("Pack too large")
    data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_no_duplicates)
    if _has_reference_metadata(data):
        raise ValueError("Unexpected source metadata")
    pack = Pack.model_validate(data)
    entries = pack.techniques + pack.components + pack.combinations + pack.styles
    if not entries:
        raise ValueError("Empty pack")
    return entries


def _normalize(s):
    s = unicodedata.normalize("NFKC", s).casefold()
    s = re.sub(r"(?<=[a-z])(?=[\u3400-\u9fff])|(?<=[\u3400-\u9fff])(?=[a-z])", " ", s)
    return re.sub(r"[\W_]+", " ", s).strip()


def _match(term, query):
    """Prefer complete terms in natural queries, then shorter lookups within a phrase."""
    if term.isascii():
        text = f" {query} "
        if f" {term} " in text or f" {term}s " in text:
            return True
        return len(query) >= 2 and f" {query} " in f" {term} "
    return term in query or (len(query) >= 2 and not query.isascii() and query in term)


class Knowledge:
    """One snapshot per server. Never read paths supplied by a tool caller."""

    def __init__(self, entries):
        self.by_id = {}
        self.fallback = False
        self.index = {}
        self.explicit_terms = {}
        self.templates = {}
        self.parents = {}
        for item in entries:
            if item.id in self.by_id:
                raise ValueError("Conflicting technique IDs")
            self.by_id[item.id] = item
            self.parents[item.id] = set()
        self.techniques = {k: v for k, v in self.by_id.items() if isinstance(v, Technique)}
        self.orders = {
            item.id: item.validate_links(self.techniques.keys())
            for item in self.techniques.values()
        }
        self.categories = sorted({s.category for s in self.by_id.values() if isinstance(s, Style)})
        for kind in (Technique, Component, Combination, Style):
            for item in self.by_id.values():
                if isinstance(item, kind):
                    self._index(item)

    def _link(self, item, keys, kind):
        if len(keys) != len(set(keys)):
            raise ValueError("Repeated construction reference.")
        for key in keys:
            if not isinstance(self.by_id.get(key), kind):
                raise ValueError(f"Invalid {kind.kind} reference in {item.id}.")
            self.parents[key].add(item.id)

    def _index(self, item):
        terms = [item.title, item.id, *item.terms]
        if isinstance(item, Technique):
            terms.extend([*item.fixes, *item.signals])
            templates = item.templates
        elif isinstance(item, Component):
            self._link(item, item.techniques, Technique)
            templates = item.templates
            if set(templates) - CATALOG.keys():
                raise ValueError("Unknown component template.")
        elif isinstance(item, Combination):
            self._link(item, item.components, Component)
            self._link(item, item.techniques, Technique)
            if item.layer_recipe and item.layer_recipe not in item.techniques:
                raise ValueError("Missing linked layer recipe.")
            layers = (
                self.techniques[item.layer_recipe].layers
                if item.layer_recipe
                else item.layers.values()
            )
            templates = sorted({layer.component for layer in layers or []})
            covered = set().union(*(self.templates[k] for k in item.components))
            if set(templates) - covered:
                raise ValueError(f"Missing component in {item.id}.")
            recipe = item
        else:
            self._link(item, [item.combination], Combination)
            templates = self.templates[item.combination]
            terms.append(item.category)
            recipe = self.by_id[item.combination]
        if isinstance(item, (Combination, Style)):
            self.construction(item.id)
            # An update must keep every offered choice buildable, including style defaults.
            for name, option in recipe.configurations.items():
                self.construction(item.id, parameters=option.parameters)
                terms.extend((name, option.title))
        self.templates[item.id] = templates
        self.explicit_terms[item.id] = {_normalize(t) for t in terms} - {""}
        self.index[item.id] = sorted(self.explicit_terms[item.id].union(map(_normalize, templates)))

    def construction(self, key, body=None, parameters=None, prefix="Draft", require_body=False):
        item = self.by_id.get(key)
        style = item if isinstance(item, Style) else None
        recipe = self.by_id[style.combination] if style else item
        if not isinstance(recipe, Combination):
            raise ValueError("Use a combination or style ID.")
        values = dict(style.parameters) if style else {}
        for alias, params in (parameters or {}).items():
            values[alias] = values.get(alias, {}) | params
        result = resolve(recipe, self.by_id, body or {}, values, prefix, require_body)
        if recipe.configurations:
            result["configurations"] = {
                name: choice.model_dump() for name, choice in recipe.configurations.items()
            }
        ids = self._technique_ids(recipe)
        checks = {k: self.by_id[k].check for k in [*recipe.components, recipe.id, key]}
        review_ids = [
            k
            for k in ("inspection.crossing", "inspection.views", "support.release")
            if k in self.techniques
        ]
        return dict(
            **result,
            id=key,
            combination=recipe.id,
            components=recipe.components,
            techniques=ids,
            procedure_steps=recipe.steps,
            checks=checks,
            review=dict(
                before_settle=["md_capture_views", "md_check_surface_crossings"],
                after_release=["md_capture_views", "md_check_surface_crossings"],
                ids=review_ids,
                on_intersection="Locate crossings in all views. Verify actual clearance, not just anchor readback. Reposition only new pieces. Never reset settled layers.",
            ),
            limit=recipe.limit,
        )

    def _technique_ids(self, recipe):
        return list(
            dict.fromkeys(
                [
                    *recipe.techniques,
                    *(t for k in recipe.components for t in self.by_id[k].techniques),
                ]
            )
        )

    @classmethod
    def load(cls):
        base = files(__package__)
        entries = [
            entry
            for name in (
                "assembly",
                "shaping",
                "volume",
                "support",
                "inspection",
                "components",
                "combinations",
                "styles",
            )
            for entry in _read(base.joinpath(name + ".json"))
        ]
        builtins = cls(entries)
        # Optional trusted, machine-local updates. Rebuild atomically on server restart.
        folder = os.environ.get("MD_MCP_KNOWLEDGE_DIR")
        if not folder:
            return builtins
        try:
            root = Path(folder)
            if not root.is_absolute() or not root.is_dir():
                raise ValueError("Expected absolute directory")
            patches = {}
            for path in sorted(root.glob("*.json")):
                if path.is_symlink() or path.resolve().parent != root.resolve():
                    raise ValueError("Invalid pack path")
                for item in _read(path):
                    old = builtins.by_id.get(item.id)
                    if item.id in patches or (
                        old and (item.kind != old.kind or item.revision <= old.revision)
                    ):
                        raise ValueError("Ambiguous or stale replacement")
                    patches[item.id] = item
            if not patches:
                raise ValueError("Empty update directory")
            return cls((builtins.by_id | patches).values())
        except (OSError, ValueError, TypeError, ArithmeticError, LookupError, RecursionError):
            # Do not expose local paths, validation inputs or partial revisions to clients.
            builtins.fallback = True
            return builtins

    def search(self, query, template, topic, limit, offset, kind="", category=""):
        if kind not in ("", "technique", "component", "combination", "style"):
            raise ValueError("Use technique, component, combination or style.")
        q = _normalize(query)
        if query and not q:
            raise ValueError("Use a construction term, symptom or component name.")
        parts = set(template.split("+")) if template else set()
        if parts - CATALOG.keys():
            raise ValueError("Unknown template. See md_list_pattern_templates.")
        hits = []
        for key, item in self.by_id.items():
            if (kind and item.kind != kind) or (
                category and getattr(item, "category", None) != category
            ):
                continue
            if parts and not parts.intersection(self.templates[key]):
                continue
            if topic and key.split(".")[0] != topic:
                continue
            matches = [term for term in self.index[key] if _match(term, q)]
            if q and not matches:
                continue
            # Exact and whole-term hits take precedence. When only a fragment
            # matches, do not award extra points for each phrase that contains it.
            direct = [t for t in matches if len(t) <= len(q)]
            matched = [t for t in direct if not any(t != other and t in other for other in direct)]
            score = sum(10 + min(len(t), 12) for t in matched) + 50 * (q in direct)
            # A template is indexed on every compatible detail. For an exact
            # template lookup, keep the buildable entry points on the first page.
            if (
                q in direct
                and isinstance(item, (Combination, Style))
                and any(q == _normalize(name) for name in self.templates[key])
            ):
                score += 1
            if not direct and matches:
                matched = matches
                score = 1
            # A compatible template can normalize to the same words as a
            # technique's own name. Prefer the explicit match on a score tie.
            explicit = any(t in self.explicit_terms[key] for t in matched)
            own_preview = (
                isinstance(item, Technique)
                and item.preview is not None
                and q == _normalize(item.preview.component)
            )
            hits.append(
                (-score, not own_preview, not explicit, key, dict(**item.summary(), matched=matched))
            )
        hits.sort()
        end = offset + limit
        return dict(
            categories=self.categories,
            topics=sorted({k.split(".")[0] for k in self.by_id}),
            total=len(hits),
            results=[h[-1] for h in hits[offset:end]],
            next_offset=end if end < len(hits) else None,
            next_tool="md_get_construction_guide" if offset < len(hits) else None,
        )

    def guides(self, ids):
        if len(ids) != len(set(ids)) or set(ids) - self.by_id.keys():
            raise ValueError("Use distinct IDs from md_search_knowledge.")
        result = []
        for key in ids:
            item = self.by_id[key]
            detail = item.model_dump(
                exclude={
                    "terms",
                    "signals",
                    "default_for",
                    "preview",
                    "layers",
                    "tension",
                    "stage_layers",
                    "joins",
                    "dimensions",
                    "settle_together",
                    "configurations",
                }
            )
            detail.update(
                kind=item.kind, templates=self.templates[key], used_by=sorted(self.parents[key])
            )
            if isinstance(item, Technique):
                if call := item.next_call():
                    detail["example_call"] = call
                if self.orders[key]:
                    detail["example_stage_order"] = self.orders[key]
            elif isinstance(item, (Style, Combination)):
                recipe = self.by_id[item.combination] if isinstance(item, Style) else item
                detail.update(
                    components=recipe.components,
                    techniques=self._technique_ids(recipe),
                    steps=recipe.steps,
                    limit=recipe.limit,
                    example_call=dict(tool="md_plan_construction", arguments=dict(id=key)),
                )
                if recipe.configurations:
                    detail["configurations"] = {
                        name: dict(
                            title=choice.title,
                            applies=choice.applies,
                            example_call=dict(
                                tool="md_plan_construction",
                                arguments=dict(
                                    id=key, parameters=choice.model_dump()["parameters"]
                                ),
                            ),
                        )
                        for name, choice in recipe.configurations.items()
                    }
            result.append(detail)
        return dict(
            guides=result,
            examples_only=True,
            guidance="Replace example dimensions, names, edges and positions with verified measurements and scene IDs. Preview before writing. Treat separate options as alternatives.",
        )

    def for_draft(self, template, parameters, signals):
        signals = set(signals)
        for field, value in parameters.items():
            component, _, key = field.rpartition(".")
            if component and component not in template.split("+"):
                continue
            if key == "fullness" and value > 1:
                signals.add("gathered_edge")
            if not value:
                continue
            signals.add("param:" + key)
            if isinstance(value, str):
                signals.add("value:" + value)
        return self.hints(template, signals, draft=True)

    def hints(self, template="", signals=(), *, draft=False):
        parts = set(template.split("+")) if template else set()
        signals = set(signals)
        ranked = []
        for item in self.techniques.values():
            matched = signals.intersection(item.signals)
            defaults = (
                item.default_for if draft and item.default_for is not None else item.templates
            )
            if matched or parts.intersection(defaults):
                primary = bool(item.templates and item.templates[0] in parts)
                ranked.append((-len(matched), not primary, item.id, item))
        if not ranked:
            return {}
        selected = [item for *_, item in sorted(ranked)[:6]]
        links = list(
            dict.fromkeys(
                k
                for i in selected
                for k in sorted(self.parents[i.id])
                if not parts or parts.intersection(self.templates[k])
            )
        )
        return dict(
            knowledge=dict(
                related_structures=links[:6],
                tool="md_get_construction_guide",
                ids=[item.id for item in selected],
                checks={item.id: item.check for item in selected},
                using_fallback=self.fallback,
            )
        )
