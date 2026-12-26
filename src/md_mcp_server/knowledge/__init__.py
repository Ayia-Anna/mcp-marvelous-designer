"""Validated construction techniques, indexed without a host or network connection."""

import json
import os
import re
import unicodedata
from importlib.resources import files
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from ..cad.blocks import CATALOG, generate
from ..cad.tension import Grip, Pull, Scale, schedule
from ..cad.wardrobe import Layer, plan

Key = Annotated[
    str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*$", max_length=80)
]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]
_SOURCE = re.compile(
    r"(?i)://|www\.|[a-z]:[\\/]|[/\\]{2}|(?:^|\s)[/~\\]|[\w-]+\.(?:md|zprj|zpac|avt|mp4|srt|png|jpg|pdf)\b|"
    r"\b(?=[a-z0-9]{11,}\b)(?=[a-z0-9]*\d)[a-z][a-z0-9]+\b|\d{1,2}:\d{2}|[\w.-]+@[\w.-]+|教程|来源|第.{1,4}集"
)


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Part(Record):
    component: str
    parameters: dict[str, float | int | str] = Field(default_factory=dict)


class Tension(Record):
    grips: list[Grip] = Field(default_factory=list)
    pulls: list[Pull] = Field(default_factory=list)
    scales: list[Scale] = Field(default_factory=list)
    release_groups: list[list[str]] = Field(default_factory=list)
    max_delta_pct: int = 10


class Technique(Record):
    id: Key
    revision: int = Field(ge=1)
    title: Text
    terms: list[Text] = Field(min_length=1)
    applies: Text
    inputs: list[Text]
    steps: list[Text] = Field(min_length=1)
    check: Text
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

    def summary(self):
        return dict(id=self.id, revision=self.revision, title=self.title, applies=self.applies)


class Pack(Record):
    schema_version: int = Field(ge=1, le=1)
    techniques: list[Technique] = Field(min_length=1, max_length=256)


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
    if _SOURCE.search(json.dumps(data, ensure_ascii=False)):
        raise ValueError("Unexpected source metadata")
    return Pack.model_validate(data).techniques


def _normalize(s):
    s = unicodedata.normalize("NFKC", s).casefold()
    s = re.sub(r"(?<=[a-z])(?=[\u3400-\u9fff])|(?<=[\u3400-\u9fff])(?=[a-z])", " ", s)
    return re.sub(r"[\W_]+", " ", s).strip()


def _match(term, query):
    if term.isascii():
        return f" {term} " in f" {query} " or f" {term}s " in f" {query} "
    return term in query


class Knowledge:
    """One snapshot per server. Never read paths supplied by a tool caller."""

    def __init__(self, entries):
        self.by_id = {}
        self.fallback = False
        self.index = {}
        for item in entries:
            if item.id in self.by_id:
                raise ValueError("Conflicting technique IDs")
            self.by_id[item.id] = item
            terms = [item.title, item.id, *item.terms, *item.fixes, *item.signals, *item.templates]
            self.index[item.id] = sorted({_normalize(t) for t in terms} - {""})
        self.orders = {
            item.id: item.validate_links(self.by_id.keys()) for item in self.by_id.values()
        }

    @classmethod
    def load(cls):
        base = files(__package__)
        entries = [
            entry
            for name in ("assembly", "shaping", "volume", "support", "inspection")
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
                    if item.id in patches or (old and item.revision <= old.revision):
                        raise ValueError("Ambiguous or stale replacement")
                    patches[item.id] = item
            if not patches:
                raise ValueError("Empty update directory")
            return cls((builtins.by_id | patches).values())
        except (OSError, ValueError, TypeError, ArithmeticError, LookupError, RecursionError):
            # Do not expose local paths, validation inputs or partial revisions to clients.
            builtins.fallback = True
            return builtins

    def search(self, query, template, topic, limit, offset):
        q = _normalize(query)
        if query and not q:
            raise ValueError("Use a construction term, symptom or component name.")
        parts = set(template.split("+")) if template else set()
        if parts - CATALOG.keys():
            raise ValueError("Unknown template. See md_list_pattern_templates.")
        hits = []
        for key, item in self.by_id.items():
            if parts and not parts.intersection(item.templates):
                continue
            if topic and key.split(".")[0] != topic:
                continue
            matches = [term for term in self.index[key] if _match(term, q)]
            if q and not matches:
                continue
            # Avoid counting nested synonyms twice, e.g. a cuff and a cuff band.
            matched = [
                t for t in matches if not any(t != other and t in other for other in matches)
            ]
            score = sum(10 + min(len(t), 12) for t in matched) + 50 * (q in matched)
            hits.append((-score, key, dict(**item.summary(), matched=matched)))
        hits.sort()
        end = offset + limit
        return dict(
            topics=sorted({k.split(".")[0] for k in self.by_id}),
            total=len(hits),
            results=[h[2] for h in hits[offset:end]],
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
                }
            )
            if call := item.next_call():
                detail["example_call"] = call
            if self.orders[key]:
                detail["example_stage_order"] = self.orders[key]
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
            signals.add("param:" + key)
            if isinstance(value, str):
                signals.add("value:" + value)
        return self.hints(template, signals, draft=True)

    def hints(self, template="", signals=(), *, draft=False):
        parts = set(template.split("+")) if template else set()
        signals = set(signals)
        ranked = []
        for item in self.by_id.values():
            matched = signals.intersection(item.signals)
            defaults = (
                item.default_for if draft and item.default_for is not None else item.templates
            )
            if matched or parts.intersection(defaults):
                primary = bool(item.templates and item.templates[0] in parts)
                ranked.append((-len(matched), not primary, item.id, item))
        if not ranked:
            return {}
        selected = [item for *_, item in sorted(ranked)[:5]]
        return dict(
            knowledge=dict(
                tool="md_get_construction_guide",
                ids=[item.id for item in selected],
                checks={item.id: item.check for item in selected},
                using_fallback=self.fallback,
            )
        )
