"""Rest-length budgets for a segmented opening and its parallel elastic lines."""

from fractions import Fraction
from math import ceil
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

Length = Annotated[float, Field(strict=True, gt=0, le=1_000_000, allow_inf_nan=False)]
Total = Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]
Step = Annotated[int, Field(strict=True, ge=1, le=25)]
Label = Annotated[str, Field(min_length=1, max_length=100)]


class ChannelSegment(BaseModel):
    """A span in walking order. Parallel lines share its target and do not add length."""

    model_config = ConfigDict(extra="forbid")
    name: Label
    cut_length_mm: Length
    target_length_mm: Length | None = None
    parallel_cut_lengths_mm: dict[Label, Length] = Field(default_factory=dict)


_SEGMENTS = TypeAdapter(Annotated[list[ChannelSegment], Field(min_length=1, max_length=64)])
_TOTAL = TypeAdapter(Total)
_STEP = TypeAdapter(Step)


def _unique(names):
    keys = [name.strip().casefold() for name in names]
    if not all(keys) or len(set(keys)) != len(keys):
        raise ValueError(
            "Use unique nonblank segment names and distinguish parallel lines within each segment."
        )


def _line(name, cut, target):
    ratio = target / cut
    if not Fraction(1, 100) <= ratio <= 1:
        raise ValueError(
            f"Check {name!r}. The shared target must be 1% to 100% of each cut length."
        )
    edge = round(100 * ratio)
    return dict(
        name=name.strip(),
        cut_length_mm=float(cut),
        target_length_mm=float(target),
        ratio=float(ratio),
        edge_ratio_pct=edge,
        edge_error_mm=float(cut * edge / 100 - target),
    ), ratio


def plan_channel(
    segments: list[ChannelSegment],
    target_total_mm: Total | None = None,
    max_step_pct: Step = 10,
) -> dict:
    """Account for each serial span once, and compute each row from its original cut."""
    segments = _SEGMENTS.validate_python(segments)
    step = _STEP.validate_python(max_step_pct)
    _unique(s.name for s in segments)
    if sum(1 + len(s.parallel_cut_lengths_mm) for s in segments) > 64:
        raise ValueError("Use at most 64 lines including parallel rows.")

    # Decimal inputs near a closed budget must not manufacture a tiny residual span.
    cuts = [Fraction(str(s.cut_length_mm)) for s in segments]
    targets = [
        Fraction(str(s.target_length_mm)) if s.target_length_mm is not None else None
        for s in segments
    ]
    fixed = sum(t for t in targets if t is not None)
    free = sum(c for c, t in zip(cuts, targets, strict=True) if t is None)
    if target_total_mm is None and free:
        raise ValueError("Supply target_total_mm or a target_length_mm for every segment.")
    total = (
        fixed if target_total_mm is None else Fraction(str(_TOTAL.validate_python(target_total_mm)))
    )
    if free and not fixed < total <= fixed + free:
        raise ValueError(
            "The remaining budget must be positive and cannot exceed the remaining cut length."
        )
    if not free and total != fixed:
        raise ValueError("Explicit targets must sum to target_total_mm.")

    budget = []
    lines = []
    offset = 0
    for segment, cut, target in zip(segments, cuts, targets, strict=True):
        _unique([segment.name, *segment.parallel_cut_lengths_mm])
        assigned = target if target is not None else cut * (total - fixed) / free
        row, ratio = _line(segment.name, cut, assigned)
        lines.append((row, ratio))
        row.update(
            allocation="specified" if target is not None else "proportional",
            target_span_mm=[float(offset), float(offset + assigned)],
            parallel=[],
        )
        for name, length in segment.parallel_cut_lengths_mm.items():
            other, other_ratio = _line(name, Fraction(str(length)), assigned)
            lines.append((other, other_ratio))
            row["parallel"].append(other)
        offset += assigned
        budget.append(row)

    # Synchronize all rows. Each setting is absolute, including after the first trial.
    count = ceil(100 * (1 - min(ratio for _, ratio in lines)) / step)
    for row, ratio in lines:
        trials = [1 - (1 - ratio) * i / count for i in range(1, count + 1)]
        row["trial_ratios"] = [float(r) for r in trials]
        row["edge_trial_pct"] = [round(100 * r) for r in trials]
    return dict(
        local_only=True,
        cut_total_mm=float(sum(cuts)),
        target_total_mm=float(total),
        edge_total_error_mm=sum(s["edge_error_mm"] for s in budget),
        stage_count=count,
        segments=budget,
        checks=[
            "Walk each line between balance marks in the uncontracted pattern. Exclude unused allowances and free tails. Verify overlap and closure separately.",
            "Parallel rows and shared seams count once. Divide the same net target by each active line's own cut length. Never multiply the ratios. Budget a different path or height separately.",
            "Trial settings start from 100% and replace the previous setting. Use fractional trial_ratios for both edge and internal edits in md_prepare_native_copy. Live contour edits via md_set_pattern_properties use integer edge_trial_pct. Review rounding error in mm.",
            "These are nominal resting lengths. Check stretch, ease, clearance and support before loading. Simulate and inspect each stage and remeasure after release.",
        ],
    )
