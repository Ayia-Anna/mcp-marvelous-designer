"""Plan contact and overlap along a material edge, independent of Avatar point names."""

from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Span(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    action: Literal["free", "rest", "wrap", "attach", "over", "under", "knot"]
    support: str = ""  # surface, support edge, or matching crossing ID
    length: float | None = Field(default=None, gt=0)
    girth: float | None = Field(default=None, gt=0)
    turns: float = Field(default=1, gt=0, le=20)
    ease: float = Field(default=0, ge=0)


def route(spans, scale, available):
    if not 1 <= len(spans) <= 64:
        raise ValueError("Use one to 64 path segments.")
    cursor = 0.0
    contacts = []
    crossings = defaultdict(list)
    schedule = []
    for i, s in enumerate(spans):
        support = s.support.strip()
        if s.action != "free" and not support:
            raise ValueError(f"Segment {i + 1} needs a support or crossing ID.")
        if s.action in ("over", "under"):
            crossings[support].append(s.action)
        if (s.length is None) == (s.girth is None):
            raise ValueError("Give either measured length or wrap girth for each segment.")
        if (s.girth is not None and s.action != "wrap") or (s.turns != 1 and s.girth is None):
            raise ValueError("Only a girth-based wrap accepts turns.")
        if s.action in ("rest", "wrap", "attach"):
            contacts.append(i + 1)
        end = cursor + scale * ((s.length if s.length is not None else s.girth * s.turns) + s.ease)
        if end > available + 0.001:
            raise ValueError(
                f"Path exceeds the {available:.2f} mm edge by {end - available:.2f} mm at step {i + 1}."
            )
        schedule.append(
            dict(action=s.action, support=support, start_mm=round(cursor, 3), end_mm=round(end, 3))
        )
        cursor = end
    if not contacts:
        raise ValueError("Specify a supporting surface, wrap or attachment before release.")
    if any(sorted(pair) != ["over", "under"] for pair in crossings.values()):
        raise ValueError("Each named crossing needs one over and one under segment.")
    return dict(
        path=schedule,
        support_segments=contacts,
        unallocated_mm=round(max(0, available - cursor), 3),
        placed_in_3d=False,
        review="Follow material order, establish supports, check both sides of crossings, then progressively release temporary constraints.",
    )
