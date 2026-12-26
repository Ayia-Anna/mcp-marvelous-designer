"""Test an explicit contrast region. This is not garment segmentation."""

from typing import Literal

from PIL import Image, ImageChops
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .._plugin.md_bridge.inputs import point_name


class VisibilityGoal(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    view: Literal["front", "back", "left", "right"]
    region: tuple[float, float, float, float] = Field(
        description="Left, top, right, bottom relative to foreground bounds, 0..1."
    )
    rgb: tuple[int, int, int]
    tolerance: int = Field(default=32, ge=1, le=90)
    minimum: float = Field(default=0.65, gt=0, le=1)
    patterns: list[str] = Field(
        default_factory=list,
        max_length=24,
        description="Exact pattern names to re-seat on their existing anchors if hidden.",
    )

    @model_validator(mode="after")
    def validate_region(self):
        x, y, u, v = self.region
        if not (0 <= x < u <= 1 and 0 <= y < v <= 1 and all(0 <= c <= 255 for c in self.rgb)):
            raise ValueError("Expected a normalized positive rectangle and RGB bytes.")
        if any(not n.strip() for n in self.patterns) or len(set(self.patterns)) != len(
            self.patterns
        ):
            raise ValueError("Use distinct nonempty pattern names.")
        return self

    def measure(self, frames, stats):
        view = stats["views"].get(self.view)
        if not view or view["flags"] or not view["bounds"]:
            return dict(status="unobservable")
        x, y, r, b = view["bounds"]
        box = [
            round(i + t * s)
            for i, t, s in zip((x, y, x, y), self.region, (r - x, b - y, r - x, b - y), strict=True)
        ]
        crop = frames[self.view].crop(box)
        if min(crop.size) < 5:
            return dict(status="unobservable")
        diff = ImageChops.difference(crop, Image.new("RGB", crop.size, self.rgb))
        a, b, c = diff.split()
        hist = ImageChops.lighter(ImageChops.lighter(a, b), c).histogram()
        fraction = sum(hist[: self.tolerance + 1]) / sum(hist)
        return dict(
            status="visible" if fraction >= self.minimum else "below_target",
            coverage=round(fraction, 5),
            box_px=box,
        )


def reseat_targets(scene, names):
    assignments = []
    for name in names:
        matches = [p for p in scene["patterns"] if p["name"] == name]
        if len(matches) != 1:
            raise ValueError(f"Expected one pattern named {name}.")
        point = point_name(matches[0].get("arrangement"))
        if not point:
            raise ValueError(f"No readable arrangement for {name}.")
        assignments.append(dict(pattern_name=name, arrangement_name=point))
    return assignments
