"""Periodic yarn repeats for procedural base-colour maps."""

from __future__ import annotations

import io
from typing import Annotated

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field


class Stripe(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    color: str = Field(pattern=r"^#[0-9A-Fa-f]{6}$")
    width: int = Field(ge=1, le=2048, description="Stripe width in pixels")


Repeat = Annotated[list[Stripe], Field(min_length=1, max_length=128)]


def windowpane() -> Repeat:
    """An offset double check with a narrow brass overcheck."""
    pine, shadow, ink = "#176551", "#104148", "#092B36"
    jade, brass = "#BAEBD4", "#FFCD80"
    bands = [
        (pine, 98),
        (shadow, 30),
        (ink, 18),
        (jade, 12),
        (ink, 14),
        (jade, 12),
        (ink, 18),
        (shadow, 30),
        (pine, 68),
        (shadow, 10),
        (brass, 10),
        (shadow, 10),
        (pine, 28),
        (shadow, 9),
        (ink, 6),
        (shadow, 9),
        (pine, 18),
    ]
    return [Stripe(color=color, width=width) for color, width in bands]


def _yarns(stripes: Repeat) -> bytes:
    size = sum(s.width for s in stripes)
    if not 4 <= size <= 2048 or size % 4:
        raise ValueError(
            "Each repeat must total 4..2048 pixels in multiples of four for 2/2 twill."
        )
    return b"".join(bytes.fromhex(s.color[1:]) * s.width for s in stripes)


def plaid_tile(warp: Repeat, weft: Repeat | None = None) -> Image.Image:
    """Blend orthogonal yarns with a continuous four-pixel twill across tile seams."""
    vertical = _yarns(warp)
    horizontal = vertical if weft is None else _yarns(weft)
    w, h = len(vertical) // 3, len(horizontal) // 3
    columns = Image.frombytes("RGB", (w, 1), vertical)
    rows = Image.frombytes("RGB", (1, h), horizontal)
    # Subpixel yarn coverage keeps thin lines readable at reduced viewing sizes.
    cycle = bytes((196, 196, 59, 59))
    block = b"".join((cycle[i:] + cycle[:i]) * (w // 4) for i in range(4))
    mask = Image.frombytes("L", (w, h), block * (h // 4))
    return Image.composite(
        columns.resize((w, h), Image.Resampling.NEAREST),
        rows.resize((w, h), Image.Resampling.NEAREST),
        mask,
    )


def encode_tile(tile: Image.Image) -> bytes:
    out = io.BytesIO()
    tile.save(out, format="PNG", dpi=(140, 140))
    return out.getvalue()
