"""Straight turnbacks and named joins for internal channel seams."""

from .draft import Draft, Piece


def add_return(d: Draft, piece: Piece, width: float, depth: float, start: float):
    """The free edge doubles back to the stitch line across the fold."""
    if depth < 5 or width < 24:
        raise ValueError("Allow at least 5 mm of turnback and a 24 mm wide straight edge.")
    x = piece.start[0]
    for label, y in (("hem_fold", start + depth), ("turnback", start + 2 * depth)):
        piece.guide(label, (x + 1, y), (x + width - 1, y))
    d.finishing.append(
        f"{piece.name}: pre-turn at hem_fold, then sew the free edge to turnback in material order. "
        "Check the fold side and whether the mesh resolves the return. No fold or internal seam applied."
    )


def guide(role, label):
    return dict(role=role, guide=label, segment=0)


def edge(role, label):
    return dict(role=role, edge=label)


def join(kind, first, second, *, reverse=False, shared=False):
    return dict(
        kind=kind,
        first=first,
        second=second,
        turned=not shared,
        shared_support=shared,
        pairing="start_to_end" if reverse else "start_to_start",
    )


def return_plan(role, edge_label):
    return dict(
        rows=[],
        pending_joins=[join("turnback", edge(role, edge_label), guide(role, "turnback"))],
        elastic_applied=False,
        internal_seams_applied=False,
    )
