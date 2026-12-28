"""Parametric prototypes. All construction functions consume millimetres."""

import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from . import (
    channels,
    drape,
    fullness,
    home,
    hood,
    lower,
    neckline,
    pleats,
    raglan,
    relaxed,
    shaping,
    styles,
    triplets,
    two_piece_sleeve,
    upper,
)
from .draft import Draft


@dataclass(frozen=True)
class Field:
    default: float | str
    low: float
    high: float
    description: str
    unit: str = "mm"
    choices: tuple[str, ...] = ()


def choice(default, *others):
    return Field(default, 0, 0, "Allowed values in choices", "choice", (default, *others))


# These are construction limits, not grading rules or gender/size tables.
BODY = {
    "chest": Field(920, 200, 3500, "Full chest/bust circumference"),
    "waist": Field(760, 150, 3500, "Waist circumference at pattern waistline"),
    "hip": Field(980, 200, 4000, "Full hip circumference"),
    "shoulder_span": Field(390, 80, 1200, "Shoulder tip to tip, across back"),
    "neck_width": Field(160, 35, 650, "Horizontal distance between neck/shoulder points"),
    "armhole_depth": Field(220, 60, 850, "Neck shoulder point down to underarm level"),
    "bodice_length": Field(430, 130, 1500, "Neck shoulder point down to waist"),
    "upper_arm": Field(290, 50, 1300, "Upper arm circumference"),
    "hip_depth": Field(190, 45, 700, "Waist down to full hip level"),
    "rise": Field(280, 80, 1000, "Waist down to seated crotch level"),
}
EASE = {
    "waist_ease": Field(60, 0, 700, "Total added waist circumference"),
    "hip_ease": Field(70, 0, 800, "Total added hip circumference"),
    "chest_ease": Field(100, 0, 850, "Total added chest circumference"),
    "arm_ease": Field(60, 0, 450, "Total added upper arm circumference"),
}
STYLE = {
    "underarm_rounding": Field(
        0,
        0,
        1,
        "Ease the lower armscye towards horizontal. Recheck both arcs, cap and sleeve reach.",
        "ratio",
    ),
    "lift_ratio": Field(
        0.46, 0.2, 0.65, "Fraction of side length raised at the overlay corner", "ratio"
    ),
    "side_fullness": Field(1.5, 1, 2.5, "Cut length / receiving depth on the lifted side", "ratio"),
    "long_fullness": Field(1.10, 1, 1.6, "Length factor on the opposite side", "ratio"),
    "wrap_ease": Field(0, 0, 200, "Additional width across the outer front at hip and hem"),
    "hem_taper": Field(0, 0, 300, "Total reduction below the raised corners around the hem"),
    "back_dart_extra": Field(
        0, 0, 60, "Additional intake per rear dart. Transfers hip width from front to back."
    ),
    "mount_width": Field(
        0, 0, 150, "Free centre edge on straight front stand for an external attachment"
    ),
    "fall_depth": Field(0, 0, 180, "Turnover depth. Zero keeps the stand only."),
    "fall_spread": Field(36, 0, 200, "Extra outer length per turnover panel"),
    "facing_width": Field(0, 0, 140, "Width of front facing from opening edge"),
    "closure": choice("open", "edge_stitches", "continuous", "buttons"),
    "lapel_construction": choice("cut_on", "seamed"),
    "button_count": Field(4, 1, 12, "Number of fastening positions", "count"),
    "button_diameter": Field(18, 8, 45, "Button diameter or fixed seam link length"),
    "end_margin": Field(48, 12, 180, "First and last button to opening end"),
    "shaping": choice("waist", "side_bust", "princess", "double_ended"),
    "apex_above_waist": Field(
        0, 0, 800, "Measured bust apex height from waist. Required for side transfer."
    ),
    "apex_setback": Field(25, 5, 100, "Back off the bust point along dart bisector"),
    "side_entry_ratio": Field(0.68, 0.2, 0.9, "Fraction from waist up the side seam", "ratio"),
    "lower_dart_length": Field(130, 30, 400, "Waist to lower tip of double-ended panel"),
    "lower_flare": Field(50, 0, 300, "Additional hem width per quarter"),
    "pleat_type": choice("knife", "knife_reverse", "box", "inverted_box", "accordion"),
    "waist_finish": choice("gather", "tucks", "triplet"),
    "pleat_count": Field(16, 3, 36, "Triplet repeats around the entire waist", "count"),
    "triplet_ease": Field(0, 0, 450, "Total extra folded edge eased onto the waistband"),
    "sailor_inset": Field(
        0, 0, 1, "0 loose sailor collar, 1 stitched V inset and back yoke", "count"
    ),
    "dart_intake": Field(0, 0, 90, "Width removed by each of two darts per panel, zero disables"),
    "front_dart_intake": Field(
        0, 0, 90, "Per front dart before transfer. Omit to inherit dart_intake. Zero disables."
    ),
    "back_dart_intake": Field(
        0, 0, 90, "Per back waist dart. Omit to inherit dart_intake. Zero disables."
    ),
    "transfer_ratio": Field(
        1, 0, 1, "Fraction of the front dart angle pivoted to the side in side_bust mode", "ratio"
    ),
    "dart_curve": Field(
        0, -0.2, 0.2, "Leg midpoint bow towards the intake as a fraction of mouth width", "ratio"
    ),
    "back_shoulder_intake": Field(0, 0, 45, "Per back shoulder dart opening. Zero disables."),
    "back_shoulder_length": Field(
        80, 15, 300, "Back shoulder dart depth perpendicular to its mouth"
    ),
    "back_shoulder_position": Field(
        0.45, 0.2, 0.8, "Dart position on closed shoulder measured from neck", "ratio"
    ),
    "dart_spacing": Field(180, 30, 900, "Centre-to-centre distance between waist darts"),
    "front_dart_length": Field(95, 20, 450, "Front dart depth measured perpendicular to waist"),
    "back_dart_length": Field(130, 20, 500, "Back dart depth measured perpendicular to waist"),
    "sailor_width": Field(90, 20, 300, "Collar width along each shoulder"),
    "bib_depth": Field(180, 45, 600, "Square back collar depth"),
    "cuff_height": Field(40, 10, 200, "Separate cuff band height added below sleeve"),
    "pleats_per_panel": Field(8, 2, 20, "Knife pleats on each of two panels", "count"),
    "pleat_depth": Field(35, 5, 150, "Underfold depth, twice this is added per pleat"),
    "band_height": Field(35, 10, 160, "Waistband height above skirt"),
    "sweep": Field(1, 0.5, 1, "Fraction of one circle, 0.5 half to 1 full", "ratio"),
    "hem_band": Field(35, 0, 200, "Separate trim included in skirt length, zero for one-piece hem"),
    "jacket_extension": Field(255, 80, 650, "Waist to jacket hem"),
    "break_depth": Field(
        300, 105, 950, "Vertical distance from neck shoulder point to lapel break"
    ),
    "lapel_width": Field(78, 25, 230, "Horizontal reach of lapel point from centre front"),
    "overlap": Field(20, 0, 100, "Extension of each front beyond centre"),
    "shoulder_drop": Field(35, 0, 200, "Vertical drop to shoulder tip"),
    "hem_balance": Field(
        0,
        -40,
        40,
        "Free waist hem only. Positive lowers front centre and raises back by half each.",
    ),
    "front_back_balance": Field(
        0, -80, 80, "Front shoulder-to-waist length minus back. Split about bodice_length."
    ),
    "front_neck_depth": Field(95, 10, 450, "Front neck drop"),
    "front_neck_shape": choice("round", "v"),
    "neck_partition": choice("whole", "front", "both"),
    "back_neck_depth": Field(28, 5, 250, "Back neck drop"),
    "armhole": Field(420, 90, 2000, "Combined front and back armhole arc on one side"),
    "front_armhole": Field(
        0,
        0,
        2000,
        "Front arc from underarm to shoulder. Supply with back_armhole, or leave both zero for equal halves.",
    ),
    "back_armhole": Field(
        0, 0, 2000, "Back arc from underarm to shoulder. Supply with front_armhole."
    ),
    "sleeve_length": Field(560, 80, 1700, "Sleeve crown to cuff, vertical"),
    "cuff": Field(235, 45, 1500, "Finished cuff circumference"),
    "front_neck": Field(275, 55, 1800, "Full front neckline arc"),
    "back_neck": Field(180, 55, 1800, "Full back neckline arc"),
    "hood_depth": Field(296, 40, 900, "Upper side depth, check against head profile"),
    "hood_height": Field(370, 60, 1150, "Centre front neck to crown"),
    "collar_height": Field(36, 10, 250, "Band height"),
    "collar_flare": Field(0, 0, 350, "Added outer arc per collar panel, zero for stand"),
    "skirt_length": Field(650, 90, 2400, "Waist to hem"),
    "hem_flare": Field(320, 0, 4500, "Total hem circumference beyond finished hip"),
    "leg_length": Field(740, 80, 1800, "Crotch level to hem, vertical"),
    "leg_opening": Field(430, 90, 1750, "Finished circumference of one leg at hem"),
    "front_extension": Field(50, 10, 330, "Front crotch extension"),
    "back_extension": Field(90, 15, 450, "Back crotch extension"),
}


@dataclass(frozen=True)
class Template:
    description: str
    fields: dict[str, Field]
    builders: tuple[Callable, ...]
    category: str = "apparel"


def garment(description, keys, *builders, **overrides):
    fields = BODY | EASE | STYLE | overrides
    return Template(description, {k: fields[k] for k in keys.split()}, builders)


def textile(description, builder, width, length, **extras):
    fields = {
        "width": Field(width, 30, 15000, "Object width"),
        "length": Field(length, 30, 15000, "Object length or seat depth"),
    }
    return Template(description, fields | extras, (builder,), "home")


UPPER = "chest waist shoulder_span neck_width armhole_depth bodice_length chest_ease waist_ease shoulder_drop front_neck_depth back_neck_depth"
SLEEVE = "upper_arm arm_ease sleeve_length cuff"
COLLAR = "collar_height collar_flare fall_depth fall_spread mount_width"
LOWER = "waist waist_ease hip hip_ease hip_depth"
SKIRT = LOWER + " skirt_length hem_flare"
COVER = dict(
    width_ease=Field(20, 0, 700, "Total extra width"),
    length_ease=Field(20, 0, 700, "Total extra length"),
)
THICK = Field(130, 10, 2000, "Box height or cushion thickness")
SAILOR = UPPER + " " + SLEEVE + " sailor_width bib_depth cuff_height sailor_inset"
PLEAT_ANGLES = {
    f"{kind}{suffix}_angle": Field(
        default, 0, 360, f"{kind.title()} {position}. Integer degrees, 180 is flat.", "deg"
    )
    for kind, default in (("ridge", 120), ("valley", 240))
    for suffix, position in (
        ("", "centre line"),
        ("_lead", "parallel guide with crease_spacing, left for knife and right for knife_reverse"),
        (
            "_trail",
            "parallel guide with crease_spacing, right for knife and left for knife_reverse",
        ),
    )
}
TRIPLET = {
    **PLEAT_ANGLES,
    "lock_length": Field(0, 0, 4000, "Triplet root stitching depth, zero for immediate release"),
    "crease_spacing": Field(0, 0, 40, "Triplet crease to each parallel guide, zero for single"),
    "hem_turnback": Field(0, 0, 240, "Triplet hem extension folded to the inside"),
    "trim_count": Field(0, 0, 4, "Separate crosswise strips on the triplet panel", "count"),
    "trim_width": Field(10, 5, 180, "Width of each trim strip"),
    "trim_offset": Field(25, 1, 3000, "Lowest trim edge above the finished hem"),
    "trim_gap": Field(10, 1, 600, "Clear gap between consecutive trims"),
}
STYLE.update(TRIPLET)
PLEATS = (
    "waist waist_ease hip hip_ease skirt_length pleats_per_panel pleat_depth band_height "
    "pleat_type waist_finish pleat_count triplet_ease " + " ".join(TRIPLET)
)
CIRCLE = "waist waist_ease skirt_length sweep hem_band"
JACKET = (
    UPPER.replace("front_neck_depth ", "")
    + " "
    + SLEEVE
    + " hip hip_ease jacket_extension break_depth lapel_width overlap collar_height closure lapel_construction facing_width button_count button_diameter end_margin"
)
PANTS = LOWER + " rise leg_length leg_opening front_extension back_extension"


def styled(description, keys, *builders, **defaults):
    template = garment(description, keys, *builders)
    for key, value in defaults.items():
        template.fields[key] = replace(template.fields[key], default=value)
    return template


DARTS = " dart_intake dart_spacing front_dart_length back_dart_length"

TRANSFER = DARTS + " shaping apex_above_waist apex_setback side_entry_ratio"
EXTENSION = " lower_dart_length lower_flare"
SHAPING = TRANSFER + EXTENSION
BODY_DARTS = (
    TRANSFER + " front_dart_intake back_dart_intake transfer_ratio dart_curve front_back_balance "
    "back_shoulder_intake back_shoulder_length back_shoulder_position"
)

STRIP = dict(
    length=Field(1420, 40, 12000, "End to end"),
    end_width=Field(40, 8, 900, "Narrow end or attachment width"),
    middle_width=Field(30, 8, 900, "Neck of the strip"),
    tip_width=Field(74, 8, 900, "Wide end width"),
    point_depth=Field(30, 0, 300, "Tip depth. Zero gives a square end"),
)

CATALOG = {
    "hood_pair": garment(
        "Separate single-layer hood. Supply full symmetric front and back neckline arcs. Join the four free base edges to a divided support.",
        "front_neck back_neck hood_depth hood_height",
        hood.standalone,
    ),
    "relaxed_top": garment(
        "Extended shoulder with separately fitted sleeve arcs, single-layer bands, optional hood and optional pocket. Enable each attachment independently.",
        UPPER
        + " "
        + SLEEVE
        + " front_back_balance shoulder_extension armhole_ease underarm_rounding cap_ratio "
        "body_extension cuff_height hem_height hem_ratio cuff_ratio hood_enabled hood_depth hood_height "
        "hood_lining pocket_enabled pocket_width pocket_height pocket_clearance",
        relaxed.shell,
        shoulder_extension=Field(48, 0, 350, "Added length along each existing shoulder slope"),
        armhole_ease=Field(52, 0, 320, "Added depth below body armhole level"),
        underarm_rounding=replace(STYLE["underarm_rounding"], default=0.85),
        cap_ratio=Field(
            1,
            0.85,
            1.12,
            "Cap length / corresponding armhole arc. Test stretch before shortening.",
            "ratio",
        ),
        body_extension=Field(
            115, 0, 800, "From waist to lower joining edge. Use waist_ease to reach the target hem."
        ),
        chest_ease=replace(EASE["chest_ease"], default=240),
        waist_ease=replace(EASE["waist_ease"], default=340),
        arm_ease=replace(EASE["arm_ease"], default=145),
        cuff=replace(
            STYLE["cuff"], default=260, description="Sleeve opening before attaching the cuff"
        ),
        sleeve_length=replace(
            STYLE["sleeve_length"], default=505, description="Moved shoulder to wrist band join"
        ),
        cuff_height=Field(48, 0, 250, "Finished cuff depth, zero omits"),
        hem_height=Field(52, 0, 250, "Finished hem band depth, zero omits"),
        cuff_ratio=Field(0.85, 0.5, 1, "Cuff circumference / sleeve opening", "ratio"),
        hem_ratio=Field(0.93, 0.5, 1, "Band circumference / body hem", "ratio"),
        hood_enabled=Field(0, 0, 1, "Add two panels matched to four neck arcs", "count"),
        hood_lining=Field(0, 0, 1, "Add mirrored inner panels", "count"),
        pocket_enabled=Field(0, 0, 1, "Add a pocket with two free side entries", "count"),
        pocket_width=Field(342, 70, 1200, "Full bottom edge"),
        pocket_height=Field(196, 55, 700, "Full patch height"),
        pocket_clearance=Field(24, 5, 750, "Distance above body hem seam"),
    ),
    "gathered_raglan": garment(
        "Wide gathered opening shared across a bodice and raglan sleeves. Elastic and optional casing attachments need separate readback and finishing.",
        "chest waist upper_arm bodice_length armhole_depth chest_ease waist_ease arm_ease "
        "body_fullness sleeve_fullness neck_drop raglan_inset underarm_length cuff_depth "
        "channel_width waist_depth edge_allowance turn_depth casings",
        raglan.shell,
        body_fullness=Field(1.45, 1, 3, "Cut circumference / eased chest", "ratio"),
        sleeve_fullness=Field(1.55, 1, 3, "Cut circumference / eased upper arm", "ratio"),
        neck_drop=Field(85, 0, 500, "Vertical drop from neck root to free opening"),
        raglan_inset=Field(70, 10, 400, "Horizontal run of each diagonal underarm join"),
        underarm_length=Field(155, 35, 1450, "Underarm to finished sleeve edge"),
        cuff_depth=Field(38, 8, 420, "Finished sleeve edge to gathering line"),
        channel_width=Field(12, 5, 80, "Distance between each pair of channel seams"),
        waist_depth=Field(
            74, 12, 460, "Distance above waist seam to lower row of upper waist casing"
        ),
        edge_allowance=Field(16, 4, 150, "Free ruffle above the first opening line"),
        turn_depth=Field(12, 0, 80, "Extra sleeve return. Zero disables turnback"),
        casings=Field(
            0, 0, 1, "Add independent channel strips. Verify then attach to internal lines", "count"
        ),
    ),
    "pleat_grid": Template(
        "Free rectangular panel with three equal segments per repeat. Default plain grid for native Pleats Fold and Pleats Sewing. grid_mode=triplet adds directed returns, optional root locks and trims.",
        dict(
            repeat_count=Field(6, 1, 40, "Three-segment repeats", "count"),
            pitch=Field(30, 6, 500, "Width of one straight segment before folding"),
            length=Field(300, 20, 6000, "Length of each internal line"),
            grid_mode=choice("plain", "triplet"),
            pleat_type=choice("knife", "knife_reverse"),
            **TRIPLET,
        ),
        (pleats.pleat_grid,),
        "drape",
    ),
    "fullness_panel": Template(
        "Panel with measured gathering, radial flare, optional side closure, open-fold guides and return band",
        dict(
            support_length=Field(400, 20, 15000, "Finished support edge, one panel"),
            length=Field(360, 20, 6000, "Drop at the left edge"),
            fullness=Field(1, 1, 4, "Cut top / finished support", "ratio"),
            spread_deg=Field(0, 0, 180, "Sector angle per panel, zero for straight", "degrees"),
            extra_drop=Field(0, 0, 3000, "Additional drop at right edge"),
            close_sides=Field(
                0, 0, 1, "Join equal side edges into a loop, including any bands", "count"
            ),
            guide_count=Field(0, 0, 60, "Alternating open fold guides", "count"),
            top_band=Field(0, 0, 300, "Separate support band height, zero for external support"),
            return_length=Field(0, 0, 15000, "Lower restraining band length, zero for free hem"),
            return_height=Field(24, 8, 300, "Lower band height"),
            hem_turn=Field(
                0, 0, 150, "Extra hem return on a straight panel. Zero disables turnback"
            ),
        ),
        (fullness.panel,),
        "drape",
    ),
    "drape_panel": Template(
        "Continuous cloth with a straight support edge and a rectangular or curved free fall",
        dict(
            length=Field(2400, 60, 15000, "Support edge length"),
            depth=Field(950, 20, 6000, "Maximum fall"),
            outline=choice("rectangle", "half_ellipse"),
        ),
        (drape.panel,),
        "drape",
    ),
    "tapered_band": Template(
        "Open strip with variable width and optional pointed ends", STRIP, (drape.strip,), "drape"
    ),
    "mounted_drop": Template(
        "Hanging piece with a straight top attachment and optional short extension",
        STRIP
        | dict(
            length=Field(410, 60, 3000, "Drop excluding tab"),
            cover_ease=Field(0, 0, 90, "Added width of separate top cover, zero omits it"),
            tab_length=Field(0, 0, 250, "Extension above the top of the drop for hidden mounting"),
        ),
        (drape.mounted,),
        "drape",
    ),
    "suspended_band": Template(
        "Support loop sewn to a separate tapered drop",
        STRIP
        | dict(
            length=Field(420, 60, 3000, "Length of drop"),
            loop_length=Field(420, 100, 4000, "Finished circumference including clearance"),
            band_height=STYLE["band_height"],
        ),
        (drape.suspended,),
        "drape",
    ),
    "sailor_blouse": styled(
        "V-neck sailor blouse with square bib and cuffs",
        SAILOR + DARTS,
        upper.bodice,
        upper.sleeves,
        styles.sailor,
        styles.cuffs,
        front_neck_depth=145,
    ),
    "pleated_skirt": styled(
        "Two panels for gather/tucks. waist_finish=triplet uses one full-width knife panel with pleat_count repeats, a doubled band, optional lock_length and trim_count. Confirm fold angles and pending joins in MD.",
        PLEATS,
        pleats.pleats,
        skirt_length=480,
    ),
    "circle_skirt": styled(
        "Half to full circle with separate hem trim", CIRCLE, styles.circle, skirt_length=490
    ),
    "jacket": styled(
        "Notched collar, front opening, optional facing or seam links",
        JACKET,
        styles.jacket,
        collar_height=65,
        chest_ease=140,
        waist_ease=110,
    ),
    "bodice": garment(
        "Independent waist darts, partial side transfer, back shoulder darts or panel seams. Split front or both neck arcs for collars. A V needs a split front.",
        UPPER
        + BODY_DARTS
        + EXTENSION
        + " neck_partition front_neck_shape hem_balance underarm_rounding",
        upper.bodice,
        shaping.reshape,
        neckline.partition,
    ),
    "sleeve": garment(
        "Paired set-in sleeves fitted to a total or separate front and back arcs",
        SLEEVE + " armhole front_armhole back_armhole",
        upper.sleeves,
    ),
    "two_piece_sleeve": garment(
        "Paired bent outer and under sleeves. Measure one armscye in disjoint arcs from the "
        "shoulder around the front to the back. Longitudinal seams only, cap joins pending.",
        SLEEVE + " front_seat under_front_seat under_back_seat under_rise_seat back_seat "
        "rear_lift front_ratio back_ratio under_ratio elbow_bow cuff_shift",
        two_piece_sleeve.build,
        arm_ease=replace(
            EASE["arm_ease"],
            description="Added to upper_arm for projected root span. Check actual underarm_section.",
        ),
        front_seat=Field(185, 10, 1200, "Shoulder to front sleeve seam"),
        under_front_seat=Field(62, 8, 750, "Front sleeve seam to underarm notch"),
        under_back_seat=Field(56, 8, 750, "Underarm notch to rear seam or lower back notch"),
        under_rise_seat=Field(
            0, 0, 750, "Extra arc from lower back notch to rear seam. Zero omits."
        ),
        back_seat=Field(155, 10, 1200, "Rear sleeve seam to shoulder. Exclude under_rise_seat."),
        rear_lift=Field(60, 0, 650, "Rear sleeve root height above front sleeve root"),
        front_ratio=Field(1, 0.9, 1.12, "Outer front cap / front_seat", "ratio"),
        back_ratio=Field(1, 0.9, 1.12, "Outer rear cap / back_seat", "ratio"),
        under_ratio=Field(
            1, 0.9, 1.12, "Under cap / receiving arc for each under segment", "ratio"
        ),
        elbow_bow=Field(12, 0, 180, "Bow of long seams toward elbow"),
        cuff_shift=Field(0, -350, 350, "Additional forward sweep of cuff beyond tapered cut"),
    ),
    "collar": garment(
        "Two-piece closed stand or flared collar", COLLAR + " front_neck back_neck", upper.collar
    ),
    "turnover_collar": Template(
        "Double-layer turnover with separate halves or continuous pointed collar. Match full body neck arcs. Roll angles are suggestions.",
        dict(
            front_neck=STYLE["front_neck"],
            back_neck=STYLE["back_neck"],
            collar_layout=choice("split", "continuous"),
            roll_depth=Field(12, 2, 160, "Neckline to roll guide"),
            fall_depth=Field(46, 8, 320, "Roll guide to outer edge at centre back"),
            point_extension=Field(14, 0, 250, "Extra horizontal reach at each front tip"),
            collar_flare=Field(
                48, 0, 700, "Extra outer arc across the collar before tip extension"
            ),
            roll_angle=Field(
                255, 0, 360, "Face guide angle. The reverse uses its complement to 360.", "deg"
            ),
        ),
        (neckline.turnover,),
    ),
    "neck_facing": Template(
        "Separate back neck facing matched to an unsplit back arc and shoulder slope",
        dict(
            back_neck=STYLE["back_neck"],
            back_neck_depth=STYLE["back_neck_depth"],
            facing_width=Field(42, 8, 240, "Depth at centre back and length along each shoulder"),
            shoulder_drop=Field(12, 0, 180, "Drop over the facing width, not the full shoulder"),
        ),
        (neckline.back_facing,),
    ),
    "top": garment(
        "Bodice with fitted sleeves and neck band",
        " ".join((UPPER, SLEEVE, COLLAR)) + SHAPING + " underarm_rounding",
        upper.bodice,
        upper.sleeves,
        upper.collar,
        shaping.reshape,
    ),
    "ruched_wrap": styled(
        "Crossed free hems, fitted back, separate waistband and asymmetric side gathers",
        LOWER
        + " skirt_length band_height lift_ratio side_fullness long_fullness wrap_ease hem_taper back_dart_extra back_dart_length dart_spacing",
        lower.ruched_wrap,
        skirt_length=456,
        lift_ratio=0.51,
        side_fullness=2.04,
        long_fullness=1.175,
        wrap_ease=12,
        hem_taper=110,
        waist_ease=8,
        hip_ease=22,
        band_height=48,
        back_dart_extra=18,
    ),
    "skirt": garment(
        "Two-panel straight or flared skirt with optional waist darts",
        SKIRT + DARTS + " back_dart_extra",
        lower.skirt,
    ),
    "trousers": garment(
        "Four-panel trousers or shorts with different front/back forks",
        PANTS,
        lower.trousers,
    ),
    "dress": garment(
        "Sleeveless bodice with optional darts or panel seams joined to a skirt along closed waist sections. A V needs a split front neckline.",
        UPPER + " " + SKIRT + BODY_DARTS + " neck_partition front_neck_shape",
        upper.bodice,
        shaping.reshape,
        lower.skirt,
        neckline.partition,
        shaping=choice("waist", "side_bust", "princess"),
    ),
    "sheet": textile(
        "Flat sheet or throw with equal drops on all sides",
        home.sheet,
        1500,
        2000,
        drop=Field(350, 0, 3000, "Overhang per edge"),
    ),
    "fitted_sheet": textile(
        "Corner-cut fitted sheet with four corner seams",
        home.fitted_sheet,
        1500,
        2000,
        depth=Field(250, 10, 900, "Mattress thickness"),
        tuck=Field(90, 0, 500, "Extra under mattress"),
    ),
    "duvet_cover": textile("Two panels with bottom opening", home.cover, 2000, 2200, **COVER),
    "pillowcase": textile("Two panels with open end", home.cover, 480, 740, **COVER),
    "cushion": textile(
        "Six-face box cushion for seats or backrests", home.cushion, 650, 600, depth=THICK
    ),
    "slipcover": textile(
        "Open-bottom box cover for a sofa module, ottoman or armrest",
        home.slipcover,
        1800,
        850,
        depth=Field(450, 10, 2500, "Vertical drop"),
    ),
    "curtain": Template(
        "Flat panels or gathered panels sewn to a header",
        {
            "track_width": Field(2400, 100, 15000, "Total track span"),
            "drop_length": Field(2450, 70, 12000, "Panel length below header"),
            "panels": Field(2, 1, 12, "Panel count", "count"),
            "fullness": Field(2, 1, 3.5, "Flat width divided by track span", "ratio"),
            "header_height": Field(70, 0, 500, "Header height, zero omits gathered seam"),
        },
        (home.curtain,),
        "home",
    ),
}
UNITS = {"mm": 1, "cm": 10, "in": 25.4}


TOPS = ("bodice", "top", "sailor_blouse", "jacket")
BOTTOMS = ("skirt", "pleated_skirt", "trousers", "circle_skirt", "ruched_wrap")


def _resolve(name: str) -> Template:
    if name in CATALOG:
        return CATALOG[name]
    top, _, bottom = name.partition("+")
    if top not in TOPS or bottom not in BOTTOMS:
        raise ValueError(
            f"Unknown template {name!r}. Choose from {sorted(CATALOG)} or an upper+lower combination."
        )
    fields = {}
    builders = []
    for part in (top, bottom):
        spec = CATALOG[part]
        # Body measurements are shared. Ease, shape and intake belong to each garment.
        keys = {k: k if k in BODY else f"{part}.{k}" for k in spec.fields}
        fields.update({keys[k]: v for k, v in spec.fields.items()})

        def build(d, values, spec=spec, keys=keys, part=part):
            block = Draft()
            m = {k: values[key] for k, key in keys.items()}
            for builder in spec.builders:
                builder(block, m)
            d.components[part] = list(block.pieces)
            d.add(*block.pieces.values())
            d.joins.extend(block.joins)
            d.metrics.update({f"{part}.{k}": v for k, v in block.metrics.items()})
            d.finishing.extend(block.finishing)
            d.outer_groups.extend(block.outer_groups)
            d.shared_supports.update(block.shared_supports)
            d.pleat_plans.update(block.pleat_plans)
            d.guide_angles.update(block.guide_angles)

        builders.append(build)
    return Template(f"Separates: {top} and {bottom}", fields, tuple(builders))


def catalog(template: str | None = None) -> dict:
    items = {}
    choices = CATALOG if template is None else {template: _resolve(template)}
    for name, spec in choices.items():
        item = {"category": spec.category, "description": spec.description}
        if template is not None:
            item["fields"] = {
                key: dict(vars(value), source="body" if key in BODY else "parameters")
                for key, value in spec.fields.items()
            }
        items[name] = item
    return {
        "templates": items,
        "separates": dict(
            upper=list(TOPS),
            lower=list(BOTTOMS),
            syntax="upper+lower",
            parameters="component.field",
        ),
        "units": list(UNITS),
        "body_fields": list(BODY),
        "defaults_unit": "mm",
        "prototype_only": True,
    }


def _validate_pleat_fields(template, parameters):
    _, sep, name = template.rpartition("+")
    if name not in ("pleated_skirt", "pleat_grid"):
        return
    prefix = name + "." if sep else ""
    local = {
        key.removeprefix(prefix): value
        for key, value in parameters.items()
        if key.startswith(prefix)
    }
    grid = name == "pleat_grid"
    mode = "grid_mode" if grid else "waist_finish"
    if local.get(mode) != "triplet":
        triplet_only = TRIPLET.keys() | (
            {"pleat_type"} if grid else {"pleat_count", "triplet_ease"}
        )
        incompatible = triplet_only.intersection(local)
        if incompatible:
            raise ValueError(f"Use {prefix}{mode}=triplet for {sorted(incompatible)}.")
    elif {"pleats_per_panel", "pleat_depth"}.intersection(local):
        raise ValueError(
            "Set pleat_count for the full waist. Triplet depth follows the equal interval."
        )
    flanks = PLEAT_ANGLES.keys() - {"ridge_angle", "valley_angle"}
    if not local.get("crease_spacing") and flanks.intersection(local):
        raise ValueError("Use positive crease_spacing for lead or trail angles.")
    if not local.get("trim_count") and {"trim_offset", "trim_gap", "trim_width"}.intersection(
        local
    ):
        raise ValueError("Use a positive trim_count to add strips.")


def generate(
    template: str,
    *,
    body: dict | None = None,
    parameters: dict | None = None,
    unit: str = "mm",
    prefix: str | None = None,
    require_body: bool = False,
    arrangement_points: dict[str, str] | None = None,
) -> dict[str, Any]:
    spec = _resolve(template)
    if unit not in UNITS:
        raise ValueError("unit must be mm, cm or in.")
    if prefix is None:
        prefix = template.replace("+", "_")
    if not re.fullmatch(r"[\w-]{1,40}", prefix):
        raise ValueError("prefix must contain 1..40 letters, digits, underscores or hyphens.")
    body = {} if body is None else body
    parameters = {} if parameters is None else parameters
    if not isinstance(body, dict) or not isinstance(parameters, dict):
        raise ValueError("body and parameters must be objects.")
    if spec.category == "home" and body:
        raise ValueError("Use object dimensions in parameters for home textiles.")
    unknown = (body.keys() - BODY.keys()) | (parameters.keys() - (spec.fields.keys() - BODY.keys()))
    if unknown:
        raise ValueError(
            f"Unknown or misplaced fields: {sorted(unknown)}. Check md_list_pattern_templates(template='{template}')."
        )
    _validate_pleat_fields(template, parameters)
    missing = sorted((spec.fields.keys() & BODY.keys()) - body.keys())
    if require_body and missing:
        raise ValueError(f"Missing body measurements: {missing}")
    supplied = body | parameters
    values = {}
    for key, field in (spec.fields | {k: BODY[k] for k in body}).items():
        v = supplied.get(key, field.default)
        if field.choices:
            if v not in field.choices:
                raise ValueError(f"{key} must be one of {field.choices}.")
            values[key] = v
            continue
        if field.unit == "deg" and type(v) is not int:
            raise ValueError(f"{key} must be integer degrees.")
        if type(v) not in (int, float) or (field.unit == "count" and type(v) is not int):
            raise ValueError(f"{key} must be a number (whole integer for counts).")
        if key in supplied and field.unit == "mm":
            v = v * UNITS[unit]
        if not field.low <= v <= field.high:
            raise ValueError(
                f"{key} must be in [{field.low}, {field.high}] {field.unit}. Check unit={unit}."
            )
        if key in spec.fields:
            values[key] = v
    if (
        template == "sleeve"
        and "armhole" not in supplied
        and values["front_armhole"]
        and values["back_armhole"]
    ):
        field = spec.fields["armhole"]
        values["armhole"] = values["front_armhole"] + values["back_armhole"]
        if not field.low <= values["armhole"] <= field.high:
            raise ValueError("Combined front_armhole and back_armhole exceed armhole limits.")
    for key in values:
        part, dot, local = key.rpartition(".")
        if local in ("front_dart_intake", "back_dart_intake") and key not in supplied:
            values[key] = values[part + dot + "dart_intake"]
    d = Draft()
    for build in spec.builders:
        build(d, values)
    result = d.lower(prefix)
    if template == "two_piece_sleeve":
        result["cap_seats"] = two_piece_sleeve.seats(d, values)
    if template == "relaxed_top" and values["pocket_enabled"]:
        result["channel_plan"] = relaxed.pocket_plan()
    if template == "gathered_raglan":
        result["channel_plan"] = raglan.channel_plan(d)
    if template == "fullness_panel" and values["hem_turn"]:
        result["channel_plan"] = channels.return_plan("Panel", "bottom")
    if "channel_plan" in result:
        triplets.bind_channel_candidates(result)
    if result["pleat_plans"] or d.guide_angles:
        triplets.bind_candidates(result, d.guide_angles)
    roles = set(d.pieces)
    placements = {} if arrangement_points is None else arrangement_points
    if not isinstance(placements, dict) or placements.keys() - roles:
        raise ValueError(f"Use exact piece roles for arrangement_points: {sorted(roles)}.")
    for piece in result["patterns"]:
        role = piece["ref"]
        if role in placements:
            name = placements[role]
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"Missing arrangement point name for {role}.")
            piece["arrangement"] = {"arrangement_name": name.strip()}
    required = spec.fields.keys() & BODY.keys()
    basis = (
        "not_applicable"
        if not required
        else ("example" if len(missing) == len(required) else "partial" if missing else "provided")
    )
    return dict(
        category=spec.category,
        measurement_source=basis,
        requested_arrangements={
            p["ref"]: p["arrangement"]["arrangement_name"]
            for p in result["patterns"]
            if "arrangement" in p
        },
        unassigned_roles=sorted(roles - placements.keys()),
        template=template,
        prefix=prefix,
        dimensions_mm={k: v for k, v in values.items() if spec.fields[k].unit == "mm"},
        options={k: v for k, v in values.items() if spec.fields[k].unit != "mm"},
        defaulted_fields=sorted(spec.fields.keys() - supplied.keys()),
        defaulted_body=missing,
        unused_body=sorted(body.keys() - spec.fields.keys()),
        prototype_only=True,
        **result,
    )
