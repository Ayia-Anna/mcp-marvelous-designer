"""Conservative screen-space diagnostics. No assumptions about anatomy or symmetry."""

from statistics import median

from PIL import Image, ImageChops, ImageFilter


def _distance(a, b):
    channels = ImageChops.difference(a, b).split()
    return ImageChops.lighter(ImageChops.lighter(*channels[:2]), channels[2])


def _islands(mask, area):
    # A small closing bridges antialiasing gaps. Ignore isolated noise.
    connected = mask.filter(ImageFilter.MaxFilter(5))
    pixels = connected.load()
    count = 0
    for y in range(mask.height):
        for x in range(mask.width):
            if not pixels[x, y]:
                continue
            stack = [(x, y)]
            pixels[x, y] = 0
            size = 0
            while stack:
                i, j = stack.pop()
                size += 1
                for u, v in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                    if 0 <= u < mask.width and 0 <= v < mask.height and pixels[u, v]:
                        pixels[u, v] = 0
                        stack.append((u, v))
            count += size > max(45, area * 0.035)
    return max(0, count - 1)


def inspect_frame(image):
    w, h = image.size
    # Estimate each scanline's background independently (MD uses a gradient).
    bg = Image.new("RGB", (1, h))
    for y in range(h):
        samples = [image.getpixel((x, y)) for x in (0, 2, 4, w - 5, w - 3, w - 1)]
        bg.putpixel((0, y), tuple(int(median(c)) for c in zip(*samples, strict=True)))
    mask = _distance(image, bg.resize(image.size)).point(lambda d: 255 if d > 44 else 0)
    box = mask.getbbox()
    area = mask.histogram()[255]
    flags = []
    if not box or not 0.008 < area / (w * h) < 0.75:
        flags.append("unreliable_foreground")
    elif min(box[0], box[1], w - box[2], h - box[3]) <= 1:
        flags.append("possible_clipping")
    islands = _islands(mask, area) if not flags else None
    return dict(size=image.size, area_px=area, bounds=box, extra_components=islands, flags=flags)


def assess(frames):
    views = {k: inspect_frame(im) for k, im in frames.items()}
    warnings = sorted({f for view in views.values() for f in view["flags"]})
    if len(frames) != 4 or len({(im.size, im.tobytes()) for im in frames.values()}) != 4:
        warnings.append("missing_or_duplicate_views")
    if any(view["extra_components"] for view in views.values()):
        warnings.append("possible_detached_geometry")
    return dict(views=views, warnings=warnings)


def compare(first, second, a, b):
    changes = {}
    risks = list(b["warnings"])
    for k, im in first.items():
        start, end = a["views"][k], b["views"].get(k)
        if not end or start["size"] != end["size"] or not start["bounds"] or not end["bounds"]:
            risks.append("incomparable_views")
            continue
        if not 0.8 <= end["area_px"] / max(1, start["area_px"]) <= 1.25 or any(
            abs(i - j) > 0.06 * dim
            for i, j, dim in zip(start["bounds"], end["bounds"], im.size * 2, strict=True)
        ):
            risks.append("framing_or_silhouette_shift")
        hist = _distance(im, second[k]).histogram()
        changes[k] = round(sum(hist[15:]) / max(1, start["area_px"]), 6)
        if changes[k] > 0.65:
            risks.append("excessive_change")
    return dict(
        motion=changes,
        median_motion=median(changes.values()) if changes else None,
        risks=sorted(set(risks)),
    )


def settling_improved(early, late):
    if early["risks"] or late["risks"]:
        return False
    a, b = early["motion"], late["motion"]
    return (
        len(a) == 4
        and a.keys() == b.keys()
        and median(a.values()) >= 0.005
        and median(b.values()) <= 0.75 * median(a.values())
        and all(b[k] <= a[k] + 0.003 for k in a)
    )
