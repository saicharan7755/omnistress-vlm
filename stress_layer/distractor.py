"""
OmniStress-VLM :: stress_layer.distractor
==========================================

**Visual watermarks, fake legends, clutter.**

The distractor family paints *semantically tempting but irrelevant* content
onto a stimulus — the exact failure bait for vision-language models:

* ``add_clutter``      — stray strokes, annotation fragments, axis noise,
                         sticker dots and film grain (level-2 workhorse).
* ``add_fake_legend``  — a plausible-looking legend box whose entries do
                         **not** answer the question (classic chart bait).
* ``add_watermark``    — a translucent diagonal stamp / provenance slug.

Every painter honours a ``protect`` list of ground-truth boxes so labels and
answers remain verifiable after perturbation.
"""

from __future__ import annotations

import random
from typing import List, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_CLUTTER_WORDS = ["FIG. 3", "ref: 0x4F", "N=128", "※", "†", "p<0.05",
                  "rev. B", "scale?", "n/a", "TODO", "← noise", "ctrl",
                  "λ=0.7", "§4.2"]

_FAKE_LEGEND_ENTRIES = ["Series Z", "Control", "shaded = excluded",
                        "model v0.9", "95% CI", "n = 42", "† p < 0.01",
                        "baseline (draft)", "est.", "probe A"]

_WATERMARKS = ["SAMPLE", "PREVIEW", "DO NOT SCALE", "DRAFT", "COPY 2/7",
               "INTERNAL", "v0.3-rc1"]


def _font(rng: random.Random, *sizes: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            rng.choice(list(sizes) or [12]))
    except Exception:  # pragma: no cover — bundled fallback
        return ImageFont.load_default()


def _box_free(box: Sequence[float], protect: Optional[Sequence[Sequence[float]]]
              ) -> bool:
    """True when ``box`` does not intersect any protected GT box."""
    x1, y1, x2, y2 = box
    for bx1, by1, bx2, by2 in (protect or []):
        if x1 < bx2 and x2 > bx1 and y1 < by2 and y2 > by1:
            return False
    return True


def add_clutter(img: Image.Image, rng: random.Random,
                intensity: float = 1.0,
                protect: Optional[List[List[float]]] = None,
                marks: Optional[int] = None) -> Image.Image:
    """Draw distractor marks; ``protect`` boxes are left untouched.

    ``marks`` forces an approximate total mark count (playground slider);
    otherwise counts scale with ``intensity`` like the level-2 stressor.
    """
    out = img.convert("RGB").copy()
    d = ImageDraw.Draw(out, "RGBA")
    W, H = out.size
    protect = protect or []

    def free(x1, y1, x2, y2) -> bool:
        return _box_free((x1, y1, x2, y2), protect)

    # mark budget: explicit (playground) or intensity-scaled (L2)
    if marks is not None:
        n_lines = max(0, int(marks * 0.4))
        n_text = max(0, int(marks * 0.3))
        n_ticks = max(0, int(marks * 0.3))
        n_dots = max(0, int(marks * 1.5))
    else:
        n_lines = int(rng.randint(14, 30) * intensity)
        n_text = int(rng.randint(6, 14) * intensity)
        n_ticks = int(rng.randint(8, 18) * intensity)
        n_dots = int(rng.randint(20, 45) * intensity)

    for _ in range(n_lines):
        x1, y1 = rng.randint(0, W), rng.randint(0, H)
        x2, y2 = x1 + rng.randint(-160, 160), y1 + rng.randint(-120, 120)
        col = (rng.randint(30, 220), rng.randint(30, 220),
               rng.randint(30, 220), rng.randint(70, 170))
        if free(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)):
            d.line([x1, y1, x2, y2], fill=col, width=rng.choice([1, 1, 2, 3]))

    font = _font(rng, 11, 12, 13, 15)
    for _ in range(n_text):
        t = rng.choice(_CLUTTER_WORDS)
        x = rng.randint(4, max(5, W - 60))
        y = rng.randint(4, max(5, H - 24))
        if free(x, y, x + 60, y + 18):
            d.text((x, y), t, font=font,
                   fill=(rng.randint(20, 200), rng.randint(20, 200),
                         rng.randint(20, 200), rng.randint(120, 235)))

    # axis-style noise: stray tick marks along edges
    for _ in range(n_ticks):
        x = rng.randint(0, W)
        h = rng.randint(4, 12)
        if free(x, 0, x + 2, h + 4):
            d.line([x, 0, x, h], fill=(90, 90, 90, 190), width=1)
        y = rng.randint(0, H)
        w = rng.randint(4, 12)
        if free(0, y, w + 4, y + 2):
            d.line([0, y, w, y], fill=(90, 90, 90, 190), width=1)

    # scattered sticker dots
    for _ in range(n_dots):
        x, y = rng.randint(0, W), rng.randint(0, H)
        r = rng.randint(1, 3)
        if free(x - r, y - r, x + r, y + r):
            d.ellipse([x - r, y - r, x + r, y + r],
                      fill=(rng.randint(0, 255), rng.randint(0, 255),
                            rng.randint(0, 255), rng.randint(60, 150)))

    # film grain
    if marks is None or marks >= 3:
        arr = np.asarray(out, dtype=np.float32)
        noise = np.random.default_rng(rng.randint(0, 10 ** 6)).normal(
            0, 9.0 * intensity, arr.shape[:2])[:, :, None]
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        out = Image.fromarray(arr, "RGB")
    return out


def add_fake_legend(img: Image.Image, rng: random.Random,
                    protect: Optional[List[List[float]]] = None
                    ) -> Image.Image:
    """Paint a plausible legend box whose entries do not answer the task."""
    out = img.convert("RGB").copy()
    d = ImageDraw.Draw(out, "RGBA")
    W, H = out.size
    font = _font(rng, 11, 12)
    entries = rng.sample(_FAKE_LEGEND_ENTRIES,
                         k=min(rng.randint(2, 4), len(_FAKE_LEGEND_ENTRIES)))

    bw = int(max(150, max(len(e) for e in entries) * 8 + 46))
    bh = 24 + 20 * len(entries)
    # try a few placements until one avoids the protected GT boxes
    for _ in range(12):
        x = rng.randint(8, max(9, W - bw - 8))
        y = rng.randint(8, max(9, H - bh - 8))
        if _box_free((x, y, x + bw, y + bh), protect):
            break
    else:
        return out  # everywhere is protected — skip rather than spoil GT

    d.rounded_rectangle([x, y, x + bw, y + bh], radius=6,
                        fill=(250, 250, 252, 232),
                        outline=(120, 128, 144, 255), width=2)
    d.text((x + 10, y + 6), "Legend", font=font, fill=(40, 44, 54, 255))
    for i, e in enumerate(entries):
        ey = y + 26 + i * 20
        sw = (rng.randint(30, 230), rng.randint(30, 230), rng.randint(30, 230))
        d.rectangle([x + 10, ey + 3, x + 28, ey + 11], fill=sw + (255,))
        d.text((x + 34, ey), e, font=font, fill=(60, 66, 78, 255))
    return out


def add_watermark(img: Image.Image, rng: random.Random,
                  protect: Optional[List[List[float]]] = None
                  ) -> Image.Image:
    """Stamp a translucent diagonal watermark / provenance slug."""
    out = img.convert("RGB").copy()
    W, H = out.size
    label = rng.choice(_WATERMARKS)
    size = rng.randint(28, 54)

    # render the stamp on its own transparent layer, then rotate & paste
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    font = _font(rng, size)
    tw = d.textlength(label, font=font)
    # position away from GT boxes: sample a few anchors
    for _ in range(12):
        x = rng.randint(int(-tw * 0.1), max(1, int(W - tw)))
        y = rng.randint(0, max(1, H - size - 6))
        if _box_free((x, y, x + tw, y + size), protect):
            break
    else:
        return out
    d.text((x, y), label, font=font,
           fill=(rng.randint(120, 200), rng.randint(120, 200),
                 rng.randint(120, 200), rng.randint(38, 72)))
    layer = layer.rotate(rng.choice([-24, -16, 16, 24]),
                         resample=Image.BICUBIC, center=(x + tw / 2,
                                                         y + size / 2))
    return Image.alpha_composite(out.convert("RGBA"), layer).convert("RGB")


__all__ = ["add_clutter", "add_fake_legend", "add_watermark"]
