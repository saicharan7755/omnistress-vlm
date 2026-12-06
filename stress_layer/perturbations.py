"""
OmniStress-VLM :: stress_layer.perturbations
=============================================

Core perturbation engine: **noise, contrast, blur, rotations** — the four
cumulative stress levels plus a continuous ``perturb_custom`` used by the
Interactive Stress Playground.

Level 0  Clean        -- identity (baseline).
Level 1  Low contrast -- luminance crush + palette shift (duotone /
                         channel-swap / tint wash).
Level 2  Visual noise -- delegates to :mod:`stress_layer.distractor` for
                         clutter / watermarks / fake legends, plus grain and
                         vignette.
Level 3  Severe       -- Gaussian blur + rotation + font/geometry downscale
                         (then upsample) + block quantization.

Every perturbation is deterministic given ``(level, seed)`` and records an
operation log in the returned report.  Ground-truth semantics are never
mutated: ``gt_boxes`` are protected from distractor painting so localization
answers stay verifiable.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from .distractor import add_clutter, add_fake_legend, add_watermark

LEVEL_NAMES = {0: "Clean", 1: "Low Contrast", 2: "Visual Noise",
               3: "Severe Perturbation"}
LEVEL_DESCRIPTIONS = {
    0: "Baseline — untouched render.",
    1: "Low contrast + palette/duotone shift.",
    2: "Random clutter, distractor annotations and axis noise.",
    3: "Gaussian blur, rotation and resolution/font downscaling.",
}


@dataclass
class StressReport:
    level: int
    level_name: str
    seed: int
    operations: List[str] = field(default_factory=list)
    params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
# colour helpers
# --------------------------------------------------------------------------- #

def _duotone(img: Image.Image, shadow: Tuple[int, int, int],
             highlight: Tuple[int, int, int]) -> Image.Image:
    gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    sh = np.array(shadow, dtype=np.float32)
    hi = np.array(highlight, dtype=np.float32)
    out = sh[None, None, :] + (hi - sh)[None, None, :] * gray[:, :, None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def _channel_swap(img: Image.Image, order: Sequence[int]) -> Image.Image:
    arr = np.asarray(img.convert("RGB"))
    return Image.fromarray(arr[:, :, list(order)], "RGB")


def add_gaussian_noise(img: Image.Image, sigma: float,
                       seed: int = 0) -> Image.Image:
    """Additive Gaussian noise; ``sigma`` is on the 0–255 pixel scale."""
    if sigma <= 0.01:
        return img.convert("RGB")
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    noise = np.random.default_rng(seed).normal(0.0, sigma, arr.shape[:2])
    arr = np.clip(arr + noise[:, :, None], 0, 255)
    return Image.fromarray(arr.astype(np.uint8), "RGB")


def set_contrast(img: Image.Image, factor: float) -> Image.Image:
    """Contrast factor in ``[0.2, 1.0]`` (1.0 = untouched)."""
    f = float(min(1.0, max(0.2, factor)))
    out = ImageEnhance.Contrast(img.convert("RGB")).enhance(f)
    # keep saturation coupled so heavy attenuation reads as genuine washout
    return ImageEnhance.Color(out).enhance(0.4 + 0.6 * f)


def rotate_image(img: Image.Image, degrees: float) -> Image.Image:
    """Rotate about the centre; fill colour sampled from the border mean."""
    if abs(degrees) < 0.01:
        return img.convert("RGB")
    fill = tuple(int(v) for v in np.asarray(img.convert("RGB"))
                 .reshape(-1, 3).mean(axis=0))
    return img.convert("RGB").rotate(float(degrees), resample=Image.BICUBIC,
                                     expand=False, fillcolor=fill)


def rotate_box(box: Sequence[float], degrees: float,
               size: Tuple[int, int]) -> List[float]:
    """Map a bbox through :func:`rotate_image`'s ``expand=False`` transform.

    PIL rotates by ``θ`` about the image centre using, in y-down screen
    coordinates, ``p' = c + [[cosθ, sinθ], [−sinθ, cosθ]] (p − c)`` —
    verified empirically.  The rotated AABB is the bounding box of the four
    transformed corners, so ground-truth boxes stay valid under sandbox
    rotation.
    """
    if abs(degrees) < 0.01:
        return [float(v) for v in box]
    w, h = size
    cx, cy = w / 2.0, h / 2.0
    th = math.radians(degrees)
    cos_t, sin_t = math.cos(th), math.sin(th)
    x1, y1, x2, y2 = (float(v) for v in box)
    xs: List[float] = []
    ys: List[float] = []
    for x, y in ((x1, y1), (x2, y1), (x2, y2), (x1, y2)):
        dx, dy = x - cx, y - cy
        xs.append(cx + cos_t * dx + sin_t * dy)
        ys.append(cy - sin_t * dx + cos_t * dy)
    return [min(xs), min(ys), max(xs), max(ys)]


# --------------------------------------------------------------------------- #
# the four stress levels
# --------------------------------------------------------------------------- #

def apply_stress(image: Image.Image, level: int, seed: int = 0,
                 gt_boxes: Optional[List[List[float]]] = None
                 ) -> Tuple[Image.Image, Dict[str, Any]]:
    """Apply stress ``level`` (0–3) and return ``(image, report_dict)``.

    Levels are **cumulative**: level 2 also includes level-1 color stress,
    level 3 includes everything.  ``gt_boxes`` are protected from clutter so
    localization answers stay verifiable.
    """
    level = int(max(0, min(3, level)))
    rng = random.Random(seed)
    report = StressReport(level=level, level_name=LEVEL_NAMES[level], seed=seed)
    img = image.convert("RGB")

    if level == 0:
        report.operations.append("identity")
        return img, report.to_dict()

    # ---------------- Level 1 : low contrast + palette shift --------------- #
    if level >= 1:
        contrast = rng.uniform(0.45, 0.68)
        color = rng.uniform(0.30, 0.62)
        brightness = rng.uniform(0.86, 1.02)
        img = ImageEnhance.Contrast(img).enhance(contrast)
        img = ImageEnhance.Color(img).enhance(color)
        img = ImageEnhance.Brightness(img).enhance(brightness)

        mode = rng.choice(["duotone", "channel_swap", "wash"])
        if mode == "duotone":
            shadow = (rng.randint(8, 40), rng.randint(10, 46),
                      rng.randint(24, 70))
            highlight = (rng.randint(170, 235), rng.randint(165, 230),
                         rng.randint(150, 220))
            img = _duotone(img, shadow, highlight)
            report.params["duotone"] = {"shadow": shadow,
                                        "highlight": highlight}
        elif mode == "channel_swap":
            order = rng.choice([(2, 1, 0), (1, 0, 2), (0, 2, 1)])
            img = _channel_swap(img, order)
            report.params["channel_order"] = list(order)
        else:
            tint = Image.new("RGB", img.size,
                             (rng.randint(90, 190), rng.randint(90, 190),
                              rng.randint(90, 190)))
            img = Image.blend(img, tint, rng.uniform(0.14, 0.30))
            report.params["wash_alpha"] = round(rng.uniform(0.14, 0.30), 3)

        report.operations += ["contrast", "saturation", "brightness",
                              f"palette_shift:{mode}"]

    # ---------------- Level 2 : clutter / distractors / axis noise --------- #
    if level >= 2:
        intensity = rng.uniform(0.8, 1.35)
        img = add_clutter(img, rng, intensity=intensity, protect=gt_boxes)
        if rng.random() < 0.6:                       # fake legend overlay
            img = add_fake_legend(img, rng, protect=gt_boxes)
            report.operations.append("fake_legend")
        if rng.random() < 0.5:                       # watermark stamp
            img = add_watermark(img, rng, protect=gt_boxes)
            report.operations.append("watermark")
        # tape / vignette
        arr = np.asarray(img, dtype=np.float32)
        h, w = arr.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy = w / 2, h / 2
        dist = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2)
        vign = np.clip(1.0 - 0.22 * np.clip(dist - 0.55, 0, None), 0.6, 1.0)
        arr = np.clip(arr * vign[:, :, None], 0, 255).astype(np.uint8)
        img = Image.fromarray(arr, "RGB")
        report.operations += ["clutter_lines", "distractor_annotations",
                              "axis_noise", "grain", "vignette"]
        report.params["clutter_intensity"] = round(intensity, 3)

    # ---------------- Level 3 : blur + rotate + downscale ------------------ #
    if level >= 3:
        radius = rng.uniform(1.4, 2.6)
        img = img.filter(ImageFilter.GaussianBlur(radius=radius))

        angle = rng.uniform(-14, 14)
        img = rotate_image(img, angle)

        # font / geometry downscale then upsample (loses glyph detail)
        f = rng.uniform(0.55, 0.74)
        w2, h2 = max(8, int(img.width * f)), max(8, int(img.height * f))
        small = img.resize((w2, h2), Image.LANCZOS)
        img = small.resize((img.width, img.height), Image.BICUBIC)

        # compression-ish blockiness
        arr = np.asarray(img, dtype=np.float32)
        q = rng.choice([8, 12, 16])
        hh, ww = arr.shape[:2]
        bh, bw = hh // q * q, ww // q * q
        blocks = arr[:bh, :bw].reshape(bh // q, q, bw // q, q, 3)
        means = blocks.mean(axis=(1, 3))                 # (bh/q, bw/q, 3)
        arr[:bh, :bw] = np.repeat(np.repeat(means, q, axis=0), q, axis=1)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")

        report.operations += ["gaussian_blur", "rotation", "downscale_upscale",
                              "block_quantize"]
        report.params.update({"blur_radius": round(radius, 2),
                              "rotation_deg": round(angle, 1),
                              "downscale_factor": round(f, 2),
                              "block_size": q})

    return img, report.to_dict()


# --------------------------------------------------------------------------- #
# continuous sandbox perturbation (Interactive Stress Playground)
# --------------------------------------------------------------------------- #

def perturb_custom(image: Image.Image, *,
                   noise_pct: float = 0.0,
                   rotation_deg: float = 0.0,
                   contrast: float = 1.0,
                   distractors: int = 0,
                   seed: int = 0,
                   gt_boxes: Optional[List[List[float]]] = None
                   ) -> Tuple[Image.Image, Dict[str, Any]]:
    """Apply the playground's four continuous sliders in one call.

    Parameters
    ----------
    noise_pct:
        Gaussian noise 0–100 (mapped to σ = pct · 0.9 on the 0–255 scale).
    rotation_deg:
        Axis / label rotation −45…+45 degrees.
    contrast:
        Contrast factor 1.0 (untouched) … 0.2 (heavy attenuation).
    distractors:
        Number of visual artifacts 0–10 (clutter + optional fake legend
        once the count is large enough to matter).

    Deterministic for the same arguments; ground-truth boxes are protected
    from distractor painting.
    """
    rng = random.Random(seed)
    ops: List[str] = []
    img = image.convert("RGB")

    factor = float(min(1.0, max(0.2, contrast)))
    if factor < 0.999:
        img = set_contrast(img, factor)
        ops.append(f"contrast={factor:.2f}")

    sigma = max(0.0, float(noise_pct)) * 0.9
    if sigma > 0.05:
        img = add_gaussian_noise(img, sigma, seed=seed)
        ops.append(f"gaussian_noise σ={sigma:.1f}")

    n = int(max(0, min(10, distractors)))
    if n > 0:
        img = add_clutter(img, rng, intensity=n / 6.0, protect=gt_boxes,
                          marks=n)
        ops.append(f"distractors N={n}")
        if n >= 6:  # only enough density to justify a fake legend
            img = add_fake_legend(img, rng, protect=gt_boxes)
            ops.append("fake_legend")

    deg = float(min(45.0, max(-45.0, rotation_deg)))
    if abs(deg) > 0.01:
        img = rotate_image(img, deg)
        ops.append(f"rotation={deg:.1f}°")

    return img, {"operations": ops or ["identity"],
                 "params": {"noise_pct": round(float(noise_pct), 1),
                            "rotation_deg": round(deg, 1),
                            "contrast": round(factor, 2),
                            "distractors": n,
                            "sigma": round(sigma, 1)}}


def stress_label(level: int) -> str:
    return LEVEL_NAMES.get(int(level), str(level))


__all__ = ["apply_stress", "perturb_custom", "stress_label", "StressReport",
           "LEVEL_NAMES", "LEVEL_DESCRIPTIONS", "add_gaussian_noise",
           "set_contrast", "rotate_image", "_duotone", "_channel_swap"]
