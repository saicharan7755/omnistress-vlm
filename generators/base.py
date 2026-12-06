"""
OmniStress-VLM :: generators.base
=================================

Shared contract for every task generator in the benchmark.

Every generator MUST return a :class:`TaskSample` containing:

* ``image``        -- a PIL ``Image`` (RGB) that is the *only* thing the model sees
* ``question``     -- a natural-language prompt
* ``ground_truth`` -- a dict with 100 % programmatic ground truth::

      {
        "answer":            <str | int | float | list>,
        "answer_type":       "categorical" | "counting" | "numerical" |
                             "localization" | "spatial" | "ocr",
        "tolerance":         {"abs": float, "rel": float},     # float comparisons
        "boxes":             [{"label": str, "box": [x1,y1,x2,y2], "role": str}],
        "accepted_synonyms": [str, ...],                       # normalized later
        "rationale":         str,                              # how GT was derived
        ...extra domain specific keys...
      }

Bounding boxes are always ``[x1, y1, x2, y2]`` in *pixel* coordinates with the
origin at the **top-left** of the final image (after any stress transform).
"""

from __future__ import annotations

import hashlib
import io
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw

# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #

REGISTRY: Dict[str, type] = {}


def register(cls: type) -> type:
    """Class decorator that adds a generator to the global registry."""
    name = getattr(cls, "name", None)
    if not name:
        raise ValueError(f"{cls.__name__} must define a class-level `name`")
    REGISTRY[name] = cls
    return cls


def get_generator(name: str) -> type:
    if name not in REGISTRY:
        raise KeyError(f"Unknown generator '{name}'. Known: {sorted(REGISTRY)}")
    return REGISTRY[name]


# --------------------------------------------------------------------------- #
# Ground-truth helpers
# --------------------------------------------------------------------------- #

ANSWER_TYPES = (
    "categorical",
    "counting",
    "numerical",
    "localization",
    "spatial",
    "ocr",
)

DEFAULT_TOLERANCE: Dict[str, float] = {"abs": 0.0, "rel": 0.02}


def ground_truth(
    answer: Any,
    answer_type: str,
    *,
    tolerance: Optional[Dict[str, float]] = None,
    boxes: Optional[List[Dict[str, Any]]] = None,
    synonyms: Optional[Sequence[str]] = None,
    rationale: str = "",
    **extra: Any,
) -> Dict[str, Any]:
    """Build a validated ground-truth dictionary."""
    if answer_type not in ANSWER_TYPES:
        raise ValueError(f"answer_type must be one of {ANSWER_TYPES}")
    gt: Dict[str, Any] = {
        "answer": answer,
        "answer_type": answer_type,
        "tolerance": dict(DEFAULT_TOLERANCE if tolerance is None else tolerance),
        "boxes": list(boxes or []),
        "accepted_synonyms": [s.strip().lower() for s in (synonyms or [])],
        "rationale": rationale,
    }
    gt.update(extra)
    return gt


def box_entry(
    box: Sequence[float], label: str, role: str = "context"
) -> Dict[str, Any]:
    x1, y1, x2, y2 = (float(v) for v in box)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return {"label": label, "box": [x1, y1, x2, y2], "role": role}


# --------------------------------------------------------------------------- #
# Box geometry utilities (shared with the grading engine)
# --------------------------------------------------------------------------- #

def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection-over-Union of two ``[x1, y1, x2, y2]`` boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def intersection_area(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def normalize_answer_text(text: str) -> str:
    """Lower-case, strip punctuation / articles / extra whitespace."""
    import re

    t = str(text).strip().lower()
    t = t.replace("_", " ").replace("-", " ")
    t = re.sub(r"[^\w\s%.,]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"^(the|a|an)\s+", "", t)
    return t


# --------------------------------------------------------------------------- #
# Font helper (shared by generators + stress layer)
# --------------------------------------------------------------------------- #

import os
from functools import lru_cache

from PIL import ImageFont

_FONT_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "sans": (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ),
    "sans-bold": (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ),
    "serif": (
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    ),
    "serif-italic": (
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
    ),
    "mono": (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ),
}


@lru_cache(maxsize=256)
def get_font(size: int = 16, family: str = "sans") -> ImageFont.FreeTypeFont:
    """Return a TTF font, falling back to Pillow's bundled bitmap font."""
    for path in _FONT_CANDIDATES.get(family, ()) + _FONT_CANDIDATES["sans"]:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, int(size))
            except OSError:
                continue
    try:  # Pillow >= 10 supports a size argument
        return ImageFont.load_default(size=int(size))  # type: ignore[call-arg]
    except TypeError:
        return ImageFont.load_default()


def text_bbox(draw: ImageDraw.ImageDraw, xy, text: str, font) -> List[float]:
    """Sub-pixel tight bounding box of ``text`` drawn at ``xy`` (anchor='la')."""
    x, y = xy
    left, top, right, bottom = draw.textbbox((x, y), text, font=font)
    return [float(left), float(top), float(right), float(bottom)]


# --------------------------------------------------------------------------- #
# TaskSample
# --------------------------------------------------------------------------- #

@dataclass
class TaskSample:
    """A single benchmark task: image + question + verified ground truth."""

    task_id: str
    domain: str
    generator: str
    question: str
    ground_truth: Dict[str, Any]
    image: Image.Image
    seed: int = 0
    stress_level: int = 0
    stress_report: Dict[str, Any] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    # -- serialisation ------------------------------------------------------ #
    def to_record(self, include_image: bool = False) -> Dict[str, Any]:
        rec = {
            "task_id": self.task_id,
            "domain": self.domain,
            "generator": self.generator,
            "question": self.question,
            "ground_truth": self.ground_truth,
            "seed": self.seed,
            "stress_level": self.stress_level,
            "stress_report": self.stress_report,
            "meta": self.meta,
            "image_size": list(self.image.size),
        }
        if include_image:
            rec["image_png_base64"] = self.image_bytes(b64=True)
        return rec

    def image_bytes(self, fmt: str = "PNG", b64: bool = False) -> Any:
        buf = io.BytesIO()
        self.image.save(buf, format=fmt)
        raw = buf.getvalue()
        if b64:
            import base64

            return base64.b64encode(raw).decode("ascii")
        return raw

    # -- overlays ----------------------------------------------------------- #
    def render_overlay(
        self,
        mode: str = "ground_truth",
        predictions: Optional[List[Dict[str, Any]]] = None,
        iou_threshold: float = 0.5,
    ) -> Image.Image:
        """Return a copy of the image with boxes drawn on top.

        mode: ``ground_truth`` | ``prediction`` | ``both``
        """
        img = self.image.convert("RGB").copy()
        draw = ImageDraw.Draw(img, "RGBA")
        font = get_font(15, "sans-bold")

        def paint(box, color, label):
            x1, y1, x2, y2 = box
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            tw = draw.textlength(label, font=font)
            th = 18
            ty = y1 - th - 3 if y1 - th - 3 > 0 else y1 + 3
            draw.rectangle([x1, ty, x1 + tw + 8, ty + th], fill=color)
            draw.text((x1 + 4, ty + 2), label, fill=(10, 12, 15, 255), font=font)

        if mode in ("ground_truth", "both"):
            for b in self.ground_truth.get("boxes", []):
                color = (53, 208, 186, 255)  # teal = ground truth
                paint(b["box"], color, b.get("label", "GT"))

        if mode in ("prediction", "both") and predictions:
            for p in predictions:
                box = p.get("box")
                if not box:
                    continue
                color = (255, 92, 92, 255)  # red = model prediction
                label = p.get("label", "pred")
                if p.get("iou") is not None:
                    label = f"{label} IoU={p['iou']:.2f}"
                paint(box, color, label)

        return img

    def save_image(self, path: str) -> None:
        self.image.save(path)


# --------------------------------------------------------------------------- #
# Abstract base
# --------------------------------------------------------------------------- #

class BaseTaskGenerator(ABC):
    """Interface every OmniStress generator implements."""

    #: short slug, e.g. ``chart``
    name: str = "base"
    #: benchmark domain used by the dashboard matrix, e.g. ``charts``
    domain: str = "generic"
    #: human readable title
    title: str = "Base generator"
    #: difficulty tier of the *clean* task: 1 = easy, 2 = medium, 3 = hard
    tier: int = 2

    def __init__(self, seed: Optional[int] = None) -> None:
        self.seed = int(seed) if seed is not None else random.randint(0, 2**31 - 1)
        self.rng = random.Random(self.seed)

    # -- helpers ----------------------------------------------------------- #
    @staticmethod
    def make_task_id(generator: str, seed: int) -> str:
        digest = hashlib.sha1(f"{generator}:{seed}".encode()).hexdigest()[:8]
        return f"{generator}-{seed:08x}-{digest}"

    def _fresh_rng(self, seed: Optional[int]) -> Tuple[random.Random, int]:
        s = int(seed) if seed is not None else random.randint(0, 2**31 - 1)
        return random.Random(s), s

    @abstractmethod
    def generate(self, seed: Optional[int] = None) -> TaskSample:
        """Produce a fully verified task sample."""

    def __call__(self, seed: Optional[int] = None) -> TaskSample:
        return self.generate(seed)
