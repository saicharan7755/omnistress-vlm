"""
OmniStress-VLM :: generators.spatial_gen
===============================================

Generator B — **SpatialGeometryGenerator**

Renders 2D overlapping shapes (with optional translucent "3D-ish" shading) and
computes spatial ground truth *programmatically*:

* relative position  -- "What shape is directly below the blue triangle?"
* occlusion counts    -- how many shapes are ≥15 % covered by a higher layer
* depth layering      -- bottom / top layer colour
* adjacency / centres -- via exact shape bounding boxes

Everything is drawn at 2× supersampling and downsampled for clean edges, and
each shape keeps its own boolean mask so occlusion percentages are pixel-exact.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .base import (
    BaseTaskGenerator,
    TaskSample,
    box_entry,
    ground_truth,
    register,
)

SS = 2  # supersampling factor

SHAPES = ("circle", "square", "triangle", "star", "hexagon", "diamond")

COLORS: Dict[str, Tuple[int, int, int]] = {
    "red": (214, 69, 65),
    "blue": (58, 116, 196),
    "green": (60, 150, 90),
    "amber": (230, 160, 40),
    "purple": (140, 90, 190),
    "teal": (45, 170, 165),
    "pink": (222, 112, 164),
    "grey": (132, 140, 152),
    "navy": (44, 62, 110),
}

COLOR_SYNONYMS: Dict[str, List[str]] = {
    "red": ["red", "crimson", "scarlet"],
    "blue": ["blue", "azure", "cobalt"],
    "green": ["green", "emerald"],
    "amber": ["amber", "orange", "gold"],
    "purple": ["purple", "violet"],
    "teal": ["teal", "cyan", "turquoise"],
    "pink": ["pink", "magenta"],
    "grey": ["grey", "gray", "silver"],
    "navy": ["navy", "dark blue"],
}

SHAPE_SYNONYMS: Dict[str, List[str]] = {
    "circle": ["circle", "oval", "round shape", "disk"],
    "square": ["square", "rectangle", "box", "quadrilateral"],
    "triangle": ["triangle", "trigon", "delta"],
    "star": ["star", "star shape", "pentagram"],
    "hexagon": ["hexagon", "six-sided shape", "six sided polygon"],
    "diamond": ["diamond", "rhombus", "rotated square"],
}


# --------------------------------------------------------------------------- #
# shape drawing helpers (operate in supersampled coordinates)
# --------------------------------------------------------------------------- #

def _regular_polygon(cx, cy, r, n, rot_deg=0.0) -> List[Tuple[float, float]]:
    pts = []
    for i in range(n):
        a = math.radians(rot_deg) + i * 2 * math.pi / n
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def _star_polygon(cx, cy, r, n=5, rot_deg=-90.0) -> List[Tuple[float, float]]:
    pts = []
    for i in range(n * 2):
        a = math.radians(rot_deg) + i * math.pi / n
        rad = r if i % 2 == 0 else r * 0.45
        pts.append((cx + rad * math.cos(a), cy + rad * math.sin(a)))
    return pts


def draw_shape(draw: ImageDraw.ImageDraw, kind: str, cx: float, cy: float,
               r: float, fill, outline=None) -> None:
    if kind == "circle":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill,
                     outline=outline, width=2)
    elif kind == "square":
        draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=fill,
                       outline=outline, width=2)
    elif kind == "triangle":
        pts = [(cx, cy - r * 1.12),
               (cx - r * 1.05, cy + r * 0.82),
               (cx + r * 1.05, cy + r * 0.82)]
        draw.polygon(pts, fill=fill, outline=outline, width=2)
    elif kind == "diamond":
        pts = [(cx, cy - r * 1.15), (cx + r, cy), (cx, cy + r * 1.15),
               (cx - r, cy)]
        draw.polygon(pts, fill=fill, outline=outline, width=2)
    elif kind == "hexagon":
        draw.polygon(_regular_polygon(cx, cy, r * 1.08, 6, rot_deg=30),
                     fill=fill, outline=outline, width=2)
    else:  # star
        draw.polygon(_star_polygon(cx, cy, r * 1.2), fill=fill,
                     outline=outline, width=2)


def shape_bbox(kind: str, cx: float, cy: float, r: float) -> Tuple[float, float, float, float]:
    if kind == "triangle":
        return (cx - r * 1.05, cy - r * 1.12, cx + r * 1.05, cy + r * 0.82)
    if kind == "diamond":
        return (cx - r, cy - r * 1.15, cx + r, cy + r * 1.15)
    if kind == "hexagon":
        rr = r * 1.08
        return (cx - rr * math.cos(math.radians(30)) * 1.0, cy - rr,
                cx + rr * math.cos(math.radians(30)) * 1.0, cy + rr)
    if kind == "star":
        rr = r * 1.2
        return (cx - rr, cy - rr, cx + rr, cy + rr)
    return (cx - r, cy - r, cx + r, cy + r)


# --------------------------------------------------------------------------- #
# Generator
# --------------------------------------------------------------------------- #

@register
class SpatialGeometryGenerator(BaseTaskGenerator):
    """Overlapping-shape scenes with pixel-verified spatial ground truth."""

    name = "spatial"
    domain = "spatial"
    title = "Spatial / Occlusion Reasoning"
    tier = 2

    W, H = 800, 600

    # ------------------------------------------------------------------ #
    def generate(self, seed: Optional[int] = None) -> TaskSample:
        rng, s = self._fresh_rng(seed)
        W, H = self.W * SS, self.H * SS
        bg = rng.choice([(250, 250, 250), (246, 247, 249), (252, 250, 246)])

        n = rng.randint(4, 7)
        r_base = rng.randint(70, 105) * SS

        # ---- placement: one tight cluster + scattered shapes ---------------
        cluster_cx = rng.randint(int(W * 0.30), int(W * 0.70))
        cluster_cy = rng.randint(int(H * 0.30), int(H * 0.70))

        placed: List[Dict[str, Any]] = []
        attempts = 0
        while len(placed) < n and attempts < 400:
            attempts += 1
            if len(placed) < 3 or rng.random() < 0.55:
                cx = cluster_cx + rng.randint(-r_base, r_base)
                cy = cluster_cy + rng.randint(-r_base, r_base)
            else:
                cx = rng.randint(int(r_base * 1.4), W - int(r_base * 1.4))
                cy = rng.randint(int(r_base * 1.4), H - int(r_base * 1.4))
            r = int(r_base * rng.uniform(0.62, 1.18))
            if not (r * 1.3 < cx < W - r * 1.3 and r * 1.3 < cy < H - r * 1.3):
                continue
            ok = True
            for p in placed:
                d = math.hypot(p["cx"] - cx, p["cy"] - cy)
                if d < (p["r"] + r) * 0.55:  # too much overlap -> reject
                    ok = False
                    break
            if not ok:
                continue
            kind = rng.choice(SHAPES)
            color = rng.choice(list(COLORS))
            placed.append({"cx": cx, "cy": cy, "r": r, "kind": kind,
                           "color": color, "z": len(placed)})
        if len(placed) < 3:
            # deterministic fallback: simple grid
            placed = []
            for i in range(4):
                placed.append({
                    "cx": int(W * (0.28 + 0.16 * i)),
                    "cy": int(H * 0.5),
                    "r": r_base,
                    "kind": SHAPES[i % len(SHAPES)],
                    "color": list(COLORS)[i % len(COLORS)],
                    "z": i,
                })

        rng.shuffle(placed)  # draw order = z-order
        for i, p in enumerate(placed):
            p["z"] = i  # 0 = bottom (lowest depth layer)

        # ---- paint --------------------------------------------------------
        canvas = Image.new("RGB", (W, H), bg)
        draw = ImageDraw.Draw(canvas, "RGBA")

        masks: List[np.ndarray] = []
        for p in placed:
            rgb = COLORS[p["color"]]
            # subtle "3D" shading: light edge highlight + soft shadow
            draw_shape(draw, "circle", p["cx"] + 6, p["cy"] + 8, p["r"],
                       fill=(0, 0, 0, 42))
            draw_shape(draw, p["kind"], p["cx"], p["cy"], p["r"],
                       fill=rgb + (255,), outline=(255, 255, 255, 210))
            # top-left specular arc for depth cue
            draw_shape(draw, p["kind"], p["cx"], p["cy"], p["r"], fill=None,
                       outline=(255, 255, 255, 90))

            m_img = Image.new("L", (W, H), 0)
            m_draw = ImageDraw.Draw(m_img)
            draw_shape(m_draw, p["kind"], p["cx"], p["cy"], p["r"], fill=255)
            masks.append(np.array(m_img) > 0)

        # ---- occlusion stats (pixel exact) --------------------------------
        for i, p in enumerate(placed):
            higher = np.zeros((H, W), dtype=bool)
            for j in range(i + 1, len(placed)):
                higher |= masks[j]
            overlap = int(np.count_nonzero(masks[i] & higher))
            area = int(np.count_nonzero(masks[i]))
            p["occl_frac"] = overlap / area if area else 0.0
            p["bbox"] = [v / SS for v in shape_bbox(p["kind"], p["cx"], p["cy"], p["r"])]
            p["area_px"] = area

        image = canvas.resize((self.W, self.H), Image.LANCZOS)

        # ---- choose a question with a guaranteed unique answer -------------
        question, gt = self._pick_qa(rng, placed, image.size)

        boxes = [box_entry(p["bbox"], f"{p['color']} {p['kind']}",
                           role="target" if p.get("is_target") else "context")
                 for p in placed]
        gt["boxes"] = boxes
        gt["depth_order_bottom_to_top"] = [
            f"{p['color']} {p['kind']}" for p in sorted(placed, key=lambda q: q["z"])
        ]

        return TaskSample(
            task_id=self.make_task_id(self.name, s),
            domain=self.domain,
            generator=self.name,
            question=question,
            ground_truth=gt,
            image=image,
            seed=s,
            meta={"n_shapes": len(placed),
                  "occluded_count": sum(1 for p in placed if p["occl_frac"] >= 0.15)},
        )

    # ------------------------------------------------------------------ #
    @staticmethod
    def _pick_qa(rng: random.Random, placed: List[Dict[str, Any]],
                 size: Tuple[int, int]) -> Tuple[str, Dict[str, Any]]:
        W, H = size
        templates = ["below", "above", "left_of", "right_of", "deepest",
                     "occluded_count", "topmost"]
        rng.shuffle(templates)

        for t in templates:
            if t == "deepest":
                bottom = min(placed, key=lambda p: p["z"])
                bottom["is_target"] = True
                q = ("What is the color of the shape at the lowest depth "
                     "layer — the one every other shape is painted on top "
                     "of?")
                return q, ground_truth(
                    bottom["color"], "categorical",
                    synonyms=COLOR_SYNONYMS[bottom["color"]],
                    rationale="z-index order bottom→top: "
                              + ", ".join(f"{p['color']} {p['kind']}(z={p['z']})"
                                          for p in sorted(placed, key=lambda x: x["z"])),
                    target_shape=f"{bottom['color']} {bottom['kind']}",
                    question_family="depth_layering",
                )

            if t == "occluded_count":
                cnt = sum(1 for p in placed if p["occl_frac"] >= 0.15)
                if cnt == 0:
                    continue
                q = ("How many shapes are at least 15% covered by a shape "
                     "drawn on top of them?")
                return q, ground_truth(
                    cnt, "counting", tolerance={"abs": 0, "rel": 0.0},
                    rationale="per-shape pixel overlap with union of higher "
                              "layers: "
                              + ", ".join(f"{p['color']} {p['kind']}="
                                          f"{p['occl_frac']:.0%}"
                                          for p in placed),
                    question_family="occlusion_count",
                )

            if t == "topmost":
                top = max(placed, key=lambda p: p["z"])
                if top["occl_frac"] > 0.02:
                    continue  # top shape must be fully visible
                others = [p for p in placed if p["z"] < top["z"]
                          and p["occl_frac"] >= 0.05]
                if not others:
                    continue
                top["is_target"] = True
                q = ("Which shape is drawn on the very top layer (fully "
                     "visible, overlapping at least one other shape)?")
                covered = [f"{o['color']} {o['kind']}" for o in others]
                return q, ground_truth(
                    top["kind"], "categorical",
                    synonyms=SHAPE_SYNONYMS[top["kind"]],
                    rationale=f"z={top['z']} is highest; covers {covered}",
                    target_shape=f"{top['color']} {top['kind']}",
                    question_family="topmost",
                )

            # relative position templates
            axis = {"below": ("y", +1), "above": ("y", -1),
                    "left_of": ("x", -1), "right_of": ("x", +1)}[t]
            verb = {"below": "directly below", "above": "directly above",
                    "left_of": "immediately to the left of",
                    "right_of": "immediately to the right of"}[t]

            for a in placed:
                for b in placed:
                    if a is b:
                        continue
                    ax, ay = a["cx"] / SS, a["cy"] / SS
                    bx, by = b["cx"] / SS, b["cy"] / SS
                    if axis[0] == "y":
                        if not (abs(bx - ax) < 0.45 * (a["r"] / SS)):
                            continue
                        if (by - ay) * axis[1] <= 0:
                            continue
                        if abs(by - ay) > 1.9 * (a["r"] / SS):
                            continue
                    else:
                        if not (abs(by - ay) < 0.45 * (a["r"] / SS)):
                            continue
                        if (bx - ax) * axis[1] <= 0:
                            continue
                        if abs(bx - ax) > 1.9 * (a["r"] / SS):
                            continue
                    # ensure a unique answer for this anchor
                    others = []
                    for c in placed:
                        if c is a or c is b:
                            continue
                        cx_, cy_ = c["cx"] / SS, c["cy"] / SS
                        if axis[0] == "y":
                            good = (abs(cx_ - ax) < 0.45 * (a["r"] / SS)
                                    and (cy_ - ay) * axis[1] > 0
                                    and abs(cy_ - ay) <= 1.9 * (a["r"] / SS))
                        else:
                            good = (abs(cy_ - ay) < 0.45 * (a["r"] / SS)
                                    and (cx_ - ax) * axis[1] > 0
                                    and abs(cx_ - ax) <= 1.9 * (a["r"] / SS))
                        if good:
                            others.append(c)
                    if others:
                        continue  # ambiguous -> try another pair
                    a["is_target"] = True
                    q = (f"What shape is {verb} the {a['color']} {a['kind']}?")
                    return q, ground_truth(
                        b["kind"], "categorical",
                        synonyms=SHAPE_SYNONYMS[b["kind"]],
                        rationale=f"anchor centre=({ax:.0f},{ay:.0f}); "
                                  f"candidate '{b['color']} {b['kind']}' "
                                  f"centre=({bx:.0f},{by:.0f}) is the only "
                                  f"shape satisfying the relation.",
                        anchor=f"{a['color']} {a['kind']}",
                        target_shape=f"{b['color']} {b['kind']}",
                        question_family="relative_position",
                    )

        # last resort — always answerable
        cnt = len(placed)
        q = "How many shapes are drawn in this image?"
        return q, ground_truth(cnt, "counting", tolerance={"abs": 0, "rel": 0.0},
                               rationale="count of drawn shape objects.",
                               question_family="counting")
