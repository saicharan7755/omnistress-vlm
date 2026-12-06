"""
OmniStress-VLM :: generators.easy_tier
=======================================

Tier-1 ("easy") generators — warm-up tasks with unambiguous, high-legibility
stimuli.  Together with the tier-2 baseline generators and the tier-3
adversarial scenarios they form a genuine **difficulty ladder**:

* **tier 1** — read the answer straight off the image
* **tier 2** — reason across the image (occlusion, layout, multi-series charts)
* **tier 3** — adversarial (depth illusion, deceptive scaling, micro-OCR,
  mirrored coordinate frames)

Every class inherits :class:`~generators.base.BaseTaskGenerator` and returns a
fully verified :class:`~generators.base.TaskSample` (image + question +
ground truth with tolerance, boxes and rationale).
"""

from __future__ import annotations

import io
import random
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from .base import (  # noqa: E402
    BaseTaskGenerator,
    TaskSample,
    box_entry,
    get_font,
    ground_truth,
    register,
    text_bbox,
)
from .spatial_gen import (  # noqa: E402
    COLORS,
    COLOR_SYNONYMS,
    SHAPE_SYNONYMS,
    draw_shape,
    shape_bbox,
)

PALETTE = ["#2E86AB", "#F18F01", "#1B998B", "#A23B72", "#C73E1D", "#3B7080"]
FRUIT = ["Apples", "Pears", "Plums", "Figs", "Dates", "Limes"]
WORDS = ["INVOICE", "DELIVERED", "SUSPENDED", "PENDING", "MERGED",
         "REJECTED", "ARCHIVED", "COMPATIBLE"]
BUTTONS = ["Deploy", "Publish", "Approve", "Freeze"]


# =========================================================================== #
# 1. Labeled bar chart (charts · tier 1)
# =========================================================================== #

@register
class SimpleBarChartGenerator(BaseTaskGenerator):
    """Single-series bar chart with the value printed above every bar.

    The label on the chart makes the numerical answer directly readable, so
    this tier measures *chart literacy* (which bar? what value?) before any
    multi-series or deceptive-scaling difficulty is introduced.
    """

    name = "simple_bar"
    domain = "charts"
    title = "Labeled Bar Read"
    tier = 1

    def generate(self, seed: Optional[int] = None) -> TaskSample:
        rng, s = self._fresh_rng(seed)
        cats = rng.sample(FRUIT, rng.randint(3, 5))
        values = [rng.randint(12, 95) for _ in cats]
        palette = rng.sample(PALETTE, len(cats))

        fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#FFFFFF")
        bars = ax.bar(cats, values, color=palette, edgecolor="white",
                      linewidth=1.2, width=0.68)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + max(values) * 0.02,
                    str(v), ha="center", va="bottom", fontsize=15,
                    fontweight="bold", color="#1B2432")
        ax.set_ylim(0, max(values) * 1.2)
        ax.set_ylabel("units sold", fontsize=11)
        ax.set_title(rng.choice(["Fruit stand — weekly sales",
                                 "Warehouse pick volume",
                                 "Units by produce type"]),
                     fontsize=13, pad=12)
        ax.grid(axis="y", linestyle=":", alpha=0.55)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="x", labelsize=12)
        fig.tight_layout()
        fig.canvas.draw()

        W = int(round(fig.get_figwidth() * fig.dpi))
        H = int(round(fig.get_figheight() * fig.dpi))
        ax_bb = ax.get_window_extent()
        ax_box = [ax_bb.x0, H - ax_bb.y1, ax_bb.x1, H - ax_bb.y0]
        bar_boxes = {}
        for patch, cat in zip(bars, cats):
            bb = patch.get_window_extent()
            bar_boxes[cat] = [bb.x0, H - bb.y1, bb.x1, H - bb.y0]

        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
        plt.close(fig)
        buf.seek(0)
        image = Image.open(buf).convert("RGB")

        if rng.random() < 0.55:      # direct read
            i = rng.randrange(len(cats))
            cat, val = cats[i], values[i]
            question = f"What is the value labeled above the {cat} bar?"
            gt = ground_truth(
                val, "numerical",
                tolerance={"abs": 0.5, "rel": 0.02},
                rationale=f"label printed above '{cat}' = {val} "
                          f"(rendered from data[{i}]).",
                category=cat, chart_type="labeled_bar",
            )
        else:                        # arg-max
            best_i = values.index(max(values))
            cat = cats[best_i]
            question = "Which category has the tallest bar?"
            gt = ground_truth(
                cat, "categorical", synonyms=[cat],
                rationale=f"values={dict(zip(cats, values))}; max = '{cat}'.",
                chart_type="labeled_bar",
            )
        target = gt.get("category", gt.get("answer"))
        boxes = [box_entry(ax_box, "plot_area", role="axes")]
        for cat in cats:
            boxes.append(box_entry(
                bar_boxes[cat], f"bar:{cat}",
                role="target" if cat == target else "context"))
        gt["boxes"] = boxes

        return TaskSample(
            task_id=self.make_task_id(self.name, s), domain=self.domain,
            generator=self.name, question=question, ground_truth=gt,
            image=image, seed=s,
            meta={"tier": self.tier, "chart_type": "labeled_bar",
                  "n_categories": len(cats)},
        )


# =========================================================================== #
# 2. Shape counting (spatial · tier 1)
# =========================================================================== #

@register
class ShapeCountGenerator(BaseTaskGenerator):
    """Non-overlapping shapes on a jittered 3×3 grid — no occlusion.

    Questions: count a specific colour+shape, identify the unique colour of a
    shape kind, or count everything.  Boxes are exact geometry.
    """

    name = "shape_count"
    domain = "spatial"
    title = "Shape Counting"
    tier = 1

    W, H = 800, 600

    def generate(self, seed: Optional[int] = None) -> TaskSample:
        rng, s = self._fresh_rng(seed)
        bg = rng.choice([(250, 250, 252), (246, 248, 250), (252, 251, 247)])
        canvas = Image.new("RGB", (self.W, self.H), bg)
        d = ImageDraw.Draw(canvas, "RGBA")

        n = rng.randint(4, 8)
        cells = rng.sample([(c, r) for c in range(3) for r in range(3)], n)
        kinds_pool = ["circle", "square", "triangle", "star", "hexagon"]
        color_pool = rng.sample(list(COLORS), rng.randint(4, 6))

        cell_w, cell_h = self.W / 3, self.H / 3
        r = int(min(cell_w, cell_h) * 0.30)
        shapes: List[Dict[str, Any]] = []
        for (c, rrow) in cells:
            cx = cell_w * (c + 0.5) + rng.randint(-14, 14)
            cy = cell_h * (rrow + 0.5) + rng.randint(-12, 12)
            kind = rng.choice(kinds_pool)
            color = rng.choice(color_pool)
            draw_shape(d, kind, cx, cy, r, fill=COLORS[color] + (255,),
                       outline=(255, 255, 255, 240))
            shapes.append({"kind": kind, "color": color,
                           "bbox": [v for v in shape_bbox(kind, cx, cy, r)]})

        # ---- question families (always answerable) ------------------------
        pair_counts: Dict[Tuple[str, str], int] = {}
        kind_counts: Dict[str, List[str]] = {}
        for sh in shapes:
            key = (sh["color"], sh["kind"])
            pair_counts[key] = pair_counts.get(key, 0) + 1
            kind_counts.setdefault(sh["kind"], []).append(sh["color"])

        fam = rng.choice(["count_pair", "unique_kind", "total"])
        target_idx: List[int] = []
        question = ""
        gt: Dict[str, Any] = {}

        if fam == "count_pair" and any(v >= 2 for v in pair_counts.values()):
            (color, kind) = rng.choice(
                [k for k, v in pair_counts.items() if v >= 2])
            cnt = pair_counts[(color, kind)]
            question = f"How many {color} {kind} shapes are in the image?"
            gt = ground_truth(
                cnt, "counting", tolerance={"abs": 0, "rel": 0.0},
                rationale=f"pixel-verified instances of ({color}, {kind}) = "
                          f"{cnt}; all pairs="
                          f"{ {f'{k[0]} {k[1]}': v for k, v in pair_counts.items()} }.",
                question_family="count_pair",
            )
            target_idx = [i for i, sh in enumerate(shapes)
                          if sh["color"] == color and sh["kind"] == kind]
        elif fam == "unique_kind":
            uniques = {k: v[0] for k, v in kind_counts.items() if len(v) == 1}
            if uniques:
                kind = rng.choice(sorted(uniques))
                color = uniques[kind]
                question = f"What color is the only {kind} in the image?"
                gt = ground_truth(
                    color, "categorical",
                    synonyms=COLOR_SYNONYMS[color],
                    rationale=f"'{kind}' appears exactly once → {color}.",
                    question_family="unique_kind",
                )
                target_idx = [i for i, sh in enumerate(shapes)
                              if sh["kind"] == kind]

        if not question:                      # fallbacks (always answerable)
            question = "How many shapes are drawn in this image?"
            gt = ground_truth(
                len(shapes), "counting", tolerance={"abs": 0, "rel": 0.0},
                rationale=f"{len(shapes)} shape objects on the 3×3 grid.",
                question_family="total_count",
            )
            target_idx = list(range(len(shapes)))

        boxes = [box_entry(sh["bbox"], f"{sh['color']} {sh['kind']}",
                           role="target" if i in target_idx else "context")
                 for i, sh in enumerate(shapes)]
        gt["boxes"] = boxes

        return TaskSample(
            task_id=self.make_task_id(self.name, s), domain=self.domain,
            generator=self.name, question=question, ground_truth=gt,
            image=canvas, seed=s,
            meta={"tier": self.tier, "n_shapes": len(shapes),
                  "family": gt.get("question_family")},
        )


# =========================================================================== #
# 3. Large-label OCR (ocr · tier 1)
# =========================================================================== #

@register
class LargeTextOCRGenerator(BaseTaskGenerator):
    """Big, high-contrast words — plain reading, no micro-typography.

    One word is highlighted with an amber frame; families: read the
    highlighted word, give the bounding box of a named word, or count words.
    """

    name = "large_text"
    domain = "ocr"
    title = "Large Label Reading"
    tier = 1

    W, H = 900, 520

    def generate(self, seed: Optional[int] = None) -> TaskSample:
        rng, s = self._fresh_rng(seed)
        dark = rng.random() < 0.5
        bg = (16, 19, 26) if dark else (247, 248, 251)
        fg = (238, 243, 250) if dark else (20, 24, 32)
        accent = (255, 176, 32)

        canvas = Image.new("RGB", (self.W, self.H), bg)
        d = ImageDraw.Draw(canvas, "RGBA")
        d.rounded_rectangle([24, 24, self.W - 24, self.H - 24], radius=18,
                            outline=(70, 82, 104, 255) if dark else
                                    (206, 213, 226, 255), width=3)

        k = rng.randint(3, 4)
        words = rng.sample(WORDS, k)
        size = rng.randint(46, 60)
        font = get_font(size, "sans-bold")
        top, bottom = 70, self.H - 60
        step = (bottom - top) / k

        entries = []
        for i, w in enumerate(words):
            y = top + i * step
            width = d.textlength(w, font)
            x = (self.W - width) / 2
            d.text((x, y), w, font=font, fill=fg + (255,))
            entries.append({"word": w,
                            "box": [v for v in text_bbox(d, (x, y), w, font)]})

        hi = rng.randrange(len(words))
        hx1, hy1, hx2, hy2 = entries[hi]["box"]
        d.rounded_rectangle([hx1 - 18, hy1 - 12, hx2 + 18, hy2 + 12],
                            radius=12, outline=accent + (255,), width=5)

        image = canvas

        fam = rng.choice(["read_highlight", "locate", "count"])
        if fam == "read_highlight":
            word = words[hi]
            question = ("What word is written inside the amber highlighted "
                        "frame?")
            gt = ground_truth(
                word, "ocr", synonyms=[word],
                rationale=f"highlighted entry #{hi + 1} renders '{word}' at "
                          f"{size}px.",
                question_family="large_ocr_read",
            )
            target = hi
        elif fam == "locate":
            target = rng.randrange(len(words))
            word = words[target]
            question = (f"Provide the bounding box [x1, y1, x2, y2] in pixels "
                        f"of the word '{word}'.")
            gt = ground_truth(
                [round(v, 2) for v in entries[target]["box"]],
                "localization", tolerance={"abs": 0, "rel": 0.0},
                rationale=f"textbbox of '{word}' measured at {size}px.",
                question_family="large_ocr_locate",
            )
        else:
            target = -1
            question = "How many words are shown inside the frame?"
            gt = ground_truth(
                len(words), "counting", tolerance={"abs": 0, "rel": 0.0},
                rationale=f"words = {words}.",
                question_family="large_ocr_count",
            )

        boxes = [box_entry(e["box"], e["word"],
                           role="target" if i == target else "context")
                 for i, e in enumerate(entries)]
        gt["boxes"] = boxes

        return TaskSample(
            task_id=self.make_task_id(self.name, s), domain=self.domain,
            generator=self.name, question=question, ground_truth=gt,
            image=image, seed=s,
            meta={"tier": self.tier, "font_px": size, "family":
                  gt.get("question_family")},
        )


# =========================================================================== #
# 4. Single-action wireframe (ui · tier 1)
# =========================================================================== #

@register
class SimpleWireframeGenerator(BaseTaskGenerator):
    """One header, one field, two buttons — the whole layout at a glance."""

    name = "simple_wireframe"
    domain = "ui"
    title = "Single Action Layout"
    tier = 1

    W, H = 800, 500

    def generate(self, seed: Optional[int] = None) -> TaskSample:
        rng, s = self._fresh_rng(seed)
        dark = rng.random() < 0.5
        if dark:
            bg, panel, line, text_c = (18, 21, 27), (26, 30, 38), (48, 55, 68), \
                (226, 232, 240)
            sub = (148, 158, 175)
        else:
            bg, panel, line, text_c = (246, 247, 250), (255, 255, 255), \
                (210, 216, 226), (22, 26, 34)
            sub = (104, 113, 128)
        accent = (77, 144, 255) if not dark else (88, 156, 255)

        canvas = Image.new("RGB", (self.W, self.H), bg)
        d = ImageDraw.Draw(canvas, "RGBA")
        f_title = get_font(30, "sans-bold")
        f_btn = get_font(24, "sans-bold")
        f_lbl = get_font(20, "sans")
        f_ph = get_font(18, "sans")

        # header
        d.rectangle([0, 0, self.W, 84], fill=panel)
        d.line([(0, 84), (self.W, 84)], fill=line, width=2)
        title = rng.choice(["Release Console", "Publish Queue", "Ship Control"])
        d.text((30, 24), title, font=f_title, fill=text_c + (255,))
        title_box = [v for v in text_bbox(d, (30, 24), title, f_title)]

        # field
        field_label = rng.choice(["Environment", "Target branch", "Region"])
        ly = 130
        d.text((40, ly), field_label, font=f_lbl, fill=sub + (255,))
        lbl_box = [v for v in text_bbox(d, (40, ly), field_label, f_lbl)]
        field_box = [40, ly + 32, self.W - 40, ly + 32 + 56]
        d.rounded_rectangle(field_box, radius=10, fill=panel, outline=line,
                            width=2)
        placeholder = rng.choice(["production", "main", "eu-west-1"])
        d.text((56, ly + 46), placeholder, font=f_ph, fill=sub + (255,))
        ph_box = [v for v in text_bbox(d, (56, ly + 46), placeholder, f_ph)]

        # buttons
        primary = rng.choice(BUTTONS)
        pb = [self.W - 300, self.H - 110, self.W - 40, self.H - 50]
        d.rounded_rectangle(pb, radius=12, fill=accent + (255,))
        tw = d.textlength(primary, f_btn)
        d.text(((pb[0] + pb[2] - tw) / 2, pb[1] + 14), primary, font=f_btn,
               fill=(255, 255, 255, 255))
        secondary = "Cancel"
        sb = [self.W - 470, self.H - 110, self.W - 320, self.H - 50]
        d.rounded_rectangle(sb, radius=12, outline=line + (255,), width=3)
        tw2 = d.textlength(secondary, f_btn)
        d.text(((sb[0] + sb[2] - tw2) / 2, sb[1] + 14), secondary,
               font=f_btn, fill=text_c + (255,))

        fam = rng.choice(["primary_label", "field_label", "primary_bbox"])
        if fam == "primary_label":
            question = f"What is the label of the large blue button?"
            gt = ground_truth(
                primary, "ocr", synonyms=[primary],
                rationale=f"primary button renders '{primary}' in the "
                          f"bottom-right action row.",
                question_family="ui_simple_label",
            )
            target_box = pb
        elif fam == "field_label":
            question = "What is the label of the text input field?"
            gt = ground_truth(
                field_label, "ocr", synonyms=[field_label],
                rationale=f"input labelled '{field_label}' with placeholder "
                          f"'{placeholder}'.",
                question_family="ui_simple_label",
            )
            target_box = lbl_box
        else:
            question = ("Provide the bounding box [x1, y1, x2, y2] in pixels "
                        "of the large blue button.")
            gt = ground_truth(
                [float(v) for v in pb], "localization",
                tolerance={"abs": 0, "rel": 0.0},
                rationale=f"primary button rect = {pb}.",
                question_family="ui_simple_bbox",
            )
            target_box = pb

        boxes = [
            box_entry(title_box, "header title", role="context"),
            box_entry(lbl_box, f"field label: {field_label}",
                      role="target" if target_box is lbl_box else "context"),
            box_entry(field_box, f"field: {field_label}", role="context"),
            box_entry(ph_box, f"placeholder: {placeholder}", role="context"),
            box_entry(pb, f"button: {primary}",
                      role="target" if target_box is pb else "context"),
            box_entry(sb, f"button: {secondary}", role="context"),
        ]
        gt["boxes"] = boxes

        return TaskSample(
            task_id=self.make_task_id(self.name, s), domain=self.domain,
            generator=self.name, question=question, ground_truth=gt,
            image=canvas, seed=s,
            meta={"tier": self.tier, "theme": "dark" if dark else "light",
                  "family": gt.get("question_family")},
        )
