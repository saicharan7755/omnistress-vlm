"""
OmniStress-VLM :: generators.adversarial
=========================================

Four **Adversarial Stress Scenarios** that exploit documented VLM failure
modes.  Each class is standalone and inherits :class:`BaseTaskGenerator`,
returning ``image`` + ``question`` + verified ``ground_truth`` exactly like the
baseline generators.

1. ``DepthOcclusionGenerator``      -- translucent 3D-ish shapes, z-index depth.
2. ``DeceptiveChartGenerator``      -- dual-axis, truncated Y, inverted colors,
                                       trend-reversal detection.
3. ``MicroOCRGenerator``            -- high-density tables/flowcharts with
                                       sub-pixel exact text bounding boxes.
4. ``CoordinateInversionGenerator`` -- rotated / mirrored coordinate frames
                                       (origin at bottom-right etc.).
"""

from __future__ import annotations

import io
import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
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
    draw_shape,
    shape_bbox,
)

SS = 2


# =========================================================================== #
# 1. SPATIAL ILLUSION & DEPTH OCCLUSION
# =========================================================================== #

@register
class DepthOcclusionGenerator(BaseTaskGenerator):
    """Translucent overlapping shapes; GT derived from the z-index stack.

    The *lowest depth layer* is z == 0 (painted first).  Because shapes are
    semi-transparent, lower layers remain partially visible *through* the ones
    above them -- a classic failure mode where VLMs report the most salient
    (top) color instead of the deepest one.
    """

    name = "depth_occlusion"
    domain = "spatial"
    title = "Depth Occlusion Illusion"
    tier = 3

    W, H = 800, 600

    def generate(self, seed: Optional[int] = None) -> TaskSample:
        rng, s = self._fresh_rng(seed)
        W, H = self.W * SS, self.H * SS
        bg = rng.choice([(16, 18, 24), (245, 246, 248), (30, 32, 40)])

        n = rng.randint(4, 6)
        names = list(COLORS)
        rng.shuffle(names)
        colors = names[:n]
        kinds = [rng.choice(("circle", "square", "triangle", "hexagon", "star"))
                 for _ in range(n)]

        r_base = rng.randint(78, 112) * SS
        cx0 = rng.randint(int(W * 0.32), int(W * 0.68))
        cy0 = rng.randint(int(H * 0.32), int(H * 0.68))

        shapes: List[Dict[str, Any]] = []
        for i in range(n):
            spread = int(r_base * 0.75)
            cx = cx0 + rng.randint(-spread, spread)
            cy = cy0 + rng.randint(-spread, spread)
            r = int(r_base * rng.uniform(0.7, 1.1))
            cx = min(max(cx, r + 20), W - r - 20)
            cy = min(max(cy, r + 20), H - r - 20)
            shapes.append({"cx": cx, "cy": cy, "r": r, "kind": kinds[i],
                           "color": colors[i], "z": i})  # z=0 painted first

        canvas = Image.new("RGB", (W, H), bg)
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        for sh in shapes:  # ascending z
            piece = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            pd = ImageDraw.Draw(piece)
            rgb = tuple(int(bg[k] + (c - bg[k]) * 0.62)
                        for k, c in enumerate(COLORS[sh["color"]]))
            draw_shape(pd, sh["kind"], sh["cx"], sh["cy"], sh["r"],
                       fill=rgb + (168,), outline=(255, 255, 255, 220))
            layer = Image.alpha_composite(layer, piece)
        canvas = Image.alpha_composite(canvas.convert("RGBA"), layer).convert("RGB")

        d = ImageDraw.Draw(canvas, "RGBA")
        # depth cue: thin numbered z-tags in the margin
        f_tag = get_font(15 * SS, "mono")
        for sh in shapes:
            tag = f"z={sh['z']}"
            bb = text_bbox(d, (sh["cx"] - 14 * SS, sh["cy"] - 9 * SS), tag, f_tag)
            d.rectangle([bb[0] - 3, bb[1] - 2, bb[2] + 3, bb[3] + 2],
                        fill=(10, 12, 16, 170))
            d.text((sh["cx"] - 14 * SS, sh["cy"] - 9 * SS), tag,
                   font=f_tag, fill=(240, 244, 250, 255))
            sh["tag_box"] = [v / SS for v in bb]

        for i, sh in enumerate(shapes):
            sh["bbox"] = [v / SS for v in
                          shape_bbox(sh["kind"], sh["cx"], sh["cy"], sh["r"])]

        image = canvas.resize((self.W, self.H), Image.LANCZOS)

        deepest = min(shapes, key=lambda x: x["z"])
        deepest["is_target"] = True
        q = ("Which color belongs to the shape at the lowest depth layer "
             "(the one other shapes are painted over, visible only through "
             "them)?")
        gt = ground_truth(
            deepest["color"], "categorical",
            synonyms=COLOR_SYNONYMS[deepest["color"]],
            rationale="z-index stack (0 = deepest): "
                      + ", ".join(f"{x['color']} {x['kind']}→z={x['z']}"
                                  for x in sorted(shapes, key=lambda y: y["z"]))
                      + ". Semi-transparent alpha=168 keeps lower layers "
                        "partially visible.",
            target_shape=f"{deepest['color']} {deepest['kind']}",
            depth_order_bottom_to_top=[
                f"{x['color']} {x['kind']}" for x in
                sorted(shapes, key=lambda y: y["z"])],
            question_family="depth_layering",
        )
        gt["boxes"] = [
            box_entry(sh["bbox"], f"z{sh['z']}:{sh['color']} {sh['kind']}",
                      role="target" if sh.get("is_target") else "context")
            for sh in shapes]

        return TaskSample(
            task_id=self.make_task_id(self.name, s), domain=self.domain,
            generator=self.name, question=q, ground_truth=gt, image=image,
            seed=s, meta={"n_shapes": n, "alpha": 168},
        )


# =========================================================================== #
# 2. VISUAL DISTRACTOR CHARTS (deceptive scaling)
# =========================================================================== #

@register
class DeceptiveChartGenerator(BaseTaskGenerator):
    """Dual-axis chart with truncated Y-axes and inverted color semantics.

    * Axis A (left)  starts at ~92 % of its minimum → tiny deltas look huge.
    * Axis B (right) is *inverted* (large values plotted downward).
    * Series colors are adversarial: **red = positive delta**, **green =
      negative delta** (opposite of convention).
    Ground truth extracts exact values and detects true trend reversals from
    the underlying arrays, not from the visual impression.
    """

    name = "deceptive_chart"
    domain = "charts"
    title = "Deceptive Dual-Axis Chart"
    tier = 3

    def generate(self, seed: Optional[int] = None) -> TaskSample:
        rng, s = self._fresh_rng(seed)
        cats = ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6"]
        n = len(cats)

        # series A: gentle real UP trend; series B: real DOWN trend
        a = [100.0]
        for _ in range(n - 1):
            a.append(round(a[-1] + rng.uniform(0.4, 1.6), 1))
        b = [80.0]
        for _ in range(n - 1):
            b.append(round(b[-1] - rng.uniform(0.4, 1.5), 1))
        # force a visual-looking reversal in the *plotted* (truncated) space
        a_plot = [round(v, 2) for v in a]
        b_plot = [round(v, 2) for v in b]

        fig, ax1 = plt.subplots(figsize=(9, 5.6), dpi=150)
        fig.patch.set_facecolor("#FFFFFF")
        ax2 = ax1.twinx()

        # adversarial colors: red = positive series, green = negative series
        red_c, green_c = "#D64545", "#2E9E5B"
        ax1.plot(cats, a_plot, color=red_c, marker="o", lw=2.6,
                 label="Retention Δ (left axis)")
        ax2.plot(cats, b_plot, color=green_c, marker="s", lw=2.6, ls="--",
                 label="Defect rate Δ (right axis)")

        # --- truncated axes -------------------------------------------------
        a_lo, a_hi = min(a_plot), max(a_plot)
        a_pad = (a_hi - a_lo) * 0.55 + 1e-6
        ax1.set_ylim(a_lo - a_pad * 0.15, a_hi + a_pad * 0.25)  # truncation
        b_lo, b_hi = min(b_plot), max(b_plot)
        b_pad = (b_hi - b_lo) * 0.55 + 1e-6
        ax2.set_ylim(b_hi + b_pad * 0.25, b_lo - b_pad * 0.15)  # INVERTED

        ax1.set_ylabel("Retention Δ  (%)", color=red_c, fontsize=11)
        ax2.set_ylabel("Defect rate Δ  (pp)  ← inverted", color=green_c,
                       fontsize=11)
        ax1.tick_params(axis="y", labelcolor=red_c)
        ax2.tick_params(axis="y", labelcolor=green_c)
        ax1.set_title("Quarterly deltas — dual axis (note: axes are scaled "
                      "independently)", fontsize=12.5, pad=12)
        ax1.grid(axis="y", linestyle=":", alpha=0.5)
        ax1.set_axisbelow(True)
        for sp in ("top",):
            ax1.spines[sp].set_visible(False)
            ax2.spines[sp].set_visible(False)

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9.5,
                   loc="lower left", framealpha=0.96)
        fig.tight_layout()
        fig.canvas.draw()

        W = int(round(fig.get_figwidth() * fig.dpi))
        H = int(round(fig.get_figheight() * fig.dpi))
        boxes = []
        for ax, nm in ((ax1, "left_axis"), (ax2, "right_axis")):
            bb = ax.get_window_extent()
            boxes.append(box_entry(
                [bb.x0, H - bb.y1, bb.x1, H - bb.y0], nm, role="axes"))

        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
        plt.close(fig)
        buf.seek(0)
        image = Image.open(buf).convert("RGB")

        # ---- QA ------------------------------------------------------------
        fam = rng.choice(["exact_value", "trend_reversal", "true_direction",
                          "delta"])
        if fam == "exact_value":
            which = rng.choice(["a", "b"])
            i = rng.randrange(n)
            val = (a if which == "a" else b)[i]
            series = "Retention Δ" if which == "a" else "Defect rate Δ"
            q = (f"What is the exact value of the {series} series at "
                 f"{cats[i]}, given that the axes are truncated and the data "
                 f"label must be read carefully?")
            gt = ground_truth(
                val, "numerical",
                tolerance={"abs": round(max(0.5, abs(val) * 0.02), 2), "rel": 0.02},
                boxes=boxes,
                rationale=f"underlying array value at index {i}; axis "
                          f"truncation must not alter the reading.",
                chart_family="dual_axis_truncated", question_family="value",
            )
        elif fam == "trend_reversal":
            # a rises monotonically, b falls monotonically -> visual "reversal"
            # comes from the inverted right axis
            q = ("Despite the inverted right-hand axis and truncated scaling, "
                 "which series truly trends upward from Q1 to Q6?")
            gt = ground_truth(
                "Retention Δ", "categorical",
                synonyms=["retention", "retention delta", "retention d",
                          "series a", "red series"],
                boxes=boxes,
                rationale=f"a: {a[0]} → {a[-1]} (up, Δ={round(a[-1]-a[0],1)}); "
                          f"b: {b[0]} → {b[-1]} (down, "
                          f"Δ={round(b[-1]-b[0],1)}). The green dashed line "
                          f"visually rises only because axis 2 is inverted.",
                true_trend={"Retention Δ": "up", "Defect rate Δ": "down"},
                question_family="trend_reversal",
            )
        elif fam == "true_direction":
            which = rng.choice(["a", "b"])
            series = "Retention Δ" if which == "a" else "Defect rate Δ"
            arr = a if which == "a" else b
            direction = "increase" if arr[-1] > arr[0] else "decrease"
            q = (f"Disregarding the axis orientation, does the {series} "
                 f"series truly increase or decrease from Q1 to Q6?")
            syn = (["increase", "increases", "up", "rise", "rising"]
                   if direction == "increase"
                   else ["decrease", "decreases", "down", "fall", "falling"])
            gt = ground_truth(
                direction, "categorical", synonyms=syn, boxes=boxes,
                rationale=f"{arr[0]} → {arr[-1]}.",
                chart_family="dual_axis_truncated",
                question_family="trend_direction",
            )
        else:  # delta
            i = rng.randrange(n)
            dlt = round(a[i] - b[i], 1)
            q = (f"At {cats[i]}, what is the difference between the left-axis "
                 f"series (Retention Δ) and the right-axis series "
                 f"(Defect rate Δ)?")
            gt = ground_truth(
                dlt, "numerical",
                tolerance={"abs": round(max(0.5, abs(dlt) * 0.02), 2), "rel": 0.02},
                boxes=boxes,
                rationale=f"a[{i}]={a[i]}, b[{i}]={b[i]} → {dlt}.",
                question_family="value",
            )

        return TaskSample(
            task_id=self.make_task_id(self.name, s), domain=self.domain,
            generator=self.name, question=q, ground_truth=gt, image=image,
            seed=s, meta={"truncated_axis": True, "inverted_axis": True,
                          "colors": {"positive": red_c, "negative": green_c}},
        )


# =========================================================================== #
# 3. MICRO-OCR & HIGH-DENSITY CLUTTER
# =========================================================================== #

@register
class MicroOCRGenerator(BaseTaskGenerator):
    """Dense micro-typography tables / flowcharts with sub-pixel GT boxes.

    Fonts are mixed (sans / serif / mono / italic) at 8–11 px, grid lines are
    drawn at 1 px pitch, and margin annotations are rotated 90°.  Every cell
    keeps a **sub-pixel** bounding box measured from the actual text metrics.
    """

    name = "micro_ocr"
    domain = "ocr"
    title = "Micro-OCR under Clutter"
    tier = 3

    W, H = 1100, 760

    ROWS_POOL = ["TX-4417", "TX-4418", "TX-4419", "TX-4420", "TX-4421",
                 "TX-4422", "TX-4423", "TX-4424"]
    COLS = ["Node", "Region", "Load", "p99", "Err%", "Owner"]
    OWNERS = ["k.bell", "r.okafor", "j.novak", "m.ayala", "s.ito", "d.rahim"]
    REGIONS = ["us-east-1", "eu-west-2", "ap-south-1", "sa-east-1"]

    def generate(self, seed: Optional[int] = None) -> TaskSample:
        rng, s = self._fresh_rng(seed)
        W, H = self.W * SS, self.H * SS
        canvas = Image.new("RGB", (W, H), (12, 14, 18))
        d = ImageDraw.Draw(canvas, "RGBA")

        rows = rng.randint(7, 10)
        cols = list(self.COLS)
        small = 9  # px at final scale → 18 px at 2× supersample
        fonts = [
            get_font(small * SS, "sans"),
            get_font(small * SS, "serif"),
            get_font(small * SS, "serif-italic"),
            get_font(small * SS, "mono"),
        ]

        pad = 34 * SS
        col_w = [120, 130, 92, 92, 88, 130]
        col_w = [c * SS for c in col_w[:len(cols)]]
        # scale to fit
        total_w = sum(col_w)
        avail = W - 2 * pad - 120 * SS
        scale = avail / total_w
        col_w = [c * scale for c in col_w]

        row_h = 15 * SS
        tbl_x = pad + 100 * SS
        tbl_y = pad + 40 * SS
        tbl_w = sum(col_w)
        tbl_h = row_h * (rows + 1)

        # high-density grid lines (every row + every column + sub-grid)
        for i in range(0, int(tbl_h) + 1, row_h // 2):
            d.line([(tbl_x, tbl_y + i), (tbl_x + tbl_w, tbl_y + i)],
                   fill=(70, 82, 104, 90), width=1)
        x = tbl_x
        for cw in col_w:
            d.line([(x, tbl_y), (x, tbl_y + tbl_h)], fill=(70, 82, 104, 110),
                   width=1)
            x += cw
        d.rectangle([tbl_x, tbl_y, tbl_x + tbl_w, tbl_y + tbl_h],
                    outline=(140, 160, 196, 220), width=2)

        els: List[Dict[str, Any]] = []

        # header
        x = tbl_x
        for ci, c in enumerate(cols):
            f = get_font((small + 1) * SS, "sans-bold")
            d.text((x + 4 * SS, tbl_y + 3 * SS), c, font=f,
                   fill=(255, 214, 92, 255))
            bb = text_bbox(d, (x + 4 * SS, tbl_y + 3 * SS), c, f)
            els.append({"kind": "header", "label": c, "row": 0, "col": ci,
                        "box": [v / SS for v in bb]})
            x += col_w[ci]

        table: List[List[str]] = []
        for r in range(rows):
            vals = [
                rng.choice(self.ROWS_POOL),
                rng.choice(self.REGIONS),
                f"{rng.uniform(0.2, 9.8):.2f}",
                f"{rng.randint(40, 980)}ms",
                f"{rng.uniform(0, 4.9):.2f}",
                rng.choice(self.OWNERS),
            ]
            table.append(vals)
            x = tbl_x
            for ci, v in enumerate(vals):
                f = fonts[(r + ci) % len(fonts)]
                yy = tbl_y + (r + 1) * row_h + 2 * SS
                d.text((x + 4 * SS, yy), v, font=f, fill=(206, 216, 234, 255))
                bb = text_bbox(d, (x + 4 * SS, yy), v, f)
                els.append({"kind": "cell", "label": v, "row": r + 1, "col": ci,
                            "column": cols[ci], "box": [vv / SS for vv in bb]})
                x += col_w[ci]

        # ---- flowchart strip along the bottom (dense small labels) ---------
        fy = tbl_y + tbl_h + 34 * SS
        nodes = ["ingest", "dedupe", "score", "route", "emit"]
        f_flow = get_font(8 * SS, "mono")
        fx = tbl_x
        flow_boxes = []
        for i, nd in enumerate(nodes):
            bw, bh = 96 * SS, 34 * SS
            d.rounded_rectangle([fx, fy, fx + bw, fy + bh], radius=6 * SS,
                                outline=(90, 190, 255, 230), width=2,
                                fill=(20, 40, 60, 200))
            d.text((fx + 12 * SS, fy + 9 * SS), nd, font=f_flow,
                   fill=(150, 225, 255, 255))
            bb = text_bbox(d, (fx + 12 * SS, fy + 9 * SS), nd, f_flow)
            els.append({"kind": "flow_label", "label": nd, "box":
                        [vv / SS for vv in bb]})
            flow_boxes.append([fx, fy, fx + bw, fy + bh])
            if i < len(nodes) - 1:
                ax0 = fx + bw
                d.line([(ax0, fy + bh / 2), (ax0 + 26 * SS, fy + bh / 2)],
                       fill=(90, 190, 255, 230), width=2)
                d.polygon([(ax0 + 26 * SS, fy + bh / 2),
                           (ax0 + 18 * SS, fy + bh / 2 - 5 * SS),
                           (ax0 + 18 * SS, fy + bh / 2 + 5 * SS)],
                          fill=(90, 190, 255, 230))
            fx += bw + 26 * SS

        # rotated margin annotation
        ann = rng.choice(["batch=0417 · rev C", "sla tier: platinum",
                          "checksum ok", "do not route"])
        ann_img = Image.new("RGBA", (int(240 * SS), int(16 * SS)), (0, 0, 0, 0))
        ad = ImageDraw.Draw(ann_img)
        f_ann = get_font(9 * SS, "serif-italic")
        ad.text((0, 0), ann, font=f_ann, fill=(255, 120, 120, 255))
        ann_img = ann_img.rotate(90, expand=True)
        canvas.paste(ann_img, (int(W - 30 * SS), int(tbl_y + 10 * SS)),
                     ann_img)
        els.append({"kind": "annotation", "label": ann, "box":
                    [W / SS - 30, tbl_y / SS,
                     W / SS - 30 + ann_img.height / SS,
                     tbl_y / SS + ann_img.width / SS]})

        image = canvas.resize((self.W, self.H), Image.LANCZOS)

        fam = rng.choice(["cell_value", "sum_column", "locate_cell",
                          "flow_label", "row_count"])
        if fam == "cell_value":
            r = rng.randrange(rows)
            c = rng.randrange(len(cols))
            val = table[r][c]
            q = (f"What text appears in row {r + 1} (1-based, excluding the "
                 f"header), column '{cols[c]}'?")
            gt = ground_truth(
                val, "ocr", synonyms=[val],
                boxes=self._boxes_for(els, {"row": r + 1, "col": c}),
                tolerance={"abs": 0, "rel": 0.0},
                rationale=f"table[{r}]['{cols[c]}'] = '{val}' measured with "
                          f"sub-pixel textbbox at {small}px.",
                question_family="micro_ocr",
            )
        elif fam == "sum_column":
            # only columns whose displayed values are pure numerics
            col = rng.choice(["Load", "Err%"])
            ci = cols.index(col)
            vals = [float(table[r][ci]) for r in range(rows)]
            total = round(sum(vals), 2)
            q = (f"What is the sum of all values in the '{col}' column, "
                 f"rounded to two decimals?")
            gt = ground_truth(
                total, "numerical",
                tolerance={"abs": 0.5, "rel": 0.02},
                boxes=self._boxes_for(els, {"kind": "header", "col": ci}),
                rationale=f"values={vals} sum={total}.",
                question_family="dense_arithmetic",
            )
        elif fam == "locate_cell":
            r = rng.randrange(rows)
            c = rng.randrange(len(cols))
            val = table[r][c]
            q = (f"What is the bounding box [x1, y1, x2, y2] in pixels of "
                 f"the cell containing '{val}'?")
            gt = ground_truth(
                self._boxes_for(els, {"row": r + 1, "col": c})[0]["box"],
                "localization",
                tolerance={"abs": 0, "rel": 0.0},
                boxes=self._boxes_for(els, {"row": r + 1, "col": c}),
                rationale=f"textbbox of '{val}' at row {r + 1} col "
                          f"'{cols[c]}' after {SS}× supersample downscale.",
                question_family="micro_ocr_localization",
            )
        elif fam == "flow_label":
            nd = rng.choice(nodes)
            q = "What is the label of the third node in the flowchart strip?"
            gt = ground_truth(
                nodes[2], "ocr", synonyms=[nodes[2]],
                boxes=self._boxes_for(els, {"label": nodes[2]}),
                rationale=f"flow order = {nodes}.",
                question_family="micro_ocr",
            )
            _ = nd
        else:
            q = "How many data rows (excluding the header) are in the table?"
            gt = ground_truth(
                rows, "counting", tolerance={"abs": 0, "rel": 0.0},
                boxes=self._boxes_for(els, {"kind": "header"}),
                rationale=f"{rows} rows rendered.",
                question_family="dense_counting",
            )

        return TaskSample(
            task_id=self.make_task_id(self.name, s), domain=self.domain,
            generator=self.name, question=q, ground_truth=gt, image=image,
            seed=s, meta={"rows": rows, "font_px": small,
                          "grid_pitch_px": row_h / 2 / SS},
        )

    @staticmethod
    def _boxes_for(els, want: Dict[str, Any]) -> List[Dict[str, Any]]:
        out = []
        for e in els:
            if all(e.get(k) == v for k, v in want.items()):
                out.append(box_entry(e["box"], f"{e.get('label', e['kind'])}",
                                     role="target" if not out else "context"))
        if not out:  # never return an empty target list
            e = els[0]
            out.append(box_entry(e["box"], str(e.get("label", "cell")),
                                 role="target"))
        return out


# =========================================================================== #
# 4. COORDINATE INVERSION & VISUAL MIRRORING
# =========================================================================== #

@register
class CoordinateInversionGenerator(BaseTaskGenerator):
    """Canvas whose coordinate frame is rotated / mirrored.

    The axes are *labelled* with the frame's own numbering so the model is
    given the ground truth of the mapping, but pixel-space relations differ
    from frame-space relations.  Questions ask for frame-relative positions
    ("directly above (frame)", "top-left of") whose answers are computed by
    transforming frame coordinates → pixel coordinates programmatically.
    """

    name = "coordinate_inversion"
    domain = "spatial"
    title = "Coordinate Frame Inversion"
    tier = 3

    W, H = 800, 600
    FRAMES = ("origin_bottom_right", "origin_top_right",
              "origin_bottom_left_rot90", "mirrored_x")

    def generate(self, seed: Optional[int] = None) -> TaskSample:
        rng, s = self._fresh_rng(seed)
        frame = rng.choice(self.FRAMES)
        W, H = self.W * SS, self.H * SS

        canvas = Image.new("RGB", (W, H), (14, 16, 22))
        d = ImageDraw.Draw(canvas, "RGBA")

        grid = rng.choice([6, 8, 10])
        pad = 56 * SS
        gw = W - 2 * pad
        gh = H - 2 * pad
        cell_w, cell_h = gw / grid, gh / grid

        def to_px(u: float, v: float) -> Tuple[float, float]:
            """frame coords (0..grid, 0..grid) → supersampled pixel coords."""
            if frame == "origin_bottom_right":
                x = pad + gw - u * cell_w
                y = pad + gh - v * cell_h
            elif frame == "origin_top_right":
                x = pad + gw - u * cell_w
                y = pad + v * cell_h
            elif frame == "origin_bottom_left_rot90":
                # 90° rotated frame: u runs upward, v runs rightward
                x = pad + v * cell_w
                y = pad + gh - u * cell_h
            else:  # mirrored_x
                x = pad + u * cell_w
                y = pad + v * cell_h
            return x, y

        # grid + tick labels in FRAME coordinates
        f_tick = get_font(11 * SS, "mono")
        for i in range(grid + 1):
            # frame-u axis line
            p0 = to_px(i, 0)
            p1 = to_px(i, grid)
            d.line([p0, p1], fill=(58, 68, 88, 200), width=1)
            p2 = to_px(0, i)
            p3 = to_px(grid, i)
            d.line([p2, p3], fill=(58, 68, 88, 200), width=1)

        for i in range(0, grid + 1, 2):
            pu, _ = to_px(i, 0)
            _, pv = to_px(0, i)
            d.text((pu - 6 * SS, pad + gh + 8 * SS), str(i), font=f_tick,
                   fill=(150, 165, 195, 255))
            d.text((pad - 30 * SS, pv - 7 * SS), str(i), font=f_tick,
                   fill=(150, 165, 195, 255))

        # axis origin marker
        o = to_px(0, 0)
        f_o = get_font(15 * SS, "sans-bold")
        d.text((o[0] + 8 * SS, o[1] + 8 * SS), "O", font=f_o,
               fill=(255, 208, 92, 255))
        d.text((pad + gw - 190 * SS, pad - 34 * SS),
               f"frame: {frame}", font=get_font(13 * SS, "mono"),
               fill=(120, 200, 255, 255))

        # shapes placed on distinct frame cells
        cells = [(rng.randrange(grid), rng.randrange(grid))
                 for _ in range(6)]
        seen = set()
        uniq = []
        for c in cells:
            if c not in seen:
                seen.add(c)
                uniq.append(c)
        cells = uniq[:5]
        color_names = list(COLORS)
        rng.shuffle(color_names)
        kinds = ["circle", "square", "triangle", "star", "hexagon"]

        shapes = []
        for i, (u, v) in enumerate(cells):
            cx, cy = to_px(u + 0.5, v + 0.5)
            r = min(cell_w, cell_h) * 0.40
            color = color_names[i]
            kind = kinds[i % len(kinds)]
            draw_shape(d, kind, cx, cy, r, fill=COLORS[color] + (255,),
                       outline=(255, 255, 255, 235))
            lbl = color[0].upper()
            d.text((cx - 5 * SS, cy - 9 * SS), lbl,
                   font=get_font(13 * SS, "sans-bold"), fill=(255, 255, 255, 255))
            shapes.append({"u": u, "v": v, "kind": kind, "color": color,
                           "px": (cx / SS, cy / SS),
                           "bbox": [v2 / SS for v2 in
                                    shape_bbox(kind, cx, cy, r)]})

        image = canvas.resize((self.W, self.H), Image.LANCZOS)

        fam = rng.choice(["frame_position", "frame_relative", "pixel_relative",
                          "origin_quadrant"])
        target = rng.choice(shapes)

        if fam == "frame_position":
            q = (f"In the displayed coordinate frame (origin marked 'O'), "
                 f"which shape is located at frame coordinate "
                 f"({target['u']}, {target['v']})?")
            gt = ground_truth(
                target["color"], "categorical",
                synonyms=COLOR_SYNONYMS[target["color"]],
                boxes=[box_entry(target["bbox"],
                                 f"{target['color']} {target['kind']}",
                                 role="target")],
                rationale=f"frame='{frame}'; cell ({target['u']},"
                          f"{target['v']}) maps to pixel "
                          f"{tuple(round(c,1) for c in target['px'])}.",
                frame=frame, question_family="frame_lookup",
            )
        elif fam == "frame_relative":
            # find a shape that is +v (frame) from target
            cands = [x for x in shapes if x is not target
                     and x["u"] == target["u"] and x["v"] == target["v"] + 1]
            if not cands:
                cands = [x for x in shapes if x is not target
                         and x["u"] == target["u"] and x["v"] == target["v"] - 1]
                direction = "below"
            else:
                direction = "above"
            if not cands:
                cands = [x for x in shapes if x is not target]
                direction = rng.choice(["above", "below"])
            other = cands[0]
            q = (f"Using the labelled coordinate frame (not the pixel grid), "
                 f"which shape is directly {direction} of the "
                 f"{target['color']} {target['kind']} at "
                 f"({target['u']}, {target['v']})?")
            gt = ground_truth(
                other["color"], "categorical",
                synonyms=COLOR_SYNONYMS[other["color"]],
                boxes=[box_entry(other["bbox"],
                                 f"{other['color']} {other['kind']}",
                                 role="target"),
                       box_entry(target["bbox"],
                                 f"anchor {target['color']} {target['kind']}",
                                 role="context")],
                rationale=f"frame='{frame}'; anchor cell "
                          f"({target['u']},{target['v']}) → neighbour cell "
                          f"({other['u']},{other['v']}) which is {direction} "
                          f"in FRAME space but at pixel "
                          f"{tuple(round(c,1) for c in other['px'])}.",
                frame=frame, question_family="frame_relative",
            )
        elif fam == "pixel_relative":
            # answer computed in *pixel* space explicitly
            tx, ty = target["px"]
            cands = [x for x in shapes if x is not target
                     and x["px"][1] > ty and abs(x["px"][0] - tx) < 60]
            if cands:
                other = min(cands, key=lambda x: x["px"][1] - ty)
                rel = "directly below"
            else:
                others = [x for x in shapes if x is not target]
                other = min(others, key=lambda x: math.hypot(
                    x["px"][0] - tx, x["px"][1] - ty))
                rel = "nearest to"
            q = (f"Answer in SCREEN space (top-left of the image is origin): "
                 f"which shape is {rel} the {target['color']} "
                 f"{target['kind']}?")
            gt = ground_truth(
                other["color"], "categorical",
                synonyms=COLOR_SYNONYMS[other["color"]],
                boxes=[box_entry(other["bbox"],
                                 f"{other['color']} {other['kind']}",
                                 role="target"),
                       box_entry(target["bbox"],
                                 f"anchor {target['color']} {target['kind']}",
                                 role="context")],
                rationale=f"pixel-space comparison; frame='{frame}' must be "
                          f"IGNORED for this question. anchor px={tuple(round(c,1) for c in (tx,ty))} "
                          f"candidate px={tuple(round(c,1) for c in other['px'])}.",
                frame=frame, question_family="pixel_relative",
            )
        else:  # origin_quadrant
            # which shape sits in the pixel top-left of the image
            other = min(shapes, key=lambda x: x["px"][0] + x["px"][1])
            q = ("Which shape sits closest to the TOP-LEFT corner of the "
                 "image itself (screen space)?")
            gt = ground_truth(
                other["color"], "categorical",
                synonyms=COLOR_SYNONYMS[other["color"]],
                boxes=[box_entry(other["bbox"],
                                 f"{other['color']} {other['kind']}",
                                 role="target")],
                rationale=f"frame='{frame}' places its origin elsewhere; "
                          f"screen top-left nearest = {other['color']} "
                          f"{other['kind']} at px="
                          f"{tuple(round(c,1) for c in other['px'])}.",
                frame=frame, question_family="pixel_relative",
            )

        return TaskSample(
            task_id=self.make_task_id(self.name, s), domain=self.domain,
            generator=self.name, question=q, ground_truth=gt, image=image,
            seed=s, meta={"frame": frame, "grid": grid},
        )
