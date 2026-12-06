"""
OmniStress-VLM :: generators.chart_gen
=============================================

Generator A — **ChartGenerator**

Fully programmatic Matplotlib chart synthesis.  Every visual property
(series counts, categories, values, palette, legend placement, tick rotation)
is randomized from a seed, and the ground truth (exact values, arg-max,
differences, shares, trends) is computed from the *same* data arrays that are
handed to Matplotlib -- so the answers are verifiable by construction.

Supported chart families: grouped bars, stacked bars, line, scatter.
"""

from __future__ import annotations

import io
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")  # headless / Streamlit safe
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from .base import (  # noqa: E402
    BaseTaskGenerator,
    TaskSample,
    box_entry,
    ground_truth,
    register,
)

# --------------------------------------------------------------------------- #
# Randomized style pools
# --------------------------------------------------------------------------- #

PALETTES: List[List[str]] = [
    ["#2E86AB", "#A23B72", "#F18F01", "#C73E1D", "#3B7080"],
    ["#1B998B", "#ED217C", "#FFD166", "#06D6A0", "#3D5A80"],
    ["#E63946", "#457B9D", "#F4A261", "#2A9D8F", "#8E7DBE"],
    ["#5E60CE", "#64DFDF", "#FF8FA3", "#FFE66D", "#48BFE3"],
    ["#BC6C25", "#606C38", "#283618", "#DDA15E", "#FEFAE0"],
    ["#7B2CBF", "#C77DFF", "#E0AAFF", "#5A189A", "#9D4EDD"],
]

SERIES_POOL = [
    "North Region", "South Region", "East Region", "West Region",
    "Desktop", "Mobile", "Tablet", "Kiosk",
    "Segment A", "Segment B", "Segment C", "Segment D",
    "Model Alpha", "Model Beta", "Model Gamma",
    "Baseline", "Variant 1", "Variant 2",
]

CATEGORY_POOLS: List[List[str]] = [
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug"],
    ["Q1", "Q2", "Q3", "Q4"],
    ["2019", "2020", "2021", "2022", "2023", "2024"],
    ["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot"],
    ["Trial A", "Trial B", "Trial C", "Trial D", "Trial E"],
    ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
]

TITLE_TEMPLATES = [
    "{metric} by {group}",
    "{metric} across {group}",
    "Quarterly {metric} — {group} breakdown",
    "{metric}: {group} comparison",
]

METRICS = [
    "Revenue", "Latency", "Throughput", "Conversion", "Retention",
    "Accuracy", "Units Sold", "Error Rate", "Spend", "Headcount",
]
GROUPS = ["region", "channel", "cohort", "segment", "platform", "quarter"]

CHART_TYPES = ("bar", "stacked_bar", "line", "scatter")


@register
class ChartGenerator(BaseTaskGenerator):
    """Multi-series chart synthesis with exact numeric ground truth."""

    name = "chart"
    domain = "charts"
    title = "Chart Value Extraction"
    tier = 2

    # ------------------------------------------------------------------ #
    def generate(self, seed: Optional[int] = None) -> TaskSample:
        rng, s = self._fresh_rng(seed)
        chart_type = rng.choice(CHART_TYPES)
        palette = list(rng.choice(PALETTES))

        n_series = rng.randint(2, min(4, len(SERIES_POOL)))
        series_names = rng.sample(SERIES_POOL, n_series)
        categories = list(rng.choice(CATEGORY_POOLS))
        if len(categories) < 4:
            categories = categories + ["Extra"] * (4 - len(categories))
        n_cats = len(categories)

        # ---- synthetic data ------------------------------------------------
        data: Dict[str, List[float]] = {}
        for si, sname in enumerate(series_names):
            start = rng.uniform(35, 140)
            drift = rng.uniform(-14, 16)
            vals: List[float] = []
            v = start
            for _ in range(n_cats):
                v = max(4.0, v + drift + rng.uniform(-7, 7))
                vals.append(round(v, 1))
            data[sname] = vals

        fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#FFFFFF")

        # ---- render --------------------------------------------------------
        x = list(range(n_cats))
        if chart_type == "bar":
            width = 0.8 / n_series
            for si, sname in enumerate(series_names):
                ax.bar(
                    [xi + si * width for xi in x],
                    data[sname], width=width,
                    label=sname, color=palette[si % len(palette)],
                    edgecolor="white", linewidth=0.6,
                )
            ax.set_xticks([xi + width * (n_series - 1) / 2 for xi in x])
        elif chart_type == "stacked_bar":
            bottom = [0.0] * n_cats
            for si, sname in enumerate(series_names):
                ax.bar(x, data[sname], bottom=bottom, label=sname,
                       color=palette[si % len(palette)],
                       edgecolor="white", linewidth=0.6)
                bottom = [b + v for b, v in zip(bottom, data[sname])]
        elif chart_type == "line":
            for si, sname in enumerate(series_names):
                ax.plot(x, data[sname], label=sname,
                        color=palette[si % len(palette)],
                        linewidth=2.4, marker=rng.choice(["o", "s", "^", "D"]),
                        markersize=6, alpha=0.95)
            ax.fill_between(x, data[series_names[0]], alpha=0.10,
                            color=palette[0])
        else:  # scatter
            for si, sname in enumerate(series_names):
                jitter = [xi + rng.uniform(-0.16, 0.16) for xi in x]
                ax.scatter(jitter, data[sname], label=sname,
                           color=palette[si % len(palette)],
                           s=90, edgecolors="white", linewidths=0.8, zorder=3)
            ax.set_xticks(x)

        rot = rng.choice([0, 25, 35, 45])
        if chart_type in ("stacked_bar", "line", "scatter"):
            ax.set_xticks(x)
        ax.set_xticklabels(categories, rotation=rot,
                           ha="right" if rot else "center", fontsize=11)
        ax.tick_params(axis="y", labelsize=10)
        ax.set_ylabel(rng.choice(["value", "units", "index", "score", "USD (k)"]),
                      fontsize=11)
        metric = rng.choice(METRICS)
        ax.set_title(rng.choice(TITLE_TEMPLATES).format(
            metric=metric, group=rng.choice(GROUPS)), fontsize=13, pad=12)
        ax.grid(axis="y", linestyle=":", alpha=0.55)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        leg = ax.legend(fontsize=9.5, framealpha=0.95, loc="upper right",
                        title=rng.choice(["Series", "Legend", series_names[0]]))
        leg.get_title().set_fontsize(9.5)

        fig.tight_layout()
        fig.canvas.draw()

        # ---- image + pixel boxes -------------------------------------------
        W = int(round(fig.get_figwidth() * fig.dpi))
        H = int(round(fig.get_figheight() * fig.dpi))
        ax_bb = ax.get_window_extent()
        ax_box = [ax_bb.x0, H - ax_bb.y1, ax_bb.x1, H - ax_bb.y0]
        boxes = [box_entry(ax_box, "plot_area", role="axes")]
        leg_bb = leg.get_window_extent()
        boxes.append(box_entry(
            [leg_bb.x0, H - leg_bb.y1, leg_bb.x1, leg_bb.y0],
            "legend", role="legend"))

        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
        plt.close(fig)
        buf.seek(0)
        image = Image.open(buf).convert("RGB")

        # ---- question / ground truth ---------------------------------------
        question, gt = self._make_qa(rng, chart_type, categories, series_names,
                                     data, boxes, metric)

        return TaskSample(
            task_id=self.make_task_id(self.name, s),
            domain=self.domain,
            generator=self.name,
            question=question,
            ground_truth=gt,
            image=image,
            seed=s,
            meta={"chart_type": chart_type, "palette": palette,
                  "n_series": n_series, "n_categories": n_cats},
        )

    # ------------------------------------------------------------------ #
    @staticmethod
    def _make_qa(rng: random.Random, chart_type: str, categories, series_names,
                 data: Dict[str, List[float]], boxes, metric) \
            -> Tuple[str, Dict[str, Any]]:
        kind = rng.choice(["value", "argmax_total", "difference", "count",
                           "trend", "share", "argmax_series"])
        eps = 1e-9

        if kind == "value":
            sname = rng.choice(series_names)
            cat = rng.choice(categories)
            i = categories.index(cat)
            val = data[sname][i]
            q = (f"In the chart, what is the exact value of the "
                 f"{sname} series for {cat}?")
            return q, ground_truth(
                val, "numerical",
                tolerance={"abs": round(max(0.5, abs(val) * 0.01), 2), "rel": 0.02},
                boxes=boxes,
                rationale=f"data['{sname}'][{i}] = {val} (read from the "
                          f"rendered {chart_type} series).",
                series=sname, category=cat, chart_type=chart_type,
            )

        if kind == "argmax_total":
            totals = {c: round(sum(data[s][i] for s in series_names), 1)
                      for i, c in enumerate(categories)}
            best = max(totals, key=totals.get)
            q = ("Which category has the highest combined total across all "
                 "plotted series?")
            return q, ground_truth(
                best, "categorical", boxes=boxes,
                synonyms=[best],
                rationale=f"totals = {totals}; max = '{best}'.",
                all_totals=totals, chart_type=chart_type,
            )

        if kind == "argmax_series":
            sums = {s: round(sum(data[s]), 1) for s in series_names}
            best = max(sums, key=sums.get)
            q = "Which series has the largest overall sum of values?"
            return q, ground_truth(
                best, "categorical", boxes=boxes, synonyms=[best],
                rationale=f"sums = {sums}; max = '{best}'.",
                chart_type=chart_type,
            )

        if kind == "difference":
            a, b = rng.sample(series_names, 2)
            cat = rng.choice(categories)
            i = categories.index(cat)
            diff = round(data[a][i] - data[b][i], 1)
            if abs(diff) < 0.5:  # avoid degenerate answers
                a, b = b, a
                diff = round(data[a][i] - data[b][i], 1)
            q = (f"What is the difference ( {a} minus {b} ) for {cat}?")
            return q, ground_truth(
                diff, "numerical",
                tolerance={"abs": round(max(0.5, abs(diff) * 0.01), 2), "rel": 0.02},
                boxes=boxes,
                rationale=f"{a}[{i}]={data[a][i]}, {b}[{i}]={data[b][i]} "
                          f"→ {diff}.",
                chart_type=chart_type,
            )

        if kind == "count":
            q = "How many distinct data series are plotted in this chart?"
            return q, ground_truth(
                len(series_names), "counting",
                tolerance={"abs": 0, "rel": 0.0},
                boxes=boxes,
                rationale=f"{len(series_names)} series in legend: "
                          f"{series_names}.",
                chart_type=chart_type,
            )

        if kind == "trend":
            sname = rng.choice(series_names)
            i1, i2 = sorted(rng.sample(range(len(categories)), 2))
            v1, v2 = data[sname][i1], data[sname][i2]
            delta = v2 - v1
            if abs(delta) < 1.0:
                answer = "stays level"
            elif delta > 0:
                answer = "increase"
            else:
                answer = "decrease"
            q = (f"From {categories[i1]} to {categories[i2]}, does the "
                 f"{sname} series increase, decrease, or stay level?")
            syn = {
                "increase": ["increase", "increases", "up", "rises", "rise",
                             "goes up", "positive trend", "upward"],
                "decrease": ["decrease", "decreases", "down", "falls", "fall",
                             "goes down", "negative trend", "downward"],
                "stays level": ["stays level", "stable", "unchanged", "flat",
                                "no change", "constant", "level"],
            }[answer]
            return q, ground_truth(
                answer, "categorical", boxes=boxes, synonyms=syn,
                rationale=f"{sname}: {categories[i1]}={v1} → "
                          f"{categories[i2]}={v2} (Δ={round(delta, 1)}).",
                chart_type=chart_type,
            )

        # share
        sname = rng.choice(series_names)
        cat = rng.choice(categories)
        i = categories.index(cat)
        total = sum(data[s][i] for s in series_names)
        share = round(100.0 * data[sname][i] / total, 1) if total > eps else 0.0
        q = (f"For {cat}, what percentage of the stacked total comes from "
             f"the {sname} series (rounded to one decimal)?")
        return q, ground_truth(
            share, "numerical",
            tolerance={"abs": 0.6, "rel": 0.03},
            boxes=boxes,
            rationale=f"{data[sname][i]} / {round(total, 1)} × 100 = {share}%.",
            chart_type=chart_type,
        )
