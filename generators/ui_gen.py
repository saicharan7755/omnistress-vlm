"""
OmniStress-VLM :: generators.ui_gen
====================================================

Generator C — **UIWireframeGenerator**

Synthesizes dark- or light-mode dashboard *wireframes* (no real brand assets)
from primitives: top bar, sidebar nav, KPI cards, form fields, action buttons
and a data table.  Ground truth holds exact sub-pixel bounding boxes for every
rendered element, so localization questions (``IoU ≥ 0.5``) and OCR questions
are both verifiable.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw

from .base import (
    BaseTaskGenerator,
    TaskSample,
    box_entry,
    get_font,
    ground_truth,
    register,
    text_bbox,
)

SS = 2  # supersample

NAV_ITEMS = ["Overview", "Analytics", "Users", "Billing", "Settings",
             "Reports", "Integrations", "Audit Log"]
KPI_LABELS = ["Active Sessions", "Conversion", "Avg. Latency", "Churn",
              "MRR", "Open Tickets", "Deploys / week", "Error budget"]
FIELD_LABELS = ["Workspace name", "Contact email", "Region", "Retention days",
                "Webhook URL", "Alert threshold"]
BUTTON_LABELS = ["Save", "Cancel", "Apply filters", "Export CSV", "Deploy",
                 "Discard", "Invite member", "Run query"]
TABLE_COLS = ["ID", "Customer", "Plan", "Seats", "Status", "MRR", "Renewal"]


@register
class UIWireframeGenerator(BaseTaskGenerator):
    """Synthetic dashboard wireframes with exact element bounding boxes."""

    name = "ui_wireframe"
    domain = "ui"
    title = "UI Wireframe / Layout Understanding"
    tier = 2

    W, H = 1000, 700

    # ------------------------------------------------------------------ #
    def generate(self, seed: Optional[int] = None) -> TaskSample:
        rng, s = self._fresh_rng(seed)
        dark = rng.random() < 0.5
        W, H = self.W * SS, self.H * SS

        if dark:
            bg, panel, line, text_c, accent = (18, 21, 27), (26, 30, 38), \
                (48, 55, 68), (226, 232, 240), (77, 144, 255)
            sub_c = (148, 158, 175)
        else:
            bg, panel, line, text_c, accent = (247, 248, 250), (255, 255, 255), \
                (214, 219, 228), (24, 28, 36), (38, 99, 235)
            sub_c = (108, 117, 132)

        canvas = Image.new("RGB", (W, H), bg)
        d = ImageDraw.Draw(canvas, "RGBA")
        els: List[Dict[str, Any]] = []

        def add(kind, label, box, **kw):
            els.append({"kind": kind, "label": label,
                        "box": [v / SS for v in box], **kw})
            return box

        f_title = get_font(30 * SS, "sans-bold")
        f_nav = get_font(21 * SS, "sans")
        f_kpi_num = get_font(34 * SS, "sans-bold")
        f_kpi_lbl = get_font(17 * SS, "sans")
        f_body = get_font(19 * SS, "sans")
        f_small = get_font(15 * SS, "mono")
        f_btn = get_font(20 * SS, "sans-bold")

        # ---- top bar -------------------------------------------------------
        bar_h = 74 * SS
        d.rectangle([0, 0, W, bar_h], fill=panel)
        d.line([(0, bar_h), (W, bar_h)], fill=line, width=2 * SS)
        title = rng.choice(["Ops Console", "Revenue Grid", "Fleet Monitor",
                            "Data Plane", "Control Room"])
        d.text((28 * SS, 20 * SS), title, font=f_title, fill=text_c)
        add("text", title, [28 * SS, 20 * SS, 28 * SS + d.textlength(title, f_title),
                            20 * SS + 36 * SS], role="title")

        # top-right buttons
        btn_w, btn_h = 132 * SS, 40 * SS
        top_btns = rng.sample(BUTTON_LABELS, 2)
        x = W - 28 * SS - btn_w
        for lbl in reversed(top_btns):
            box = [x, 17 * SS, x + btn_w, 17 * SS + btn_h]
            primary = lbl in ("Save", "Deploy", "Run query")
            d.rounded_rectangle(box, radius=8 * SS,
                                fill=accent if primary else None,
                                outline=None if primary else line,
                                width=2 * SS)
            tw = d.textlength(lbl, f_btn)
            d.text(((box[0] + box[2] - tw) / 2, box[1] + 8 * SS), lbl,
                   font=f_btn, fill=(255, 255, 255) if primary else text_c)
            add("button", lbl, box, zone="top_bar", primary=primary)
            x -= btn_w + 14 * SS

        # ---- sidebar -------------------------------------------------------
        sb_w = 214 * SS
        d.rectangle([0, bar_h, sb_w, H], fill=panel)
        d.line([(sb_w, bar_h), (sb_w, H)], fill=line, width=2 * SS)
        nav = rng.sample(NAV_ITEMS, 5)
        y = bar_h + 26 * SS
        for i, item in enumerate(nav):
            box = [16 * SS, y, sb_w - 16 * SS, y + 44 * SS]
            if i == 0:
                d.rounded_rectangle(box, radius=8 * SS, fill=accent + (60,))
            d.text((30 * SS, y + 9 * SS), item, font=f_nav,
                   fill=accent if i == 0 else text_c)
            add("nav_item", item, box, zone="sidebar", index=i + 1)
            y += 54 * SS

        # ---- main area geometry -------------------------------------------
        mx0 = sb_w + 28 * SS
        my0 = bar_h + 26 * SS
        mx1 = W - 28 * SS

        # KPI cards
        n_kpi = rng.randint(3, 4)
        gap = 18 * SS
        card_w = (mx1 - mx0 - gap * (n_kpi - 1)) / n_kpi
        card_h = 116 * SS
        kpi_labels = rng.sample(KPI_LABELS, n_kpi)
        for i, lbl in enumerate(kpi_labels):
            x0 = mx0 + i * (card_w + gap)
            box = [x0, my0, x0 + card_w, my0 + card_h]
            d.rounded_rectangle(box, radius=12 * SS, fill=panel,
                                outline=line, width=2 * SS)
            num = f"{rng.randint(1, 999)}.{rng.randint(0, 99)}{rng.choice(['%', 'ms', '', 'k'])}"
            d.text((x0 + 18 * SS, my0 + 20 * SS), num, font=f_kpi_num, fill=text_c)
            d.text((x0 + 18 * SS, my0 + 70 * SS), lbl, font=f_kpi_lbl, fill=sub_c)
            add("kpi_card", lbl, box, value=num, zone="main")
            num_box = text_bbox(d, (x0 + 18 * SS, my0 + 20 * SS), num, f_kpi_num)
            add("text", num, num_box, zone="main", role="kpi_value")

        # form fields (right column under KPIs)
        fx0, fy0 = mx1 - 300 * SS, my0 + card_h + 26 * SS
        fields = rng.sample(FIELD_LABELS, 3)
        for i, lbl in enumerate(fields):
            ly = fy0 + i * 78 * SS
            lbl_box = text_bbox(d, (fx0, ly), lbl, f_body)
            d.text((fx0, ly), lbl, font=f_body, fill=sub_c)
            add("label", lbl, lbl_box, zone="form")
            box = [fx0, ly + 26 * SS, mx1, ly + 26 * SS + 44 * SS]
            d.rounded_rectangle(box, radius=8 * SS, fill=panel,
                                outline=line, width=2 * SS)
            placeholder = rng.choice(["", "e.g. acme-prod", "select…",
                                      "https://", "42"])
            if placeholder:
                d.text((fx0 + 14 * SS, box[1] + 10 * SS), placeholder,
                       font=f_body, fill=sub_c)
            add("text_field", lbl, box, placeholder=placeholder, zone="form")

        # ---- data table ----------------------------------------------------
        rows = rng.randint(4, 8)
        cols = TABLE_COLS if rng.random() < 0.5 else TABLE_COLS[:5]
        n_cols = len(cols)
        tbl_x0, tbl_x1 = mx0, mx1 - 320 * SS
        tbl_y0 = fy0
        col_w = (tbl_x1 - tbl_x0) / n_cols
        row_h = 38 * SS
        tbl_h = (rows + 1) * row_h
        tbl_box = [tbl_x0, tbl_y0, tbl_x1, tbl_y0 + tbl_h]
        d.rounded_rectangle(tbl_box, radius=10 * SS, fill=panel,
                            outline=line, width=2 * SS)
        add("table", "data_table", tbl_box, rows=rows, cols=list(cols))

        # header
        d.rectangle([tbl_x0, tbl_y0, tbl_x1, tbl_y0 + row_h], fill=accent + (36,))
        for ci, c in enumerate(cols):
            cx = tbl_x0 + ci * col_w + 12 * SS
            d.text((cx, tbl_y0 + 9 * SS), c, font=f_small, fill=text_c)
            cb = text_bbox(d, (cx, tbl_y0 + 9 * SS), c, f_small)
            add("cell_header", c, cb, row=0, col=ci, zone="table")

        # body rows
        col1_name = cols[1] if n_cols > 1 else cols[0]
        row_values: Dict[str, List[str]] = {c: [] for c in cols}
        for ri in range(1, rows + 1):
            ry = tbl_y0 + ri * row_h
            if ri % 2 == 0:
                d.rectangle([tbl_x0 + 1, ry, tbl_x1 - 1, ry + row_h],
                            fill=(255, 255, 255, 10) if dark else (0, 0, 0, 6))
            d.line([(tbl_x0, ry), (tbl_x1, ry)], fill=line, width=1 * SS)
            for ci, c in enumerate(cols):
                val = self._cell_value(rng, c, ri)
                row_values[c].append(val)
                cx = tbl_x0 + ci * col_w + 12 * SS
                d.text((cx, ry + 9 * SS), val, font=f_small, fill=text_c)
                vb = text_bbox(d, (cx, ry + 9 * SS), val, f_small)
                add("cell", val, vb, row=ri, col=ci, column=c, zone="table")
        for ci in range(1, n_cols):
            vx = tbl_x0 + ci * col_w
            d.line([(vx, tbl_y0), (vx, tbl_y0 + tbl_h)], fill=line, width=1 * SS)

        # ---- primary action button (bottom-right) --------------------------
        primary_lbl = rng.choice([b for b in BUTTON_LABELS
                                  if b in ("Save", "Deploy", "Run query",
                                           "Invite member")])
        pb_w, pb_h = 176 * SS, 48 * SS
        pbox = [mx1 - pb_w, tbl_y0 + tbl_h + 24 * SS, mx1,
                tbl_y0 + tbl_h + 24 * SS + pb_h]
        d.rounded_rectangle(pbox, radius=10 * SS, fill=accent)
        tw = d.textlength(primary_lbl, f_btn)
        d.text(((pbox[0] + pbox[2] - tw) / 2, pbox[1] + 11 * SS), primary_lbl,
               font=f_btn, fill=(255, 255, 255))
        add("button", primary_lbl, pbox, zone="main", primary=True)

        image = canvas.resize((self.W, self.H), Image.LANCZOS)

        question, gt = self._pick_qa(rng, els, rows, cols, row_values,
                                     primary_lbl, nav)
        boxes = [box_entry(e["box"], f"{e['kind']}:{e['label']}",
                           role="target" if e.get("is_target") else "context")
                 for e in els if e["kind"] in
                 ("button", "nav_item", "text_field", "table", "kpi_card")]
        gt["boxes"] = boxes
        gt["elements"] = [{k: v for k, v in e.items() if k != "is_target"}
                          for e in els]

        return TaskSample(
            task_id=self.make_task_id(self.name, s),
            domain=self.domain,
            generator=self.name,
            question=question,
            ground_truth=gt,
            image=image,
            seed=s,
            meta={"rows": rows, "cols": cols, "theme": "dark" if dark else "light",
                  "nav": nav, "primary_button": primary_lbl},
        )

    # ------------------------------------------------------------------ #
    @staticmethod
    def _cell_value(rng: random.Random, col: str, ri: int) -> str:
        if col == "ID":
            return f"#{rng.randint(1000, 9999)}"
        if col == "Customer":
            return rng.choice(["Acme Corp", "Globex", "Initech", "Umbrella",
                               "Hooli", "Stark Ltd", "Wayne Bros",
                               "Cyberdyne", "Soylent", "Vandelay"])
        if col == "Plan":
            return rng.choice(["Free", "Team", "Business", "Enterprise"])
        if col == "Seats":
            return str(rng.randint(1, 250))
        if col == "Status":
            return rng.choice(["Active", "Trial", "Past due", "Paused"])
        if col == "MRR":
            return f"${rng.randint(12, 480) * 100:,}"
        if col == "Renewal":
            return f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        return str(rng.randint(0, 999))

    # ------------------------------------------------------------------ #
    @staticmethod
    def _pick_qa(rng: random.Random, els, rows, cols, row_values,
                 primary_lbl, nav) -> Tuple[str, Dict[str, Any]]:
        def find(kind, label=None, **kw):
            for e in els:
                if e["kind"] != kind:
                    continue
                if label is not None and e["label"] != label:
                    continue
                if all(e.get(k) == v for k, v in kw.items()):
                    return e
            return None

        fam = rng.choice(["localize_button", "count_rows", "nav_label",
                          "field_label", "cell_value", "zone_of_button"])

        if fam == "localize_button":
            e = find("button", primary_lbl, primary=True) or \
                next(x for x in els if x["kind"] == "button")
            e["is_target"] = True
            q = (f"Provide the bounding box [x1, y1, x2, y2] in pixels "
                 f"(origin top-left) of the '{e['label']}' button.")
            return q, ground_truth(
                [round(v, 2) for v in e["box"]], "localization",
                tolerance={"abs": 0.0, "rel": 0.0},
                rationale=f"element registry lookup kind=button "
                          f"label='{e['label']}' → {e['box']}.",
                question_family="ui_localization",
            )

        if fam == "count_rows":
            q = "How many data rows (excluding the header row) are in the table?"
            return q, ground_truth(
                rows, "counting", tolerance={"abs": 0, "rel": 0.0},
                rationale=f"table rendered with {rows} body rows.",
                question_family="table_counting",
            )

        if fam == "nav_label":
            idx = rng.randint(1, len(nav))
            e = find("nav_item", nav[idx - 1])
            if e:
                e["is_target"] = True
            q = (f"What is the label of the {idx}{'st' if idx == 1 else 'nd' if idx == 2 else 'rd' if idx == 3 else 'th'} "
                 f"navigation item in the left sidebar?")
            return q, ground_truth(
                nav[idx - 1], "ocr",
                synonyms=[nav[idx - 1]],
                rationale=f"sidebar nav list = {nav}; index {idx}.",
                question_family="ui_ocr",
            )

        if fam == "field_label":
            labels = [e["label"] for e in els if e["kind"] == "text_field"]
            pick = rng.choice(labels)
            e = find("text_field", pick)
            if e:
                e["is_target"] = True
            q = "What is the label of one of the text input fields shown?"
            return q, ground_truth(
                pick, "ocr", synonyms=[pick],
                rationale=f"text fields present: {labels}.",
                question_family="ui_ocr",
            )

        if fam == "cell_value":
            col = rng.choice([c for c in cols if c != "ID"])
            ri = rng.randrange(len(row_values[col]))
            val = row_values[col][ri]
            e = find("cell", val, row=ri + 1, column=col)
            if e:
                e["is_target"] = True
            q = (f"In the data table, what value appears in the "
                 f"'{col}' column of row {ri + 1} (1-based, excluding the "
                 f"header)?")
            return q, ground_truth(
                val, "ocr", synonyms=[val],
                rationale=f"table[{ri}]['{col}'] = '{val}'.",
                question_family="ui_ocr",
            )

        # zone_of_button
        e = find("button", primary_lbl, primary=True) or \
            next(x for x in els if x["kind"] == "button")
        e["is_target"] = True
        zone = e.get("zone", "main")
        zone_words = {"top_bar": "top bar", "sidebar": "left sidebar",
                      "main": "main content area", "form": "form column"}
        q = (f"Is the '{e['label']}' button located in the top bar, the "
             f"left sidebar, or the main content area?")
        return q, ground_truth(
            zone_words.get(zone, zone), "categorical",
            synonyms=[zone_words.get(zone, zone), zone.replace("_", " ")],
            rationale=f"element zone = '{zone}'.",
            question_family="ui_layout",
        )
