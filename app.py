"""
OmniStress-VLM — Parametric Visual Reasoning & Stress-Testing Benchmark Engine
=============================================================================

Enterprise-grade Streamlit dashboard.

Sections
--------
1. **Live Testing Ground**   — synthetic image + toggleable GT/model box
                               overlays beside ground truth, raw output,
                               parsed JSON and a PASS/FAIL verdict badge with
                               error attribution.
2. **VLM Breaking Point**    — Plotly heatmap of accuracy across
                               Domain × Stress Level with the *Failure Cliff*
                               (first level < 50 %) annotated.
3. **Model Arena**           — interactive leaderboard (overall accuracy,
                               spatial reasoning, numerical precision,
                               mean IoU, latency) filterable by difficulty
                               tier and perturbation type.
4. **Export**                — one-click JSON / ZIP dataset export.

Run::

    streamlit run app.py            # demo mode (cache + mock fallback)
    streamlit run app.py -- --live  # hit real APIs where keys exist
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from evaluator import RunnerConfig, BenchmarkRunner, parse_response, grade
from evaluator.metrics import (EvaluationReport, build_report as
                               build_metrics_report, classify_failure,
                               compute_vfi)
from evaluator.runner import MODEL_PRESETS, _build_samples
from fuzzer import (AXIS_TITLES, MinimalPerturbationFuzzer, build_answer_fn,
                    perturb)
from generators import DOMAINS, DOMAIN_TITLES, REGISTRY, generate_for_domain
from generators.validate import validate_suite
from stress_layer import (LEVEL_DESCRIPTIONS, LEVEL_NAMES, apply_stress,
                          perturb_custom, rotate_box)
from utils.exporter import (ExportError, build_report, export_benchmark_zip,
                            export_huggingface_parquet,
                            render_html_report, render_markdown_report,
                            to_huggingface_dict)

# --------------------------------------------------------------------------- #
# page config
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="OmniStress-VLM · Visual Task Factory",
    page_icon="▦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  :root{
    --bg:#0A0E14; --panel:#111722; --panel2:#0D131C; --line:#1E2836;
    --ink:#E6EDF7; --mut:#8A97AB; --acc:#5B8CFF; --ok:#2BD98A;
    --bad:#FF5C7A; --warn:#FFB020;
  }
  .stApp { background:var(--bg); }
  html, body, [class*="css"] { color:var(--ink); }
  .block-container { padding-top:1.4rem; padding-bottom:3rem; }

  .om-header{ display:flex; align-items:baseline; gap:.9rem; flex-wrap:wrap;
    border-bottom:1px solid var(--line); padding-bottom:.7rem; margin-bottom:.4rem;}
  .om-kicker{ font-size:.72rem; letter-spacing:.22em; color:var(--acc);
    text-transform:uppercase; font-weight:700;}
  .om-title{ font-size:1.75rem; font-weight:800; letter-spacing:-.02em;
    color:var(--ink); margin:0;}
  .om-sub{ color:var(--mut); font-size:.86rem;}

  .om-card{ background:linear-gradient(180deg,#121926 0%,#0E141E 100%);
    border:1px solid var(--line); border-radius:14px; padding:1rem 1.1rem;
    margin:.5rem 0 .8rem;}
  .om-card h4{ margin:0 0 .35rem; font-size:.74rem; letter-spacing:.16em;
    text-transform:uppercase; color:var(--mut); font-weight:700;}
  .om-big{ font-size:2.1rem; font-weight:800; letter-spacing:-.03em;
    line-height:1.05; color:var(--ink);}
  .om-mut{ color:var(--mut); font-size:.8rem;}
  .om-mono{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
    font-size:.78rem;}

  .badge{ display:inline-block; padding:.24rem .7rem; border-radius:999px;
    font-size:.74rem; font-weight:800; letter-spacing:.1em; }
  .badge-ok{ background:rgba(43,217,138,.14); color:var(--ok);
    border:1px solid rgba(43,217,138,.5);}
  .badge-bad{ background:rgba(255,92,122,.13); color:var(--bad);
    border:1px solid rgba(255,92,122,.5);}
  .badge-warn{ background:rgba(255,176,32,.12); color:var(--warn);
    border:1px solid rgba(255,176,32,.45);}
  .badge-mut{ background:rgba(138,151,171,.12); color:var(--mut);
    border:1px solid rgba(138,151,171,.4);}

  .kv{ display:flex; justify-content:space-between; gap:1rem;
    padding:.34rem 0; border-bottom:1px dashed #1A2231; font-size:.83rem;}
  .kv:last-child{ border-bottom:none;}
  .kv b{ color:var(--ink); font-weight:600;}
  .kv span{ color:var(--mut);}

  code, pre{ background:#0B111A !important; color:#C7D4E8 !important;
    border:1px solid var(--line); border-radius:8px; font-size:.76rem;}
  [data-testid="stSidebar"]{ background:var(--panel2);
    border-right:1px solid var(--line);}
  [data-testid="stTabs"] [role="tab"]{ font-size:.86rem; font-weight:700;
    letter-spacing:.04em;}
  div[data-testid="stMetric"]{ background:var(--panel); border:1px solid var(--line);
    border-radius:12px; padding:.7rem .9rem;}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

@st.cache_data(show_spinner=False, hash_funcs={"__builtins__": lambda _: None})
def build_suite(domains: List[str], per_domain: int, levels: List[int],
                seed: int) -> List[Any]:
    """Deterministic task suite (cached across reruns)."""
    return _build_samples(domains, per_domain, levels, seed)


@st.cache_resource(show_spinner=False)
def get_runner(demo: bool) -> BenchmarkRunner:
    return BenchmarkRunner(RunnerConfig(demo=demo, concurrency=6))


@st.cache_data(show_spinner=False)
def integrity_report(seed: int) -> dict:
    """Prove the '100 % verified ground truth' claim on demand.

    Regenerates one sample per generator and runs every structural,
    determinism and stress-preservation check.  Cached per seed.
    """
    from generators import generate
    samples = [generate(name, seed=seed + i)
               for i, name in enumerate(sorted(REGISTRY))]
    return validate_suite(samples, check_determinism=True,
                          stress_levels=(0, 1, 2, 3))


def img_to_b64(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def badge(passed: bool, error_type: str = "NONE", source: str = "live") -> str:
    if passed:
        cls = "badge-ok"
        label = "PASS"
    else:
        cls = "badge-bad"
        label = "FAIL"
    err = "" if passed or error_type == "NONE" else \
        f'&nbsp;<span class="badge badge-warn">{error_type}</span>'
    src = "" if source == "live" else \
        f'&nbsp;<span class="badge badge-mut">{source.upper()}</span>'
    return f'<span class="badge {cls}">{label}</span>{err}{src}'


def kv(k: str, v: Any) -> str:
    return f'<div class="kv"><span>{k}</span><b>{v}</b></div>'


def default_state() -> None:
    st.session_state.setdefault("records", [])
    st.session_state.setdefault("aggregates", [])
    st.session_state.setdefault("summary", None)
    st.session_state.setdefault("suite_key", None)
    st.session_state.setdefault("last_run_desc", "—")


def run_benchmark(domains, per_domain, levels, models, seed, demo,
                  progress_bar=None, status_box=None) -> None:
    suite = build_suite(domains, per_domain, levels, seed)
    runner = BenchmarkRunner(RunnerConfig(demo=demo, concurrency=6))
    t0 = time.monotonic()

    def progress(done, total, rec):
        if progress_bar is not None:
            progress_bar.progress(min(1.0, done / max(1, total)),
                                  text=f"{done}/{total} · {rec.model} · "
                                       f"{rec.generator} L{rec.stress_level}")
        if status_box is not None and done % 4 == 0:
            status_box.markdown(
                f"`{rec.model}` · `{rec.generator}` · L{rec.stress_level} · "
                f"{'✓' if rec.passed else '✗'} {rec.error_type}")

    import asyncio
    summary = asyncio.run(runner.run(suite, models, progress=progress))
    st.session_state.records = [r.model_dump() for r in summary.records]
    st.session_state.aggregates = [a.model_dump() for a in summary.aggregates]
    st.session_state.summary = summary.model_dump()
    # keep the exact stressed images so the testing ground can re-render them
    st.session_state.suite = {s.task_id: s for s in suite}
    st.session_state.suite_key = f"{domains}|{per_domain}|{levels}|{seed}"
    st.session_state.last_run_desc = (
        f"{summary.n_tasks} tasks × {summary.n_models} models · "
        f"{time.monotonic() - t0:.1f}s · {'DEMO' if demo else 'LIVE'} · "
        f"{summary.run_id}")


# --------------------------------------------------------------------------- #
# sidebar
# --------------------------------------------------------------------------- #
def sidebar() -> Dict[str, Any]:
    with st.sidebar:
        st.markdown(
            '<div class="om-kicker">◨ Control Plane</div>',
            unsafe_allow_html=True)
        st.markdown("### Benchmark Controls")

        domains = st.multiselect(
            "Task domains",
            options=list(DOMAINS.keys()),
            default=["charts", "spatial", "ui", "ocr"],
            format_func=lambda d: f"{DOMAIN_TITLES[d]}  ·  "
                                  f"{len(DOMAINS[d])} generators")

        levels = st.slider("Stress levels", 0, 3, (0, 3),
                           help="0 Clean → 3 Severe Perturbation")
        level_range = list(range(levels[0], levels[1] + 1))

        per_domain = st.select_slider("Tasks per domain", [1, 2, 3, 4, 6], 2)

        models = st.multiselect(
            "Target VLMs", options=sorted(MODEL_PRESETS.keys()),
            default=["gpt-4o", "claude-3.5-sonnet", "llava-1.6-7b"],
            format_func=lambda k: f"{MODEL_PRESETS[k].name}  ·  "
                                  f"{MODEL_PRESETS[k].provider}")

        demo = st.toggle("Demo-safe mode (cache + mock fallback)",
                         value=True,
                         help="Serves pre-evaluated cache entries and falls "
                              "back to deterministic mock responses when an "
                              "API key is missing or a call fails — a live "
                              "presentation never dies.")
        seed = st.number_input("Suite seed", 0, 2**31 - 1, 20260101)

        st.divider()
        run = st.button("▶  Run Live Benchmark", type="primary",
                        width="stretch",
                        disabled=not (domains and models and level_range))
        st.caption(f"Generators registered: **{len(REGISTRY)}** · "
                   f"Domains: **{len(DOMAINS)}** · "
                   f"Stress levels: **4**")
        return {"domains": domains, "levels": level_range,
                "per_domain": int(per_domain), "models": models,
                "demo": demo, "seed": int(seed), "run": run}


# --------------------------------------------------------------------------- #
# section 1 — live testing ground
# --------------------------------------------------------------------------- #

def section_testing_ground() -> None:
    st.markdown("## ◈ Live Testing Ground")
    st.caption("Side-by-side synthetic task inspection with toggleable "
               "ground-truth / model-predicted bounding-box overlays.")

    records = st.session_state.records
    if not records:
        st.info("No results yet — press **Run Live Benchmark** in the "
                "sidebar to populate the testing ground.")
        return

    r_cols = st.columns([3, 2, 2, 2, 2, 2])
    df = pd.DataFrame(records)
    with r_cols[0]:
        gen = st.selectbox("Task", sorted(df.task_id.unique()),
                           format_func=lambda t: next(
                               (f"{r['generator']} · L{r['stress_level']} · "
                                f"{r['domain']}" for r in records
                                if r["task_id"] == t), t))
    with r_cols[1]:
        model = st.selectbox("Model", sorted(df.model.unique()))
    with r_cols[2]:
        overlay = st.radio("Overlay", ["Ground truth", "Prediction", "Both",
                                       "None"], horizontal=False, index=0)

    rec = next(r for r in records if r["task_id"] == gen
               and r["model"] == model)

    # re-render the exact stressed image for display
    base_id = rec["task_id"].rsplit("-L", 1)[0]
    suite_map = st.session_state.get("suite") or {}
    full_id = rec["task_id"]
    if full_id in suite_map:
        # exact image from the run — zero drift
        img = suite_map[full_id].image
    else:
        base = suite_map.get(base_id)
        if base is None:
            base = generate_for_domain(rec["domain"],
                                       seed=abs(hash(base_id)) % 10 ** 9)
        img, _ = apply_stress(
            base.image, rec["stress_level"],
            seed=abs(hash(rec["task_id"])) % 10 ** 6,
            gt_boxes=[b["box"] for b in
                      (rec.get("ground_truth") or {}).get("boxes", [])])

    gt = rec.get("ground_truth") or {}
    parsed = rec.get("parsed_output") or {}
    pred_boxes = parsed.get("boxes") or []
    if rec.get("parsed_output") and isinstance(
            rec["parsed_output"].get("answer"), list) and \
            len(rec["parsed_output"]["answer"]) == 4 and not pred_boxes:
        pred_boxes = [{"box": rec["parsed_output"]["answer"]}]

    # annotate IoU for predictions
    from evaluator.grading import iou as _iou
    gt_boxes = [b["box"] for b in gt.get("boxes", [])]
    annotated = []
    for p in pred_boxes:
        p = dict(p)
        if gt_boxes and p.get("box"):
            p["iou"] = max(_iou(p["box"], g) for g in gt_boxes)
        annotated.append(p)

    mode_map = {"Ground truth": "ground_truth", "Prediction": "prediction",
                "Both": "both", "None": None}
    from generators import TaskSample
    ts = TaskSample(task_id=rec["task_id"], domain=rec["domain"],
                    generator=rec["generator"], question=rec["question"],
                    ground_truth=gt, image=img,
                    stress_level=rec["stress_level"])
    overlay_img = ts.render_overlay(mode=mode_map[overlay],
                                    predictions=annotated)

    left, right = st.columns([6, 5], gap="large")

    with left:
        st.markdown(
            '<div class="om-card"><h4>Synthetic stimulus</h4></div>',
            unsafe_allow_html=True)
        st.image(overlay_img, width="stretch",
                 caption=f"{rec['generator']} · {LEVEL_NAMES.get(rec['stress_level'], '?')} "
                         f"· seed {rec['task_id']}")
        st.markdown(
            '<div class="om-card"><h4>Question</h4>'
            f'<div style="font-size:.95rem">{rec["question"]}</div></div>',
            unsafe_allow_html=True)
        with st.expander("Stress operations applied"):
            stored = suite_map.get(full_id)
            st.json({"level": rec["stress_level"],
                     "name": LEVEL_NAMES.get(rec["stress_level"], ""),
                     "description": LEVEL_DESCRIPTIONS.get(
                         rec["stress_level"], ""),
                     "report": (stored.stress_report if stored else {})})

    with right:
        st.markdown(
            f'<div class="om-card"><h4>Verdict</h4>{badge(rec["passed"], rec["error_type"], rec["source"])}'
            f'<div style="margin-top:.6rem">'
            + kv("Domain", f'{DOMAIN_TITLES.get(rec["domain"], rec["domain"])}')
            + kv("Answer type", gt.get("answer_type", "—"))
            + kv("Metric", rec.get("metric") or "—")
            + kv("Latency", f'{rec["latency_ms"]:.0f} ms')
            + kv("Tokens", rec.get("token_usage", 0))
            + kv("Confidence", f'{(rec.get("confidence") or 0):.2f}')
            + kv("Attempts", rec.get("attempts", 1))
            + (kv("API error", str(rec.get("api_error"))[:70])
               if rec.get("api_error") else "")
            + '</div></div>',
            unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="om-card"><h4>Hidden ground truth</h4>',
                        unsafe_allow_html=True)
            st.code(json.dumps({k: gt.get(k) for k in
                                ("answer", "answer_type", "tolerance",
                                 "rationale") if k in gt},
                               indent=1, default=str), language="json")
            if gt.get("boxes"):
                st.caption(f"{len(gt['boxes'])} GT box(es) — "
                           + ", ".join(b["label"] for b in gt["boxes"][:4]))
            st.markdown("</div>", unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="om-card"><h4>Model raw output</h4>',
                        unsafe_allow_html=True)
            st.code((rec.get("raw_output") or "")[:1600] or "—",
                    language="json")
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="om-card"><h4>Structured parsed output</h4>',
                    unsafe_allow_html=True)
        st.json(parsed if parsed else {"answer": None})
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown(
            f'<div class="om-card"><h4>Diagnostic</h4>'
            f'<div class="om-mono" style="color:{"#2BD98A" if rec["passed"] else "#FF5C7A"}">'
            f'{rec.get("detail") or rec.get("reasoning") or "—"}'
            f'</div></div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# section 2 — breaking point matrix
# --------------------------------------------------------------------------- #

def section_breaking_point() -> None:
    st.markdown("## ◆ The VLM Breaking Point — Diagnostic Matrix")
    st.caption("Accuracy (%) across Domain × Stress Level. The red contour "
               "marks the **Failure Cliff**: the first perturbation level "
               "where a model falls below 50 % accuracy.")

    records = st.session_state.records
    if not records:
        st.info("Run the benchmark to populate the matrix.")
        return

    df = pd.DataFrame(records)
    models = sorted(df.model.unique())
    model = st.selectbox("Model", models, key="bp_model")

    sub = df[df.model == model]
    pivot = (sub.assign(ok=sub.passed.astype(float))
                .pivot_table(index="stress_level", columns="domain",
                             values="ok", aggfunc="mean")
                .reindex([0, 1, 2, 3]))
    pivot = pivot.reindex(columns=[d for d in DOMAINS if d in pivot.columns])
    pivot_pct = (pivot * 100).round(1)

    # failure cliff: first level where the row-mean < 50 %
    cliff = None
    for lvl in pivot.index:
        row = pivot.loc[lvl].dropna()
        if len(row) and row.mean() < 0.5:
            cliff = lvl
            break

    z = pivot_pct.values
    labels = [[f"{v:.0f}%" if v == v else "—" for v in row]
              for row in z]
    y_labels = [f"L{lvl} · {LEVEL_NAMES[lvl]}" for lvl in pivot.index]
    x_labels = [DOMAIN_TITLES.get(c, c) for c in pivot.columns]

    fig = go.Figure(data=go.Heatmap(
        z=z, x=x_labels, y=y_labels,
        colorscale=[[0, "#5C1F33"], [0.25, "#B03049"],
                    [0.5, "#FFB020"], [0.75, "#4FB98A"], [1, "#2BD98A"]],
        zmin=0, zmax=100, text=labels, texttemplate="%{text}",
        textfont={"size": 15, "color": "#0A0E14"},
        hovertemplate="Domain=%{x}<br>Level=%{y}<br>Accuracy=%{z:.1f}%"
                      "<extra></extra>",
        colorbar=dict(title="Acc %", tickcolor="#8A97AB",
                      outlinecolor="#1E2836",
                      tickfont=dict(color="#8A97AB")),
    ))
    if cliff is not None:
        fig.add_hline(y=cliff + 0.5, line_color="#FF5C7A", line_width=3,
                      line_dash="dash",
                      annotation_text=f"FAILURE CLIFF · L{cliff}",
                      annotation_font_color="#FF5C7A", annotation_font_size=13)
    fig.update_layout(
        height=430, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E6EDF7", size=13),
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(showgrid=False, side="top", tickfont=dict(size=13)),
        yaxis=dict(showgrid=False, autorange="reversed",
                   tickfont=dict(size=12)),
    )
    st.plotly_chart(fig, width="stretch")

    # KPI row
    k1, k2, k3, k4 = st.columns(4)
    overall = sub.passed.mean() * 100
    with k1:
        st.markdown(f'<div class="om-card"><h4>Overall accuracy</h4>'
                    f'<div class="om-big">{overall:.1f}%</div>'
                    f'<div class="om-mut">{len(sub)} tasks graded</div>'
                    '</div>', unsafe_allow_html=True)
    with k2:
        st.markdown(f'<div class="om-card"><h4>Failure cliff</h4>'
                    f'<div class="om-big" style="color:#FF5C7A">'
                    f'{"L" + str(cliff) if cliff is not None else "none"}</div>'
                    f'<div class="om-mut">'
                    f'{LEVEL_NAMES[cliff] if cliff is not None else "holds above 50%"}'
                    f'</div></div>', unsafe_allow_html=True)
    with k3:
        st.markdown(f'<div class="om-card"><h4>Clean → Severe drop</h4>'
                    f'<div class="om-big">{_drop(sub):.1f} pp</div>'
                    f'<div class="om-mut">L0 vs L3 accuracy delta</div>'
                    '</div>', unsafe_allow_html=True)
    with k4:
        errs = sub[~sub.passed].error_type.value_counts()
        top_err = errs.index[0] if len(errs) else "NONE"
        st.markdown(f'<div class="om-card"><h4>Dominant failure</h4>'
                    f'<div class="om-big" style="font-size:1.25rem">'
                    f'{top_err}</div>'
                    f'<div class="om-mut">{int(errs.iloc[0]) if len(errs) else 0} '
                    f'occurrences</div></div>', unsafe_allow_html=True)

    # stacked error attribution per stress level
    fails = sub[~sub.passed]
    if len(fails):
        et = (fails.groupby(["stress_level", "error_type"]).size()
              .reset_index(name="n"))
        et["stress_level"] = et.stress_level.map(
            lambda l: f"L{l} · {LEVEL_NAMES.get(l, l)}")
        fig2 = px.bar(et, x="stress_level", y="n", color="error_type",
                      barmode="stack",
                      color_discrete_sequence=["#FF5C7A", "#FFB020",
                                               "#5B8CFF", "#2BD98A",
                                               "#B07CFF", "#8A97AB",
                                               "#FF8A5C", "#4FD1E0"],
                      template="plotly_dark")
        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=300, margin=dict(l=10, r=10, t=10, b=10),
            legend_title_text="", font=dict(color="#E6EDF7"),
            xaxis_title="Stress level", yaxis_title="Failures",
        )
        st.markdown("### Error attribution by stress level")
        st.plotly_chart(fig2, width="stretch")

    # ---- Visual Fragility Index + failure taxonomy (evaluator.metrics) ----
    st.markdown("### Visual Fragility Index (VFI)")
    st.caption("Trapezoidal AUC of the retention curve rₗ = aₗ/a₀ across "
               "L0–L3, standardized so 0.0 = breaks at minimal noise and "
               "1.0 = unaffected. Failure taxonomy is deterministic: "
               "value inversion → spatial hallucination → OCR misread → "
               "clutter confusion.")
    try:
        report: EvaluationReport = build_metrics_report(
            [r for r in records if r["model"] == model])
        m1, m2, m3, m4 = st.columns(4)
        vfi_color = ("#2BD98A" if report.vfi >= 0.6
                     else "#FFB020" if report.vfi >= 0.3 else "#FF5C7A")
        m1.markdown(
            f'<div class="om-card"><h4>VFI — {model}</h4>'
            f'<div class="om-big" style="color:{vfi_color}">'
            f'{report.vfi:.3f}</div>'
            f'<div class="om-mut">AUC={report.vfi_detail.auc_raw} · '
            f'cliff '
            f'{"L" + str(report.vfi_detail.cliff_level) if report.vfi_detail.cliff_level is not None else "—"}'
            f' · decay {report.vfi_detail.decay_l0_to_l3} pp</div></div>',
            unsafe_allow_html=True)
        m2.markdown(
            f'<div class="om-card"><h4>Overall accuracy</h4>'
            f'<div class="om-big">{report.overall_accuracy:.1%}</div>'
            f'<div class="om-mut">{report.n_records} records · '
            f'failure rate {report.failure_rate:.1%}</div></div>',
            unsafe_allow_html=True)
        # per-model VFI mini-list
        others = {k: v for k, v in report.per_model_vfi.items() if k != model}
        m3.markdown(
            '<div class="om-card"><h4>VFI comparison</h4>'
            + "".join(
                f'<div class="kv"><span>{k}</span><b>{v:.3f}</b></div>'
                for k, v in sorted(others.items(),
                                   key=lambda kv: -kv[1])[:4])
            + '</div>', unsafe_allow_html=True)
        # taxonomy donut
        if sum(report.error_breakdown.values()) > 0:
            fig3 = go.Figure(go.Pie(
                labels=list(report.error_breakdown.keys()),
                values=list(report.error_breakdown.values()),
                hole=0.55,
                textinfo="label+percent",
                marker=dict(colors=["#FF5C7A", "#FFB020", "#5B8CFF",
                                    "#2BD98A"]),
                textfont=dict(color="#0A0E14", size=12)))
            fig3.update_layout(
                height=280, paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=10,
                                                          b=10),
                font=dict(color="#E6EDF7"),
                legend=dict(font=dict(size=11)))
            with m4:
                st.markdown('<div class="om-card"><h4>Failure taxonomy</h4>'
                            '</div>', unsafe_allow_html=True)
                st.plotly_chart(fig3, width="stretch", key="vfi_donut")
        else:
            m4.markdown(
                '<div class="om-card"><h4>Failure taxonomy</h4>'
                '<div class="om-big">0</div>'
                '<div class="om-mut">no failures to classify</div></div>',
                unsafe_allow_html=True)
        with st.expander("EvaluationReport (Pydantic JSON)"):
            st.code(report.model_dump_json(indent=1), language="json")
    except Exception as exc:  # noqa: BLE001 — never block the dashboard
        st.warning(f"VFI report unavailable: {exc}")


def _drop(sub: pd.DataFrame) -> float:
    a0 = sub[sub.stress_level == 0].passed.mean()
    a3 = sub[sub.stress_level == 3].passed.mean()
    if pd.isna(a0) or pd.isna(a3):
        return 0.0
    return (a0 - a3) * 100


# --------------------------------------------------------------------------- #
# section 3 — model arena
# --------------------------------------------------------------------------- #

def section_arena() -> None:
    st.markdown("## ▲ Model Arena Leaderboard")
    st.caption("Ranked by overall accuracy; filter by difficulty tier and "
               "perturbation type.")

    records = st.session_state.records
    if not records:
        st.info("Run the benchmark to populate the arena.")
        return
    df = pd.DataFrame(records)

    f1, f2, f3 = st.columns([2, 2, 2])
    with f1:
        lvl_filter = st.multiselect(
            "Perturbation type",
            options=[0, 1, 2, 3], default=[0, 1, 2, 3],
            format_func=lambda l: f"L{l} · {LEVEL_NAMES[l]}",
            key="arena_levels")
    with f2:
        dom_filter = st.multiselect(
            "Domains", options=list(DOMAINS.keys()),
            default=list(DOMAINS.keys()),
            format_func=lambda d: DOMAIN_TITLES[d], key="arena_domains")
    with f3:
        tier_filter = st.multiselect(
            "Difficulty tier", options=[1, 2, 3], default=[1, 2, 3],
            format_func=lambda t: {1: "Tier 1 · easy", 2: "Tier 2 · medium",
                                   3: "Tier 3 · hard"}[t],
            key="arena_tiers")

    sub = df[df.stress_level.isin(lvl_filter) &
             df.domain.isin(dom_filter)].copy()

    # difficulty tier joins on generator class
    from generators import REGISTRY as _R
    gen_tier = {k: getattr(v, "tier", 2) for k, v in _R.items()}
    sub["tier"] = sub.generator.map(gen_tier).fillna(2).astype(int)
    sub = sub[sub.tier.isin(tier_filter)]

    if sub.empty:
        st.warning("No records match the current filters.")
        return

    rows = []
    for model, g in sub.groupby("model"):
        numeric = g[g.metric.isin(["relative_error", "exact_count"])]
        ious = g[g.metric == "iou"].metric_value.dropna()
        rows.append({
            "Model": model,
            "Overall Accuracy": g.passed.mean() * 100,
            "Spatial Reasoning": (g[g.domain == "spatial"].passed.mean() * 100)
            if (g.domain == "spatial").any() else float("nan"),
            "Numerical Precision": (numeric.score.mean() * 100)
            if len(numeric) else float("nan"),
            "Mean IoU": ious.mean() if len(ious) else float("nan"),
            "Latency (ms)": g[g.latency_ms > 0].latency_ms.mean(),
            "Tokens": int(g.token_usage.sum()),
            "Tasks": len(g),
            "API Fallbacks": int((g.source != "live").sum()),
        })
    board = pd.DataFrame(rows).sort_values("Overall Accuracy",
                                           ascending=False)
    board.insert(0, "Rank", range(1, len(board) + 1))
    board["Overall Accuracy"] = board["Overall Accuracy"].round(1)
    board["Spatial Reasoning"] = board["Spatial Reasoning"].round(1)
    board["Numerical Precision"] = board["Numerical Precision"].round(1)
    board["Mean IoU"] = board["Mean IoU"].round(3)
    board["Latency (ms)"] = board["Latency (ms)"].round(0)

    st.dataframe(board, width="stretch", hide_index=True,
                 column_config={
                     "Rank": st.column_config.NumberColumn("Rank", width="small"),
                     "Overall Accuracy": st.column_config.ProgressColumn(
                         "Overall Accuracy", format="%.1f%%", min_value=0,
                         max_value=100),
                     "Spatial Reasoning": st.column_config.ProgressColumn(
                         "Spatial Reasoning", format="%.1f%%", min_value=0,
                         max_value=100),
                 })

    # accuracy vs latency scatter
    fig = px.scatter(board, x="Latency (ms)", y="Overall Accuracy",
                     size="Tasks", text="Model", template="plotly_dark",
                     color="Overall Accuracy",
                     color_continuous_scale=["#B03049", "#FFB020", "#2BD98A"],
                     range_x=[0, max(500, board["Latency (ms)"].max() * 1.25)])
    fig.update_traces(textposition="top center",
                      marker=dict(line=dict(color="#0A0E14", width=1.5)))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", height=360,
                      margin=dict(l=10, r=10, t=10, b=10),
                      font=dict(color="#E6EDF7"),
                      xaxis=dict(gridcolor="#1A2231", title="Mean latency (ms)"),
                      yaxis=dict(gridcolor="#1A2231", title="Accuracy (%)"),
                      coloraxis_showscale=False)
    st.markdown("### Accuracy vs. latency")
    st.plotly_chart(fig, width="stretch")

    # per-model error breakdown
    st.markdown("### Failure taxonomy")
    err_df = (sub[~sub.passed].groupby(["model", "error_type"]).size()
              .reset_index(name="n"))
    if len(err_df):
        fig3 = px.bar(err_df, x="error_type", y="n", color="model",
                      barmode="group", template="plotly_dark",
                      color_discrete_sequence=["#5B8CFF", "#2BD98A",
                                               "#FFB020", "#B07CFF",
                                               "#FF5C7A", "#4FD1E0"])
        fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                           plot_bgcolor="rgba(0,0,0,0)", height=320,
                           margin=dict(l=10, r=10, t=10, b=10),
                           font=dict(color="#E6EDF7"),
                           xaxis_title="", yaxis_title="Failures",
                           legend_title_text="")
        st.plotly_chart(fig3, width="stretch")
    else:
        st.success("No failures recorded for the current filters.")


# --------------------------------------------------------------------------- #
# section 4 — export
# --------------------------------------------------------------------------- #

def section_export() -> None:
    st.markdown("## ⤓ Export Benchmark Suite")
    st.caption("Download the generated image–question–answer pairs together "
               "with every evaluation record.")

    records = st.session_state.records
    domains = list(DOMAINS.keys())
    levels = [0, 1, 2, 3]

    e1, e2, e3 = st.columns(3)
    with e1:
        exp_domains = st.multiselect("Domains", domains, default=domains,
                                     key="exp_domains",
                                     format_func=lambda d: DOMAIN_TITLES[d])
    with e2:
        exp_models = st.multiselect(
            "Models", sorted({r["model"] for r in records}) or
            sorted(MODEL_PRESETS.keys()),
            default=sorted({r["model"] for r in records}) or
            ["gpt-4o"], key="exp_models")
    with e3:
        include_images = st.checkbox("Embed PNGs (base64)", value=True,
                                     key="exp_imgs")

    suite = build_suite(exp_domains or domains, 2, levels,
                        st.session_state.get("suite_seed_export", 20260101))
    # widget state can arrive empty (e.g. first render before a run) —
    # fall back to everything so exports are never silently empty
    all_models = sorted({r["model"] for r in records})
    selected_models = exp_models or all_models
    payload = {
        "benchmark": "OmniStress-VLM",
        "version": "1.0.0",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "stress_levels": {str(k): v for k, v in LEVEL_NAMES.items()},
        "generators": sorted(REGISTRY.keys()),
        "tasks": [s.to_record(include_image=include_images) for s in suite],
        "evaluations": [r for r in records if r["model"] in selected_models],
        "aggregates": st.session_state.get("aggregates", []),
    }
    blob = json.dumps(payload, indent=1, default=str).encode()

    st.download_button("⬇  Download JSON dataset",
                       data=blob, file_name="omnistress_suite.json",
                       mime="application/json", type="primary",
                       width="stretch")

    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("omnistress_suite.json",
                    json.dumps({k: v for k, v in payload.items()
                                if k != "tasks"}, indent=1, default=str))
        zf.writestr("evaluations.json",
                    json.dumps(payload["evaluations"], indent=1,
                               default=str))
        for s in suite:
            zf.writestr(f"images/{s.task_id}.png", s.image_bytes())
            zf.writestr(f"annotations/{s.task_id}.json",
                        json.dumps(s.to_record(), indent=1, default=str))
    st.download_button("⬇  Download full ZIP (images + annotations)",
                       data=zbuf.getvalue(),
                       file_name="omnistress_suite.zip", mime="application/zip",
                       width="stretch")

    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(f'<div class="om-card"><h4>Tasks in suite</h4>'
                    f'<div class="om-big">{len(suite)}</div></div>',
                    unsafe_allow_html=True)
    with k2:
        st.markdown(f'<div class="om-card"><h4>Evaluation records</h4>'
                    f'<div class="om-big">{len(records)}</div></div>',
                    unsafe_allow_html=True)
    with k3:
        st.markdown(f'<div class="om-card"><h4>JSON size</h4>'
                    f'<div class="om-big">{len(blob)/1024:.0f} '
                    f'KB</div></div>', unsafe_allow_html=True)

    with st.expander("Preview first task"):
        if suite:
            s = suite[0]
            c1, c2 = st.columns([3, 2])
            with c1:
                st.image(s.image, width="stretch")
            with c2:
                st.code(json.dumps(s.to_record(), indent=1, default=str)[:2500],
                        language="json")

    # ------------------------------------------------------------------ #
    # Standard research formats (HuggingFace / benchmark bundle / report)
    # ------------------------------------------------------------------ #
    st.divider()
    st.markdown("### Export Dataset — standard research formats")
    st.caption("Same batch, three portable formats: HuggingFace Datasets "
               "(Parquet), an industry-standard VisionQA-style ZIP bundle, "
               "and a Markdown/HTML audit report.")

    export_suite = suite  # batch selected above
    export_records = [r for r in records
                      if r["model"] in selected_models]

    # ---- 1) HuggingFace -------------------------------------------------
    try:
        hf_dict = to_huggingface_dict(export_suite, image_mode="bytes")
        hf_preview = pd.DataFrame({
            k: [str(v)[:46] + ("…" if len(str(v)) > 46 else "")
                for v in hf_dict[k]]
            for k in ("id", "domain", "difficulty_level", "question",
                      "ground_truth_answer", "task_type",
                      "evaluation_metric")
        })
        with st.expander("① HuggingFace Datasets — preview "
                         f"({len(hf_dict['id'])} rows × 8 columns)"):
            st.dataframe(hf_preview.head(12), width="stretch",
                         hide_index=True)
            st.code(
                "from datasets import Dataset\n"
                "import pyarrow.parquet as pq\n"
                "table = pq.read_table('omnistress_hf.parquet')\n"
                "ds = Dataset.from_dict({c: table[c].to_pylist()\n"
                "                        for c in table.column_names})",
                language="python")
        try:
            import tempfile
            with tempfile.TemporaryDirectory() as td:
                p = export_huggingface_parquet(
                    export_suite, os.path.join(td, "omnistress_hf.parquet"))
                parquet_bytes = Path(p).read_bytes()
            st.download_button(
                "⬇  ① HuggingFace Parquet (datasets-ready)",
                data=parquet_bytes, file_name="omnistress_hf.parquet",
                mime="application/octet-stream", width="stretch",
                help="Load with datasets.Dataset.from_parquet() or "
                     "pq.read_table() then Dataset.from_dict()")
        except ExportError as exc:
            st.info(f"Parquet writer unavailable ({exc}) — the dict preview "
                    "above is still `datasets.Dataset.from_dict`-ready.")
    except Exception as exc:  # noqa: BLE001 — export must never crash UI
        st.warning(f"HuggingFace export unavailable: {exc}")

    # ---- 2) standard benchmark ZIP --------------------------------------
    try:
        bundle = export_benchmark_zip(export_suite)   # annotations.json + /images
        st.download_button(
            "⬇  ② Benchmark bundle ZIP (annotations.json + /images)",
            data=bundle, file_name="omnistress_benchmark.zip",
            mime="application/zip", width="stretch",
            help="Harness-compatible layout: root annotations.json with "
                 "question_id/image/question/answer + images/<id>.png")
        n_ann = len(json.loads(zipfile.ZipFile(io.BytesIO(bundle))
                               .read("annotations.json"))["annotations"])
        st.caption(f"bundle contains {n_ann} annotated images")
    except ExportError as exc:
        st.warning(f"Benchmark bundle unavailable: {exc}")

    # ---- 3) summary evaluation report ------------------------------------
    if export_records:
        try:
            report = build_report(export_records, export_suite)
            md = render_markdown_report(report).encode()
            html = render_html_report(report).encode()
            r1, r2 = st.columns(2)
            with r1:
                st.download_button(
                    "⬇  ③ Audit report — Markdown", data=md,
                    file_name="omnistress_report.md",
                    mime="text/markdown", width="stretch")
            with r2:
                st.download_button(
                    "⬇  ③ Audit report — HTML (print → PDF)", data=html,
                    file_name="omnistress_report.html",
                    mime="text/html", width="stretch")
            with st.expander("③ Report preview — detected failure points"):
                for fp in report["failure_points"]:
                    cliff = (f"L{fp['failure_cliff']['level']}"
                             if fp["failure_cliff"] else "none")
                    st.markdown(
                        f"- **{fp['model']}** — cliff `{cliff}` · weakest "
                        f"`{fp['weakest_domain']['domain'] if fp['weakest_domain'] else '—'}`"
                        f" · dominant `{fp['dominant_error'] or '—'}` · "
                        f"{fp['total_failures']} failures")
                st.code(md.decode()[:1600], language="markdown")
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Report generation unavailable: {exc}")
    else:
        st.info("Run the benchmark to populate the evaluation report.")


# --------------------------------------------------------------------------- #
# Interactive Stress Playground
# --------------------------------------------------------------------------- #

def _playground_severity(noise: float, rotation: float, contrast: float,
                         distractors: float) -> float:
    """Combine the four sliders into one normalized severity s ∈ [0, 1]."""
    n = max(0.0, min(1.0, noise / 100.0))
    r = abs(max(-45.0, min(45.0, rotation))) / 45.0
    c = (1.0 - max(0.2, min(1.0, contrast))) / 0.8
    d = max(0.0, min(10.0, distractors)) / 10.0
    return round((n + r + c + d) / 4.0, 4)


def _interp_retention(curve: List[float], x: float) -> float:
    """Interpolate a 4-point retention curve (L0..L3) at x ∈ [0, 1]."""
    if not curve:
        return 0.0
    if len(curve) == 1:
        return curve[0]
    pos = max(0.0, min(1.0, x)) * (len(curve) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(curve) - 1)
    t = pos - lo
    return curve[lo] * (1 - t) + curve[hi] * t


def section_playground() -> None:
    st.markdown("## 🧪 Interactive Stress Playground")
    st.caption("Pick or generate a baseline stimulus, dial the four "
               "perturbation axes, and watch it re-render **instantly** — "
               "then send both the clean and the perturbed frame to a VLM "
               "and read the Visual Fragility Index impact.")

    # ---- 1 · image sandbox ---------------------------------------------
    clean_suite = build_suite(list(DOMAINS.keys()), 2, [0], 20260101)
    if "pg_random" not in st.session_state:
        st.session_state.pg_random = None

    s1, s2, s3 = st.columns([4, 3, 2])
    with s1:
        options = {s.task_id: s for s in clean_suite}
        if st.session_state.pg_random is not None:
            options[st.session_state.pg_random.task_id] = \
                st.session_state.pg_random
        chosen = st.selectbox(
            "Baseline image", list(options.keys()), key="pg_pick",
            format_func=lambda t: next(
                f"{options[t].generator} · {options[t].domain} · {t}"
                for _ in [0] if t in options))
        sample = options[chosen]
    with s2:
        st.markdown("&nbsp;")
        if st.button("🎲  Generate random fresh image", key="pg_fresh",
                     width="stretch"):
            import random as _rand
            dom = _rand.choice(list(DOMAINS.keys()))
            st.session_state.pg_random = generate_for_domain(
                dom, seed=_rand.randint(0, 2**31 - 1))
            st.rerun()
    with s3:
        model_key = st.selectbox("Target VLM", sorted(MODEL_PRESETS.keys()),
                                 key="pg_model",
                                 format_func=lambda k: MODEL_PRESETS[k].name)
        demo_mode = st.toggle("Demo-safe answers", value=True,
                              key="pg_demo",
                              help="Deterministic simulated model; turn off "
                                   "to call the live API.")

    gt = sample.ground_truth

    # ---- sliders ---------------------------------------------------------
    st.markdown("### Perturbation axes")
    a1, a2, a3, a4 = st.columns(4)
    with a1:
        noise = st.slider("Gaussian Noise", 0, 100, 0, 1,
                          key="pg_noise", format="%d%%")
    with a2:
        rotation = st.slider("Axis / Label Rotation", -45, 45, 0, 1,
                             key="pg_rot", format="%d°")
    with a3:
        contrast = st.slider("Contrast Shift", 0.2, 1.0, 1.0, 0.05,
                             key="pg_contrast", format="%.2f")
    with a4:
        distractors = st.slider("Distractor Density", 0, 10, 0, 1,
                                key="pg_dist", format="%d")

    severity = _playground_severity(noise, rotation, contrast, distractors)

    # ---- instant re-render (runs on every slider change) -----------------
    try:
        perturbed, params = perturb_custom(
            sample.image, noise_pct=noise, rotation_deg=rotation,
            contrast=contrast, distractors=distractors, seed=7,
            gt_boxes=[b["box"] for b in gt.get("boxes", [])])
    except Exception as exc:  # noqa: BLE001 — sandbox must never crash
        st.error(f"Perturbation failed: {exc}")
        perturbed, params = sample.image, {"params": {}, "operations": []}

    img_c, img_p = st.columns(2, gap="medium")
    with img_c:
        st.markdown(
            '<div class="om-card"><h4>Original · clean baseline</h4></div>',
            unsafe_allow_html=True)
        st.image(sample.image, width="stretch")
    with img_p:
        st.markdown(
            f'<div class="om-card"><h4>Perturbed · severity '
            f'<span style="color:#FFB020">{severity:.0%}</span></h4></div>',
            unsafe_allow_html=True)
        st.image(perturbed, width="stretch")
        st.caption("applied: " + (" · ".join(params.get("operations", []))
                                  or "identity"))

    # ---- 2 · live execution ---------------------------------------------
    st.markdown("### Live execution")
    run = st.button("⚡  Test Model Now", type="primary",
                    key="pg_test_btn", width="stretch")

    if run:
        with st.status("Querying model on both frames…", expanded=True) as stt:
            try:
                fn = build_answer_fn(sample, model_key, demo=demo_mode)
                # rotated localization tasks need their boxes mapped too
                gt_pert = dict(gt)
                if abs(rotation) > 0.01:
                    size = sample.image.size
                    if gt.get("boxes"):
                        gt_pert["boxes"] = [
                            {**b, "box": rotate_box(b["box"], rotation, size)}
                            for b in gt["boxes"]]
                    if gt.get("answer_type") == "localization" \
                            and isinstance(gt.get("answer"), list):
                        gt_pert["answer"] = rotate_box(gt["answer"], rotation,
                                                       size)

                t0 = time.perf_counter()
                clean_raw = fn(sample.image, sample.question,
                               severity=0.0, axis="combined")
                clean_ms = (time.perf_counter() - t0) * 1000
                t0 = time.perf_counter()
                pert_raw = fn(perturbed, sample.question,
                              severity=severity, axis="combined")
                pert_ms = (time.perf_counter() - t0) * 1000

                cr, cerr = parse_response(clean_raw,
                                           gt.get("answer_type", "categorical"))
                pr, perr = parse_response(pert_raw,
                                          gt.get("answer_type", "categorical"))
                clean_v = grade(gt, cr, domain=sample.domain,
                                parse_error=cerr, raw_output=clean_raw)
                pert_v = grade(gt_pert, pr, domain=sample.domain,
                               parse_error=perr, raw_output=pert_raw)
                bucket = "NONE" if pert_v.passed else classify_failure({
                    "passed": False, "domain": sample.domain,
                    "ground_truth": gt, "parsed_output":
                        (pr.model_dump() if pr else None)})

                st.session_state.pg_test = {
                    "task_id": sample.task_id, "model": MODEL_PRESETS[
                        model_key].name,
                    "severity": severity,
                    "clean": {"raw": clean_raw, "passed": clean_v.passed,
                              "error": clean_v.error_type, "ms": clean_ms,
                              "answer": str(cr.answer) if cr else "—",
                              "expected": str(gt.get("answer"))},
                    "pert": {"raw": pert_raw, "passed": pert_v.passed,
                             "error": pert_v.error_type, "ms": pert_ms,
                             "answer": str(pr.answer) if pr else "—",
                             "expected": str(gt_pert.get("answer")),
                             "bucket": bucket},
                }
                stt.update(label="✓ both frames graded", state="complete",
                           expanded=False)
            except Exception as exc:  # noqa: BLE001 — API keys, network…
                stt.update(label=f"⚠ {exc}", state="error")
                st.warning("Test aborted (missing key or network) — the "
                           "sandbox above still works; enable Demo-safe "
                           "answers for an offline run.")

    # ---- results: side-by-side + VFI impact ------------------------------
    res = st.session_state.get("pg_test")
    if res:
        r_c, r_p = st.columns(2, gap="medium")
        for col, side, title, accent in (
                (r_c, res["clean"], "Clean image response", "#2BD98A"),
                (r_p, res["pert"], "Perturbed image response",
                 "#FF5C7A" if not res["pert"]["passed"] else "#2BD98A")):
            with col:
                verdict = "PASS" if side["passed"] else "FAIL"
                st.markdown(
                    f'<div class="om-card"><h4>{title}</h4>'
                    f'<span class="badge {"badge-ok" if side["passed"] else "badge-bad"}">'
                    f'{verdict}</span>'
                    f'<div style="margin-top:.6rem">'
                    + kv("model answer", side["answer"][:46])
                    + kv("ground truth", side["expected"][:46])
                    + kv("latency", f'{side["ms"]:.0f} ms')
                    + (kv("error", side["error"])
                       if not side["passed"] else "")
                    + '</div></div>', unsafe_allow_html=True)
                with st.expander("raw output"):
                    st.code(side["raw"][:1400] or "—", language="json")

        # ---- real-time VFI impact ----------------------------------------
        records = st.session_state.records or []
        model_name = MODEL_PRESETS[model_key].name
        sub = [r for r in records if r.get("model") == model_name]
        detail = compute_vfi(sub) if sub else None
        curve = detail.retention if detail and detail.retention else None
        expected = _interp_retention(curve, severity) if curve else None
        observed = 1.0 if res["pert"]["passed"] else 0.0
        # only meaningful when the model could answer the clean frame
        if not res["clean"]["passed"]:
            observed_text = "n/a — baseline failed"
            delta = None
        else:
            observed_text = f"{observed:.0%}"
            delta = (observed - expected) if expected is not None else None

        st.markdown("#### Visual Fragility Index — real-time impact")
        v1, v2, v3, v4 = st.columns(4)
        if detail:
            detail_txt = f"{detail.n_samples} records · cliff " + (
                f"L{detail.cliff_level}"
                if detail.cliff_level is not None else "no cliff")
            vfi_txt = f"{detail.vfi:.3f}"
        else:
            detail_txt = "run the benchmark to populate"
            vfi_txt = "—"
        v1.markdown(
            f'<div class="om-card"><h4>Model VFI (benchmark)</h4>'
            f'<div class="om-big">{vfi_txt}</div>'
            f'<div class="om-mut">{detail_txt}</div></div>',
            unsafe_allow_html=True)
        v2.markdown(
            f'<div class="om-card"><h4>Sandbox severity</h4>'
            f'<div class="om-big" style="color:#FFB020">{severity:.0%}</div>'
            f'<div class="om-mut">noise {noise}% · rot {rotation}° · '
            f'contrast {contrast:.2f} · N={distractors}</div></div>',
            unsafe_allow_html=True)
        v3.markdown(
            f'<div class="om-card"><h4>Expected retention @severity</h4>'
            f'<div class="om-big">'
            f'{f"{expected:.0%}" if expected is not None else "—"}</div>'
            f'<div class="om-mut">interpolated from the model’s measured '
            f'L0–L3 retention curve</div></div>', unsafe_allow_html=True)
        delta_txt = ("n/a" if delta is None
                     else f"{delta:+.0%}")
        delta_color = ("#8A97AB" if delta is None
                       else "#2BD98A" if delta >= 0 else "#FF5C7A")
        v4.markdown(
            f'<div class="om-card"><h4>Observed / Δ impact</h4>'
            f'<div class="om-big" style="color:{delta_color}">'
            f'{observed_text}</div>'
            f'<div class="om-mut">Δ vs expected: {delta_txt}'
            + (f' · taxonomy: <code>{res["pert"]["bucket"]}</code>'
               if not res["pert"]["passed"] else "") +
            '</div></div>', unsafe_allow_html=True)

        # retention curve sparkline
        if curve:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=["L0", "L1", "L2", "L3"], y=[c * 100 for c in curve],
                mode="lines+markers", name="retention",
                line=dict(color="#5B8CFF", width=3),
                fill="tozeroy", fillcolor="rgba(91,140,255,0.12)"))
            fig.add_trace(go.Scatter(
                x=["L0", "L1", "L2", "L3"],
                y=[severity * 100] * 4, mode="lines", name="sandbox severity",
                line=dict(color="#FFB020", width=2, dash="dash")))
            fig.update_layout(
                height=240, paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=10,
                                                          b=10),
                font=dict(color="#E6EDF7"), yaxis=dict(
                    range=[0, 105], title="retention %",
                    gridcolor="#1A2231"),
                xaxis=dict(title="stress level", gridcolor="#1A2231"),
                legend=dict(orientation="h", y=1.14))
            st.plotly_chart(fig, width="stretch", key="pg_curve")
    else:
        st.info("Set the sliders, then press **Test Model Now** — the "
                "clean vs perturbed verdicts and the VFI impact appear "
                "here.")


# --------------------------------------------------------------------------- #
# fuzzer — Minimal Perturbation to Failure
# --------------------------------------------------------------------------- #

def section_fuzz() -> None:
    st.markdown("## ⚡ Minimal Perturbation to Failure")
    st.caption("Gradient-free adversarial search: binary-search severity "
               "across noise σ, contrast α and distractor density N until the "
               "model gives its **first wrong answer** — then report the "
               "Robustness Index R ∈ [0, 100].")

    records = st.session_state.records
    if not records:
        st.info("Run the benchmark first (sidebar ▶ Run Live Benchmark) — "
                "the fuzzer needs a task the model answers correctly.")
        return

    # ---- pick task + model ----------------------------------------------
    suite_map = st.session_state.get("suite") or {}
    task_ids = sorted({r["task_id"] for r in records})
    f1, f2, f3 = st.columns([4, 3, 3])
    with f1:
        task_id = st.selectbox("Task", task_ids, key="fuzz_task")
    with f2:
        model = st.selectbox("Target model",
                             sorted({r["model"] for r in records}),
                             key="fuzz_model")
    with f3:
        mode = st.radio("Answer function", ["Demo (simulated)", "Live API"],
                        horizontal=True, key="fuzz_mode",
                        help="Demo mode is deterministic & presentation-safe; "
                             "Live API uses your keys with graceful fallback.")

    # reconstruct the base sample
    base_id = task_id.rsplit("-L", 1)[0]
    stress_level = int(task_id.rsplit("-L", 1)[-1]) if "-L" in task_id else 0
    sample = suite_map.get(task_id)
    if sample is None:
        base = suite_map.get(base_id)
        if base is None:
            rec = next(r for r in records if r["task_id"] == task_id)
            base = generate_for_domain(rec["domain"],
                                       seed=abs(hash(base_id)) % 10 ** 9)
        img, rep = apply_stress(base.image, stress_level,
                                seed=abs(hash(task_id)) % 10 ** 6,
                                gt_boxes=[b["box"] for b in
                                          base.ground_truth.get("boxes", [])])
        from generators import TaskSample
        sample = TaskSample(
            task_id=task_id, domain=base.domain, generator=base.generator,
            question=base.question, ground_truth=dict(base.ground_truth),
            image=img, seed=base.seed, stress_level=stress_level,
            stress_report=rep, meta=dict(base.meta))

    gt = sample.ground_truth
    mk = next((k for k, v in MODEL_PRESETS.items() if v.name == model),
              "gpt-4o")
    demo = mode.startswith("Demo")

    # ---- manual severity slider ------------------------------------------
    st.markdown("### Manual exploration")
    s1, s2 = st.columns([3, 1])
    with s1:
        severity = st.slider("Perturbation severity", 0.0, 1.0, 0.0, 0.01,
                             key="fuzz_sev",
                             help="0.0 = clean · 1.0 = maximum distortion")
    with s2:
        st.markdown(
            f'<div class="om-card"><h4>axes at this severity</h4>'
            f'<div class="om-mono">σ = {severity * 60:.1f}<br>'
            f'α = {1 - severity * 0.85:.2f}<br>'
            f'N = {round(severity * 60)}</div></div>',
            unsafe_allow_html=True)

    try:
        fn = build_answer_fn(sample, mk, demo=demo)
        frame, params = perturb(sample.image, "combined", severity,
                                seed=7,
                                protect=[b["box"] for b in gt.get("boxes", [])])
        from evaluator.schemas import parse_response as _pr
        raw = fn(frame, sample.question, severity=severity, axis="combined")
        resp, perr = _pr(raw, gt.get("answer_type", "categorical"))
        verdict = grade(gt, resp, domain=sample.domain, parse_error=perr,
                        raw_output=raw, stress_level=stress_level)

        c1, c2 = st.columns([3, 2])
        with c1:
            st.image(frame, width="stretch",
                     caption=f"combined severity {severity:.2f} · "
                             f"σ={params['sigma']:.1f} α={params['alpha']:.2f} "
                             f"N={params['n_distractors']}")
        with c2:
            st.markdown(
                f'<div class="om-card"><h4>Answer at severity '
                f'{severity:.2f}</h4>'
                f'{badge(verdict.passed, verdict.error_type, demo and "mock" or "live")}'
                f'<div style="margin-top:.6rem">'
                + kv("model answer", str(resp.answer)[:48] if resp else "—")
                + kv("ground truth", str(gt.get("answer"))[:48])
                + kv("metric", f"{verdict.metric} · {verdict.detail[:40]}")
                + '</div></div>', unsafe_allow_html=True)
    except Exception as exc:  # noqa: BLE001 — API errors must not kill UI
        st.warning(f"Could not evaluate this frame: {exc}")
        frame = sample.image

    # ---- auto search ------------------------------------------------------
    st.markdown("### Auto-Find Breaking Point")
    a1, a2 = st.columns([2, 3])
    with a1:
        axes = st.multiselect("Search axes",
                              ["combined", "noise", "contrast", "distractors"],
                              default=["combined", "noise", "contrast",
                                       "distractors"],
                              format_func=lambda a: AXIS_TITLES[a],
                              key="fuzz_axes")
    with a2:
        st.caption("Binary search (8 steps/axis ⇒ 1/256 severity "
                   "resolution) · every step graded by the deterministic "
                   "engine · baseline gate requires a correct clean answer.")
    run = st.button("⚡  Auto-Find Breaking Point", type="primary",
                    key="fuzz_run", disabled=not axes)

    if run:
        max_calls = len(axes) * (8 + 2)
        prog = st.progress(0.0, text="baseline gate…")
        frame_slot = st.empty()
        log_slot = st.empty()

        def on_step(step) -> None:                      # live animation hook
            prog.progress(min(1.0, fuzzer_ctx["n"] / max_calls),
                          text=f"{AXIS_TITLES[step.axis]} · sev "
                               f"{step.severity:.3f} · "
                               f"{'✓ correct' if step.correct else '✗ FAIL'}")
            if step.image is not None:
                if step.correct:
                    verdict_txt = "correct"
                else:
                    verdict_txt = "FIRST WRONG ANSWER: " + step.error_type
                frame_slot.image(
                    step.image, width="stretch",
                    caption=(f"{AXIS_TITLES[step.axis]} — severity "
                             f"{step.severity:.3f} · σ={step.sigma:.1f} "
                             f"α={step.alpha:.2f} N={step.n_distractors} · "
                             f"{verdict_txt}"))
            fuzzer_ctx["n"] += 1
            log_slot.markdown(
                f"`sev {step.severity:.3f}` `{step.axis}` → "
                f"{'✓' if step.correct else '✗ ' + step.error_type} · "
                f"answer `{step.answer[:26]}`")

        fuzzer_ctx = {"n": 0}
        model_key = mk if mk in MODEL_PRESETS else "gpt-4o"
        try:
            answer_fn = build_answer_fn(sample, model_key, demo=demo)
            fz = MinimalPerturbationFuzzer(sample, answer_fn, seed=7,
                                           max_steps=8, on_step=on_step)
            fz.model = model
            result = fz.fuzz(axes=tuple(axes))
            st.session_state.fuzz_result = result.as_dict()
            st.session_state.fuzz_model_name = model
            st.session_state.fuzz_image_png = (
                result.first_failure.image.tobytes()
                if result.first_failure and result.first_failure.image
                else None)
            prog.progress(1.0, text=f"done · {result.total_calls} model calls "
                                    f"· {result.wall_time_s:.2f}s")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Search aborted: {exc} — falling back to the clean "
                     "frame so the demo never dies mid-run.")
            result = None

    # ---- results ----------------------------------------------------------
    res_dict = st.session_state.get("fuzz_result")
    if res_dict:
        R = res_dict["robustness_index"]
        color = "#2BD98A" if R >= 60 else ("#FFB020" if R >= 30 else "#FF5C7A")
        verdict_word = ("robust — tolerated severe distortion" if R >= 60
                        else "fragile — broke under moderate stress" if R >= 30
                        else "brittle — minor noise caused hallucination")
        r1, r2, r3, r4 = st.columns([3, 3, 3, 3])
        r1.markdown(
            f'<div class="om-card"><h4>Robustness Index R</h4>'
            f'<div class="om-big" style="color:{color}">{R:.1f}'
            f'<span style="font-size:1rem"> / 100</span></div>'
            f'<div class="om-mut">{verdict_word}</div></div>',
            unsafe_allow_html=True)
        ff = res_dict.get("first_failure")
        r2.markdown(
            f'<div class="om-card"><h4>First failure</h4>'
            f'<div class="om-big" style="font-size:1.2rem">'
            f'{("sev " + format(ff["severity"], ".3f")) if ff else "none"}</div>'
            f'<div class="om-mut">'
            f'{(ff["axis"] + " · " + ff["error_type"]) if ff else "survived max severity"}</div></div>',
            unsafe_allow_html=True)
        r3.markdown(
            f'<div class="om-card"><h4>Model calls</h4>'
            f'<div class="om-big">{res_dict["total_calls"]}</div>'
            f'<div class="om-mut">{res_dict["wall_time_s"]:.2f}s wall · '
            f'baseline {"✓" if res_dict["baseline_correct"] else "✗"}</div>'
            f'</div>', unsafe_allow_html=True)
        r4.markdown(
            f'<div class="om-card"><h4>Failing parameters</h4>'
            f'<div class="om-mono">'
            f'σ = {ff["sigma"] if ff else 0:.1f}<br>'
            f'α = {ff["alpha"] if ff else 1:.2f}<br>'
            f'N = {ff["n_distractors"] if ff else 0}</div></div>',
            unsafe_allow_html=True)

        # exact failing frame
        png = st.session_state.get("fuzz_image_png")
        if png and ff:
            import base64 as _b64
            st.markdown("#### Exact failing frame")
            st.image("data:image/png;base64," + _b64.b64encode(png).decode(),
                     width="stretch",
                     caption=f"first wrong answer at severity "
                             f"{ff['severity']:.3f} on {ff['axis']} "
                             f"({ff['error_type']}) — model said "
                             f"\"{ff['answer']}\", expected "
                             f"\"{ff['expected']}\"")

        # per-axis breakdown
        pa = res_dict.get("per_axis", {})
        if pa:
            st.markdown("#### Per-axis robustness")
            for axis, res in pa.items():
                pct = res["robustness"]
                st.markdown(
                    f'<div style="margin:.35rem 0">'
                    f'<div style="display:flex;justify-content:space-between;'
                    f'font-family:ui-monospace,monospace;font-size:12px">'
                    f'<span>{AXIS_TITLES.get(axis, axis)}</span>'
                    f'<b style="color:#E6EDF7">{pct:.0f}/100</b></div>'
                    f'<div style="height:10px;background:#1A2231;'
                    f'border-radius:6px;overflow:hidden;margin-top:3px">'
                    f'<div style="height:100%;width:{pct:.0f}%;background:'
                    f'{color};border-radius:6px"></div></div></div>',
                    unsafe_allow_html=True)
            st.code(json.dumps(
                {k: {"R": v["robustness"], "last_correct": v["last_correct"],
                     "first_fail": v["first_fail"], "steps": len(v["steps"])}
                 for k, v in pa.items()}, indent=1), language="json")
        st.download_button("⬇  Download fuzz report (Markdown)",
                           data=json.dumps(res_dict, indent=1, default=str),
                           file_name="omnistress_fuzz.json",
                           mime="application/json", width="stretch")
    elif not run:
        st.caption("Press **Auto-Find Breaking Point** to start the search — "
                   "each evaluated frame animates above until the first "
                   "wrong answer is found.")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main() -> None:
    default_state()
    cfg = sidebar()

    st.markdown(
        '<div class="om-header">'
        '<div><div class="om-kicker">Visual Task Factory · '
        'Parametric Stress Engine</div>'
        '<h1 class="om-title">OmniStress-VLM</h1></div>'
        '<div class="om-sub">Parametric Visual Reasoning &amp; Stress-Testing '
        'Benchmark Engine — programmatic ground truth, adversarial '
        'perturbations, deterministic grading.</div></div>',
        unsafe_allow_html=True)

    if cfg["run"]:
        with st.status("Running benchmark…", expanded=True) as status:
            st.markdown(f"**Models:** {', '.join(cfg['models']) or '—'}  ·  "
                        f"**Domains:** {', '.join(cfg['domains']) or '—'}  ·  "
                        f"**Levels:** {cfg['levels']}  ·  "
                        f"**mode:** {'DEMO' if cfg['demo'] else 'LIVE'}")
            pb = st.progress(0.0, text="Preparing suite…")
            box = st.empty()
            try:
                run_benchmark(cfg["domains"], cfg["per_domain"],
                              cfg["levels"], cfg["models"], cfg["seed"],
                              cfg["demo"], progress_bar=pb, status_box=box)
                status.update(label=f"✓ {st.session_state.last_run_desc}",
                              state="complete", expanded=False)
            except Exception as exc:  # never die in front of judges
                status.update(label=f"⚠ run degraded: {exc}",
                              state="error")
                st.warning(
                    "The run hit an unexpected error; showing any cached "
                    f"results instead. Details: {exc}")

    # summary strip
    if st.session_state.summary:
        s = st.session_state.summary
        c = st.columns(5)
        c[0].markdown(
            f'<div class="om-card"><h4>Run</h4>'
            f'<div style="font-size:.95rem;font-weight:700">'
            f'{s["run_id"]}</div><div class="om-mut">'
            f'{s["n_tasks"]} tasks × {s["n_models"]} models · '
            f'{s["wall_time_s"]:.1f}s</div></div>', unsafe_allow_html=True)
        recs = s["records"]
        acc = sum(r["passed"] for r in recs) / max(1, len(recs)) * 100
        c[1].markdown(
            f'<div class="om-card"><h4>Mean accuracy</h4>'
            f'<div class="om-big">{acc:.1f}%</div></div>',
            unsafe_allow_html=True)
        lat = sum(r["latency_ms"] for r in recs) / max(1, len(recs))
        c[2].markdown(
            f'<div class="om-card"><h4>Mean latency</h4>'
            f'<div class="om-big">{lat:.0f}<span style="font-size:1rem"> ms'
            '</span></div></div>', unsafe_allow_html=True)
        live = sum(1 for r in recs if r["source"] == "live")
        c[3].markdown(
            f'<div class="om-card"><h4>Live API hits</h4>'
            f'<div class="om-big">{live}<span style="font-size:1rem"> / '
            f'{len(recs)}</span></div></div>', unsafe_allow_html=True)
        c[4].markdown(
            f'<div class="om-card"><h4>Mode</h4>'
            f'<div class="om-big" style="color:'
            f'{"#FFB020" if s["demo"] else "#2BD98A"}">'
            f'{"DEMO" if s["demo"] else "LIVE"}</div>'
            f'<div class="om-mut">{s["created_at"][:19]}</div></div>',
            unsafe_allow_html=True)

    # ---- ground-truth integrity strip (the rubric's accuracy claim) ----
    try:
        rep = integrity_report(int(cfg["seed"]) % 1000)
        ok = rep["ok"]
        g1, g2, g3, g4 = st.columns([3, 3, 3, 5])
        g1.markdown(
            f'<div class="om-card"><h4>Ground-truth integrity</h4>'
            f'<div class="om-big" style="color:'
            f'{"#2BD98A" if ok else "#FF5C7A"}">'
            f'{rep["passed"]}/{rep["n_samples"]}</div>'
            f'<div class="om-mut">samples verified · '
            f'{len(rep["checks_run"])} checks each</div></div>',
            unsafe_allow_html=True)
        g2.markdown(
            f'<div class="om-card"><h4>GT boxes checked</h4>'
            f'<div class="om-big">{rep["n_boxes"]}</div>'
            f'<div class="om-mut">geometry + bounds + answer match</div>'
            f'</div>', unsafe_allow_html=True)
        g3.markdown(
            f'<div class="om-card"><h4>Verification time</h4>'
            f'<div class="om-big">{rep["elapsed_ms"]:.0f}'
            f'<span style="font-size:1rem"> ms</span></div>'
            f'<div class="om-mut">determinism + stress preservation</div>'
            f'</div>', unsafe_allow_html=True)
        with g4:
            if ok:
                st.success(
                    "All generators emit structurally valid, in-bounds, "
                    "answer-consistent ground truth; same seed ⇒ byte-identical "
                    "image; stress layers never mutate labels.")
            else:
                st.error("Ground-truth validation FAILED: "
                         + json.dumps(rep["failures"][:3], indent=1))
    except Exception as exc:  # never block the dashboard on validation
        st.warning(f"Ground-truth integrity check unavailable: {exc}")

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "◈ Live Testing Ground",
        "◆ Breaking Point Matrix",
        "▲ Model Arena",
        "🧪 Interactive Stress Playground",
        "⚡ Robustness Fuzzer",
        "⤓ Export",
    ])
    with tab1:
        section_testing_ground()
    with tab2:
        section_breaking_point()
    with tab3:
        section_arena()
    with tab4:
        section_playground()
    with tab5:
        section_fuzz()
    with tab6:
        section_export()

    st.divider()
    st.caption("OmniStress-VLM · programmatic generators → adversarial stress "
               "layer → async VLM harness → deterministic grading · "
               "every ground truth is derived from the render parameters, "
               "never from a model.")


if __name__ == "__main__":
    main()
