"""
OmniStress-VLM :: utils.exporter
================================

Export any generated benchmark batch into three standard research formats:

1. **HuggingFace Datasets** — a plain ``dict`` ready for
   ``datasets.Dataset.from_dict(...)`` plus a Parquet writer.

   Columns: ``id, image, domain, difficulty_level, question,
   ground_truth_answer, task_type, evaluation_metric``

2. **Standard benchmark JSON bundle** — a ZIP containing ``/images`` and a
   root ``annotations.json`` shaped like the common VisionQA / LLaVA-style
   harnesses::

       {"benchmark": ..., "annotations": [
           {"question_id", "image", "question", "answer", "task_type", ...}]}

3. **Summary evaluation report** — Markdown *and* self-contained HTML audit
   reports covering performance, detected failure points and data
   distribution stats.

Every function is pure-Python over ``TaskSample``-like objects (anything with
``task_id / domain / generator / stress_level / question / ground_truth /
image``) and degrades gracefully when optional dependencies are missing.

Quick start::

    from generators import generate_suite
    from utils.exporter import (to_huggingface_dict, export_huggingface_parquet,
                                export_benchmark_zip, build_report,
                                render_markdown_report)

    suite = generate_suite(per_domain=2, levels=[0, 1, 2, 3])
    hf = to_huggingface_dict(suite)                    # dict → Dataset.from_dict
    export_huggingface_parquet(suite, "out/batch.parquet")
    export_benchmark_zip(suite, "out/bundle.zip")
    md = render_markdown_report(build_report(records, suite))
"""

from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from PIL import Image

# --------------------------------------------------------------------------- #
# constants
# --------------------------------------------------------------------------- #

#: answer_type → the metric the grading engine applies for that task type
METRIC_BY_TYPE: Dict[str, str] = {
    "categorical": "exact_match",
    "spatial": "exact_match",
    "ocr": "normalized_exact_match",
    "counting": "exact_count",
    "numerical": "relative_error@2%",
    "localization": "iou@0.5",
}

HF_COLUMNS = ("id", "image", "domain", "difficulty_level", "question",
              "ground_truth_answer", "task_type", "evaluation_metric")


class ExportError(RuntimeError):
    """Raised when an export cannot be completed (with a helpful message).."""


# --------------------------------------------------------------------------- #
# small helpers (duck-typed over TaskSample *and* dicts)
# --------------------------------------------------------------------------- #

def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _gt(sample: Any) -> Dict[str, Any]:
    gt = _get(sample, "ground_truth", {}) or {}
    return gt if isinstance(gt, Mapping) else dict(gt)


def _image_of(sample: Any) -> Image.Image:
    img = _get(sample, "image")
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    raise ExportError(
        f"sample {_get(sample, 'task_id', '?')} has no PIL image to export "
        "(pass samples built by generators.generate / generate_suite)")


def _answer_str(answer: Any) -> str:
    """Canonical string form (homogeneous → Parquet/Arrow-safe)."""
    if isinstance(answer, str):
        return answer
    if isinstance(answer, bool):
        return str(answer).lower()
    if isinstance(answer, float):
        return f"{answer:g}"
    if isinstance(answer, int):
        return str(answer)
    return json.dumps(answer, separators=(",", ":"))


def _difficulty(sample: Any) -> int:
    """Stress level 0–3 (the difficulty knob of a batch); tier fallback."""
    lvl = _get(sample, "stress_level", None)
    if lvl is None:
        lvl = (_gt(sample).get("meta") or {}).get("level", 0)
    try:
        return int(lvl)
    except (TypeError, ValueError):
        return 0


def _task_type(sample: Any) -> str:
    return str(_gt(sample).get("answer_type", "categorical"))


def _metric_for(sample: Any) -> str:
    return METRIC_BY_TYPE.get(_task_type(sample), "exact_match")


# --------------------------------------------------------------------------- #
# 1 — HuggingFace Datasets
# --------------------------------------------------------------------------- #

def to_huggingface_dict(samples: Sequence[Any],
                        image_mode: str = "pil") -> Dict[str, Any]:
    """Build a ``datasets.Dataset.from_dict``-ready dictionary.

    Parameters
    ----------
    samples:
        Any batch of ``TaskSample`` objects (or dicts with the same keys).
    image_mode:
        ``"pil"``   → PIL images (recommended; ``datasets`` encodes them and
                      re-decodes on load when ``Features(Image())`` is used),
        ``"bytes"`` → raw PNG bytes (Arrow ``binary``, safest for Parquet),
        ``"path"``  → write PNGs next to the export and store file paths.

    Returns
    -------
    dict with exactly the eight benchmark columns; every column is a list of
    equal length and every value is Arrow-representable.
    """
    if image_mode not in ("pil", "bytes", "path"):
        raise ExportError(f"image_mode must be pil|bytes|path, got {image_mode!r}")

    cols: Dict[str, List[Any]] = {c: [] for c in HF_COLUMNS}
    for s in samples:
        img = _image_of(s)
        gt = _gt(s)
        if image_mode == "pil":
            image_val: Any = img
        elif image_mode == "bytes":
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            image_val = buf.getvalue()
        else:
            tid = str(_get(s, "task_id", "sample"))
            out_dir = Path("hf_images")
            out_dir.mkdir(parents=True, exist_ok=True)
            p = out_dir / f"{tid}.png"
            img.save(p, format="PNG")
            image_val = str(p)

        cols["id"].append(str(_get(s, "task_id", "")))
        cols["image"].append(image_val)
        cols["domain"].append(str(_get(s, "domain", "")))
        cols["difficulty_level"].append(_difficulty(s))
        cols["question"].append(str(_get(s, "question", "")))
        # homogeneous string column → no Arrow type unification errors even
        # when a batch mixes numerical, categorical and localization answers
        cols["ground_truth_answer"].append(_answer_str(gt.get("answer")))
        cols["task_type"].append(_task_type(s))
        cols["evaluation_metric"].append(_metric_for(s))
    return cols


def export_huggingface_parquet(samples: Sequence[Any], path: str | Path,
                               image_mode: str = "bytes") -> Path:
    """Serialize a batch to Parquet via ``datasets`` (pyarrow fallback).

    Raises :class:`ExportError` with install instructions when neither
    ``datasets`` nor ``pyarrow`` is available.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = to_huggingface_dict(samples, image_mode=image_mode)
    hf_error: Optional[str] = None

    # ---- preferred path: the real HuggingFace stack ----------------------
    try:
        from datasets import Dataset, Image as HFImage  # type: ignore
        ds = Dataset.from_dict(data)
        if image_mode == "pil":
            ds = ds.cast_column("image", HFImage())
        ds.to_parquet(str(path))
        return path
    except ImportError as exc:
        hf_error = f"datasets not installed ({exc})"
    except Exception as exc:  # noqa: BLE001 — fall through to pyarrow
        hf_error = f"datasets failed: {exc}"

    # ---- fallback: raw pyarrow ------------------------------------------
    try:
        import pyarrow as pa            # type: ignore
        import pyarrow.parquet as pq    # type: ignore
    except ImportError as exc:
        raise ExportError(
            "Parquet export needs `datasets` or `pyarrow` "
            f"(also: {hf_error}) — pip install datasets pyarrow") from exc

    arrays = {}
    for k, v in data.items():
        if k == "image" and image_mode == "pil":
            bufs = []
            for img in v:
                b = io.BytesIO()
                img.save(b, format="PNG")
                bufs.append(b.getvalue())
            arrays[k] = pa.array(bufs, type=pa.binary())
        else:
            arrays[k] = pa.array(v)
    pq.write_table(pa.table(arrays), str(path))
    return path


# --------------------------------------------------------------------------- #
# 2 — standard benchmark JSON bundle (ZIP)
# --------------------------------------------------------------------------- #

def build_annotations(samples: Sequence[Any]) -> Dict[str, Any]:
    """Industry-style annotation file (the root of the ZIP bundle)."""
    anns: List[Dict[str, Any]] = []
    for s in samples:
        gt = _gt(s)
        tid = str(_get(s, "task_id", ""))
        anns.append({
            "question_id": tid,
            "image": f"images/{tid}.png",
            "question": str(_get(s, "question", "")),
            "answer": gt.get("answer"),
            "answer_text": _answer_str(gt.get("answer")),
            "task_type": str(gt.get("answer_type", "categorical")),
            "evaluation_metric": _metric_for(s),
            "domain": str(_get(s, "domain", "")),
            "generator": str(_get(s, "generator", "")),
            "difficulty_level": _difficulty(s),
            "tolerance": gt.get("tolerance", {}),
            "boxes": gt.get("boxes", []),
            "accepted_synonyms": gt.get("accepted_synonyms", []),
            "rationale": gt.get("rationale", ""),
        })
    return {
        "benchmark": "OmniStress-VLM",
        "version": "1.0.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "description": ("Programmatic visual reasoning tasks with 100% "
                        "verified ground truth and adversarial stress levels."),
        "task_types": sorted({a["task_type"] for a in anns}),
        "difficulty_levels": sorted({a["difficulty_level"] for a in anns}),
        "num_samples": len(anns),
        "annotations": anns,
    }


def export_benchmark_zip(samples: Sequence[Any],
                         path: Optional[str | Path] = None) -> bytes:
    """Write ``annotations.json`` + ``/images/*.png`` into a ZIP.

    Returns the ZIP bytes (so Streamlit can hand them straight to
    ``st.download_button``).  When ``path`` is given the file is also saved.
    """
    if not samples:
        raise ExportError("cannot export an empty batch")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("annotations.json",
                    json.dumps(build_annotations(samples), indent=1,
                               default=str))
        for s in samples:
            tid = str(_get(s, "task_id", "sample"))
            img_buf = io.BytesIO()
            _image_of(s).save(img_buf, format="PNG")
            zf.writestr(f"images/{tid}.png", img_buf.getvalue())
        zf.writestr("README.json", json.dumps({
            "benchmark": "OmniStress-VLM",
            "layout": {"annotations.json": "root annotation file",
                       "images/<question_id>.png": "stimulus"},
            "metrics": METRIC_BY_TYPE,
        }, indent=1))
    data = buf.getvalue()
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return data


# --------------------------------------------------------------------------- #
# 3 — summary evaluation report (Markdown / HTML)
# --------------------------------------------------------------------------- #

def _records_list(results: Iterable[Any]) -> List[Dict[str, Any]]:
    out = []
    for r in results or []:
        if isinstance(r, Mapping):
            out.append(dict(r))
        else:  # EvaluationRecord pydantic model
            out.append(r.model_dump() if hasattr(r, "model_dump") else dict(r))
    return out


def build_report(results: Sequence[Any],
                 samples: Optional[Sequence[Any]] = None,
                 title: str = "OmniStress-VLM Evaluation Report"
                 ) -> Dict[str, Any]:
    """Aggregate raw evaluation records into a report payload.

    Sections: overview · leaderboard · domain × stress matrix · failure
    taxonomy · detected failure points · data distribution.
    """
    recs = _records_list(results)
    n = len(recs)
    passed = sum(1 for r in recs if r.get("passed"))
    lat = [float(r.get("latency_ms") or 0) for r in recs
           if float(r.get("latency_ms") or 0) > 0]
    toks = sum(int(r.get("token_usage") or 0) for r in recs)

    # ---- leaderboard ------------------------------------------------------
    by_model: Dict[str, List[Dict[str, Any]]] = {}
    for r in recs:
        by_model.setdefault(str(r.get("model", "?")), []).append(r)
    leaderboard = []
    for model, rs in by_model.items():
        m_lat = [float(x.get("latency_ms") or 0) for x in rs
                 if float(x.get("latency_ms") or 0) > 0]
        spatial = [x for x in rs if x.get("domain") == "spatial"]
        numeric = [x for x in rs if x.get("metric") in ("relative_error",
                                                        "exact_count")]
        ious = [float(x["metric_value"]) for x in rs
                if x.get("metric") == "iou" and x.get("metric_value") is not None]
        leaderboard.append({
            "model": model,
            "n": len(rs),
            "accuracy": 100.0 * sum(1 for x in rs if x.get("passed")) / len(rs),
            "spatial": (100.0 * sum(1 for x in spatial
                                    if x.get("passed")) / len(spatial))
            if spatial else None,
            "numerical": (100.0 * sum(float(x.get("score") or 0)
                                      for x in numeric) / len(numeric))
            if numeric else None,
            "mean_iou": (sum(ious) / len(ious)) if ious else None,
            "mean_latency_ms": (sum(m_lat) / len(m_lat)) if m_lat else None,
            "errors": _tally(rs, key="error_type", skip=("NONE",)),
        })
    leaderboard.sort(key=lambda x: -x["accuracy"])

    # ---- domain × stress matrix (per top model) ---------------------------
    matrix: Dict[str, Dict[str, float]] = {}
    top = leaderboard[0]["model"] if leaderboard else None
    if top:
        for r in by_model[top]:
            d, lv = str(r.get("domain")), str(r.get("stress_level"))
            matrix.setdefault(d, {}).setdefault(lv, []).append(
                1.0 if r.get("passed") else 0.0)
        matrix = {d: {lv: round(100.0 * sum(v) / len(v), 1)
                      for lv, v in sorted(lv_map.items())}
                  for d, lv_map in sorted(matrix.items())}

    # ---- failure taxonomy --------------------------------------------------
    failures = [r for r in recs if not r.get("passed")]
    taxonomy = _tally(failures, key="error_type")

    # ---- detected failure points ------------------------------------------
    failure_points: List[Dict[str, Any]] = []
    for model, rs in by_model.items():
        # 1) stress level where accuracy first drops below 50 %
        cliff = None
        for lv in range(4):
            sub = [x for x in rs if int(x.get("stress_level", 0)) == lv]
            if sub:
                acc = 100.0 * sum(1 for x in sub if x.get("passed")) / len(sub)
                if acc < 50.0:
                    cliff = {"level": lv, "accuracy": round(acc, 1)}
                    break
        # 2) weakest domain
        weakest = None
        for d in sorted({str(x.get("domain")) for x in rs}):
            sub = [x for x in rs if str(x.get("domain")) == d]
            acc = 100.0 * sum(1 for x in sub if x.get("passed")) / len(sub)
            if weakest is None or acc < weakest["accuracy"]:
                weakest = {"domain": d, "accuracy": round(acc, 1)}
        # 3) dominant error kind
        errs = _tally([x for x in rs if not x.get("passed")],
                      key="error_type")
        failure_points.append({
            "model": model,
            "failure_cliff": cliff,
            "weakest_domain": weakest,
            "dominant_error": next(iter(errs), None),
            "total_failures": len([x for x in rs if not x.get("passed")]),
        })

    # ---- data distribution -------------------------------------------------
    dist: Dict[str, Dict[str, int]] = {
        "domain": _tally(recs, key="domain"),
        "stress_level": {f"L{k}": v for k, v in sorted(
            _tally(recs, key="stress_level").items())},
        "task_type": _tally(recs, key="answer_type")
        if any("answer_type" in r for r in recs) else
        _tally(recs, key="metric"),
        "generator": _tally(recs, key="generator"),
    }
    if samples:
        sizes = []
        for s in samples:
            img = _get(s, "image")
            if isinstance(img, Image.Image):
                sizes.append(img.size)
        dist["image_size_px"] = _tally(
            [{"size": f"{w}x{h}"} for w, h in sizes], key="size")

    return {
        "title": title,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "overview": {
            "records": n,
            "models": len(by_model),
            "accuracy": (100.0 * passed / n) if n else 0.0,
            "failures": len(failures),
            "mean_latency_ms": (sum(lat) / len(lat)) if lat else 0.0,
            "total_tokens": toks,
        },
        "leaderboard": leaderboard,
        "matrix_top_model": {"model": top, "cells": matrix},
        "taxonomy": taxonomy,
        "failure_points": failure_points,
        "distribution": dist,
        "metric_definitions": METRIC_BY_TYPE,
    }


def _tally(rows: Sequence[Mapping[str, Any]], key: str,
           skip: Sequence[Any] = ()) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for r in rows:
        v = r.get(key)
        if v in skip or v is None:
            continue
        k = str(v)
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


# ---- Markdown renderer ----------------------------------------------------- #

def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render the audit report as GitHub-flavoured Markdown."""
    ov = report["overview"]
    L: List[str] = []
    A = L.append
    A(f"# {report['title']}")
    A("")
    A(f"> Generated **{report['generated_at']}** · "
      f"**{ov['records']}** evaluation records · "
      f"**{ov['models']}** models · "
      f"overall accuracy **{ov['accuracy']:.1f}%**")
    A("")
    A("## 1 · Overview")
    A("")
    A("| metric | value |")
    A("|---|---|")
    A(f"| records | {ov['records']} |")
    A(f"| models | {ov['models']} |")
    A(f"| overall accuracy | {ov['accuracy']:.1f}% |")
    A(f"| failures | {ov['failures']} |")
    A(f"| mean latency | {ov['mean_latency_ms']:.0f} ms |")
    A(f"| total tokens | {ov['total_tokens']:,} |")
    A("")
    A("## 2 · Leaderboard")
    A("")
    A("| # | model | acc % | spatial % | numerical % | mean IoU | latency ms |")
    A("|---|---|---|---|---|---|---|")
    for i, m in enumerate(report["leaderboard"], 1):
        fmt = lambda v, p=1: ("—" if v is None else f"{v:.{p}f}")
        A(f"| {i} | {m['model']} | {m['accuracy']:.1f} | "
          f"{fmt(m['spatial'])} | {fmt(m['numerical'])} | "
          f"{fmt(m['mean_iou'], 3)} | {fmt(m['mean_latency_ms'], 0)} |")
    A("")
    mx = report["matrix_top_model"]
    if mx["cells"]:
        A(f"## 3 · Diagnostic matrix — {mx['model']} (accuracy %)")
        A("")
        levels = sorted({lv for row in mx["cells"].values()
                         for lv in row})
        A("| domain \\ level | " + " | ".join(levels) + " |")
        A("|---|" + "---|" * len(levels))
        for d, row in mx["cells"].items():
            cells = " | ".join(f"{row.get(lv, float('nan')):.0f}"
                               if lv in row else "—" for lv in levels)
            A(f"| {d} | {cells} |")
        A("")
    A("## 4 · Failure taxonomy")
    A("")
    if report["taxonomy"]:
        A("| error type | count |")
        A("|---|---|")
        for k, v in report["taxonomy"].items():
            A(f"| `{k}` | {v} |")
    else:
        A("_No failures recorded._")
    A("")
    A("## 5 · Detected failure points")
    A("")
    for fp in report["failure_points"]:
        cliff = (f"L{fp['failure_cliff']['level']} "
                 f"({fp['failure_cliff']['accuracy']:.0f}%)"
                 if fp["failure_cliff"] else "none ≥50%")
        weak = (f"{fp['weakest_domain']['domain']} "
                f"({fp['weakest_domain']['accuracy']:.0f}%)"
                if fp["weakest_domain"] else "—")
        dom = fp["dominant_error"] or "—"
        A(f"- **{fp['model']}** — cliff: **{cliff}** · weakest domain: "
          f"**{weak}** · dominant error: `{dom}` · "
          f"{fp['total_failures']} failures")
    A("")
    A("## 6 · Data distribution")
    A("")
    for section, counts in report["distribution"].items():
        if not counts:
            continue
        A(f"**{section}**  ")
        A(" · ".join(f"{k}: {v}" for k, v in counts.items()))
        A("")
    A("---")
    A("")
    A("### Metric definitions")
    A("")
    for k, v in report["metric_definitions"].items():
        A(f"- `{k}` → **{v}**")
    A("")
    A("_Ground truth for every record above was derived from render "
      "parameters — never from a model._")
    return "\n".join(L)


# ---- HTML renderer (self-contained, print-to-PDF friendly) ----------------- #

_HTML_CSS = """
body{font-family:ui-sans-serif,system-ui,Helvetica,Arial;color:#14181f;
     background:#fff;margin:0;padding:40px 48px;max-width:1080px}
h1{font-size:26px;letter-spacing:-.02em;margin:0 0 6px}
h2{font-size:17px;margin:34px 0 10px;border-bottom:2px solid #14181f;
   padding-bottom:5px}
.sub{color:#5b6678;font-size:13px;margin-bottom:22px}
.kpis{display:flex;gap:12px;flex-wrap:wrap;margin:18px 0}
.kpi{border:1px solid #d8dee8;border-radius:10px;padding:12px 18px;min-width:132px}
.kpi b{display:block;font-size:24px;letter-spacing:-.02em}
.kpi span{font-size:11px;text-transform:uppercase;letter-spacing:.1em;
     color:#5b6678}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin:8px 0 18px}
th,td{border:1px solid #d8dee8;padding:7px 10px;text-align:left}
th{background:#f2f5f9;font-size:11.5px;text-transform:uppercase;
   letter-spacing:.07em;color:#44506a}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.bar{background:#eef1f6;border-radius:5px;height:15px;position:relative;
     min-width:110px}
.bar i{position:absolute;inset:0 auto 0 0;border-radius:5px;
       background:#2bd98a}
.bar i.warn{background:#ffb020}.bar i.bad{background:#ff5c7a}
.tag{font-family:ui-monospace,Menlo,monospace;font-size:11.5px;
     background:#f2f5f9;border:1px solid #d8dee8;border-radius:5px;
     padding:1px 6px}
.fail{border-left:4px solid #ff5c7a;padding:8px 14px;margin:10px 0;
      background:#fff5f7}
footer{margin-top:36px;border-top:1px solid #d8dee8;padding-top:12px;
       font-size:12px;color:#5b6678}
@media print{body{padding:0}.kpi{break-inside:avoid}table{break-inside:auto}}
"""


def _esc(v: Any) -> str:
    return (str(v).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;"))


def render_html_report(report: Mapping[str, Any]) -> str:
    """Render a self-contained HTML audit report (print → PDF in one click)."""
    ov = report["overview"]
    e = _esc
    P: List[str] = []
    A = P.append
    A("<!doctype html><html lang='en'><head><meta charset='utf-8'>")
    A(f"<title>{e(report['title'])}</title><style>{_HTML_CSS}</style></head><body>")
    A(f"<h1>{e(report['title'])}</h1>")
    A(f"<div class='sub'>Generated {e(report['generated_at'])} · "
      f"OmniStress-VLM audit report</div>")
    A("<div class='kpis'>")
    for label, val in (
        ("records", f"{ov['records']}"),
        ("models", f"{ov['models']}"),
        ("accuracy", f"{ov['accuracy']:.1f}%"),
        ("failures", f"{ov['failures']}"),
        ("mean latency", f"{ov['mean_latency_ms']:.0f} ms"),
        ("tokens", f"{ov['total_tokens']:,}"),
    ):
        A(f"<div class='kpi'><b>{val}</b><span>{label}</span></div>")
    A("</div>")

    A("<h2>1 · Leaderboard</h2><table><tr><th>#</th><th>Model</th>"
      "<th class='num'>Acc %</th><th class='num'>Spatial %</th>"
      "<th class='num'>Numerical %</th><th class='num'>Mean IoU</th>"
      "<th class='num'>Latency ms</th><th>Accuracy</th></tr>")

    def _bar(pct: Optional[float]) -> str:
        if pct is None:
            return "<span class='bar'></span>"
        cls = "" if pct >= 60 else (" warn" if pct >= 40 else " bad")
        return (f"<span class='bar'><i class='{cls.strip()}' "
                f"style='width:{pct:.0f}%'></i></span>")

    for i, m in enumerate(report["leaderboard"], 1):
        fmt = lambda v, p=1: ("—" if v is None else f"{v:.{p}f}")
        A(f"<tr><td>{i}</td><td>{e(m['model'])}</td>"
          f"<td class='num'><b>{m['accuracy']:.1f}</b></td>"
          f"<td class='num'>{fmt(m['spatial'])}</td>"
          f"<td class='num'>{fmt(m['numerical'])}</td>"
          f"<td class='num'>{fmt(m['mean_iou'], 3)}</td>"
          f"<td class='num'>{fmt(m['mean_latency_ms'], 0)}</td>"
          f"<td>{_bar(m['accuracy'])}</td></tr>")
    A("</table>")

    mx = report["matrix_top_model"]
    if mx["cells"]:
        levels = sorted({lv for row in mx["cells"].values() for lv in row})
        A(f"<h2>2 · Diagnostic matrix — {e(mx['model'])} (accuracy %)</h2>")
        A("<table><tr><th>domain \\ level</th>" +
          "".join(f"<th class='num'>{e(lv)}</th>" for lv in levels) + "</tr>")
        for d, row in mx["cells"].items():
            tds = []
            for lv in levels:
                if lv in row:
                    v = row[lv]
                    cls = "" if v >= 60 else (" style='background:#fff3d6'"
                                              if v >= 40 else
                                              " style='background:#ffe4e9'")
                    tds.append(f"<td class='num'{cls}><b>{v:.0f}</b></td>")
                else:
                    tds.append("<td class='num'>—</td>")
            A(f"<tr><td>{e(d)}</td>" + "".join(tds) + "</tr>")
        A("</table>")

    A("<h2>3 · Failure taxonomy</h2>")
    if report["taxonomy"]:
        A("<table><tr><th>Error type</th><th class='num'>Count</th></tr>")
        for k, v in report["taxonomy"].items():
            A(f"<tr><td><span class='tag'>{e(k)}</span></td>"
              f"<td class='num'>{v}</td></tr>")
        A("</table>")
    else:
        A("<p><i>No failures recorded.</i></p>")

    A("<h2>4 · Detected failure points</h2>")
    for fp in report["failure_points"]:
        cliff = (f"L{fp['failure_cliff']['level']} "
                 f"({fp['failure_cliff']['accuracy']:.0f}%)"
                 if fp["failure_cliff"] else "none ≥50%")
        weak = (f"{fp['weakest_domain']['domain']} "
                f"({fp['weakest_domain']['accuracy']:.0f}%)"
                if fp["weakest_domain"] else "—")
        A(f"<div class='fail'><b>{e(fp['model'])}</b> — failure cliff: "
          f"<b>{e(cliff)}</b> · weakest domain: <b>{e(weak)}</b> · dominant "
          f"error: <span class='tag'>{e(fp['dominant_error'] or '—')}</span> "
          f"· {fp['total_failures']} failures</div>")

    A("<h2>5 · Data distribution</h2>")
    for section, counts in report["distribution"].items():
        if not counts:
            continue
        A(f"<p><b>{e(section)}</b><br>" + " · ".join(
            f"{e(k)}: <b>{v}</b>" for k, v in counts.items()) + "</p>")

    A("<h2>6 · Metric definitions</h2><ul>")
    for k, v in report["metric_definitions"].items():
        A(f"<li><span class='tag'>{e(k)}</span> → <b>{e(v)}</b></li>")
    A("</ul>")
    A("<footer>OmniStress-VLM · ground truth derived from render parameters, "
      "never from a model · print this page to PDF for the audit archive."
      "</footer></body></html>")
    return "".join(P)


def export_report(results: Sequence[Any],
                  samples: Optional[Sequence[Any]] = None,
                  fmt: str = "md") -> bytes:
    """One-call report export: ``fmt='md'`` (Markdown) or ``fmt='html'``."""
    report = build_report(results, samples)
    if fmt == "md":
        return render_markdown_report(report).encode("utf-8")
    if fmt == "html":
        return render_html_report(report).encode("utf-8")
    raise ExportError(f"unknown report format {fmt!r} (use 'md' or 'html')")


__all__ = [
    "ExportError", "METRIC_BY_TYPE", "HF_COLUMNS", "to_huggingface_dict",
    "export_huggingface_parquet", "build_annotations", "export_benchmark_zip",
    "build_report", "render_markdown_report", "render_html_report",
    "export_report",
]
