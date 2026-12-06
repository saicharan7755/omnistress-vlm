"""
OmniStress-VLM — exporter + visual fuzzer tests.

Run::

    python tests/test_export_fuzz.py
"""

from __future__ import annotations

import io
import json
import os
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generators import generate, generate_suite  # noqa: E402
from utils.exporter import (  # noqa: E402
    ExportError,
    build_annotations,
    build_report,
    export_benchmark_zip,
    export_huggingface_parquet,
    render_html_report,
    render_markdown_report,
    to_huggingface_dict,
)

# --------------------------------------------------------------------------- #
# exporter
# --------------------------------------------------------------------------- #

def _suite(n: int = 6):
    return generate_suite(per_domain=1, levels=[0, 2], base_seed=5)[:n]


def test_huggingface_dict_schema() -> None:
    suite = _suite()
    d = to_huggingface_dict(suite, image_mode="bytes")
    assert list(d.keys()) == ["id", "image", "domain", "difficulty_level",
                              "question", "ground_truth_answer", "task_type",
                              "evaluation_metric"]
    n = len(d["id"])
    assert n == len(suite)
    assert all(len(v) == n for v in d.values()), "ragged columns"
    # Arrow-safe homogeneity
    assert all(isinstance(x, str) for x in d["ground_truth_answer"])
    assert all(isinstance(x, int) for x in d["difficulty_level"])
    assert all(isinstance(x, bytes) for x in d["image"])
    assert set(d["difficulty_level"]) <= {0, 1, 2, 3}
    assert set(d["evaluation_metric"]) <= {
        "exact_match", "normalized_exact_match", "exact_count",
        "relative_error@2%", "iou@0.5"}


def test_huggingface_dataset_from_dict_roundtrip() -> None:
    try:
        from datasets import Dataset
    except ImportError:
        print("    (datasets not installed — skipped)")
        return
    suite = _suite(4)
    ds = Dataset.from_dict(to_huggingface_dict(suite, image_mode="bytes"))
    assert len(ds) == len(suite)
    row = ds[0]
    assert set(row.keys()) == {"id", "image", "domain", "difficulty_level",
                               "question", "ground_truth_answer", "task_type",
                               "evaluation_metric"}


def test_parquet_export() -> None:
    try:
        import pyarrow.parquet as pq  # noqa: F401
    except ImportError:
        print("    (pyarrow not installed — skipped)")
        return
    import tempfile
    suite = _suite(4)
    with tempfile.TemporaryDirectory() as td:
        p = export_huggingface_parquet(suite, os.path.join(td, "b.parquet"))
        assert os.path.getsize(p) > 0
        import pyarrow.parquet as pq
        t = pq.read_table(p)
        assert t.num_rows == len(suite)
        assert "ground_truth_answer" in t.column_names


def test_benchmark_zip_bundle() -> None:
    suite = _suite(5)
    data = export_benchmark_zip(suite)
    z = zipfile.ZipFile(io.BytesIO(data))
    names = z.namelist()
    assert "annotations.json" in names
    imgs = [x for x in names if x.startswith("images/") and x.endswith(".png")]
    assert len(imgs) == len(suite)
    ann = json.loads(z.read("annotations.json"))
    assert ann["num_samples"] == len(suite)
    assert ann["benchmark"] == "OmniStress-VLM"
    for a in ann["annotations"]:
        assert a["image"].startswith("images/")
        assert a["question"] and a["answer_text"]
        assert a["task_type"] and a["evaluation_metric"]
        assert a["image"] in names, "annotation points at a missing image"
    # empty batch must fail loudly, not silently
    try:
        export_benchmark_zip([])
    except ExportError:
        pass
    else:
        raise AssertionError("empty batch should raise ExportError")


def test_report_renderers() -> None:
    suite = _suite(4)
    records = []
    for s in suite:
        for model in ("GPT-4o", "LLaVA-1.6 7B (open)"):
            ok = model == "GPT-4o"
            records.append({
                "model": model, "domain": s.domain,
                "generator": s.generator,
                "stress_level": s.stress_level, "passed": ok,
                "score": 1.0 if ok else 0.0, "metric": "exact_match",
                "metric_value": None, "latency_ms": 900.0,
                "error_type": "NONE" if ok else "OCR_FAILURE",
                "token_usage": 500,
                "answer_type": s.ground_truth["answer_type"]})
    rep = build_report(records, suite)
    assert rep["overview"]["records"] == len(records)
    assert len(rep["leaderboard"]) == 2
    assert rep["leaderboard"][0]["model"] == "GPT-4o"
    assert rep["failure_points"][0]["model"] == "GPT-4o"
    assert rep["distribution"]["domain"]
    md = render_markdown_report(rep)
    html = render_html_report(rep)
    assert md.startswith("# OmniStress-VLM Evaluation Report")
    assert "## 5 · Detected failure points" in md
    assert "Data distribution" in md
    assert html.startswith("<!doctype html>")
    assert "<h2>4 · Detected failure points</h2>" in html
    assert "GPT-4o" in html


# --------------------------------------------------------------------------- #
# visual fuzzer
# --------------------------------------------------------------------------- #

def test_perturb_is_deterministic_and_monotone() -> None:
    from PIL import Image, ImageChops
    from fuzzer import perturb
    img = Image.new("RGB", (320, 240), (120, 130, 140))
    a, pa = perturb(img, "noise", 0.5, seed=3)
    b, pb = perturb(img, "noise", 0.5, seed=3)
    assert a.tobytes() == b.tobytes() and pa == pb, "perturb must be seeded"
    # noise energy grows with severity
    import numpy as np
    base = np.asarray(img, dtype=float)
    d0 = np.abs(np.asarray(perturb(img, "noise", 0.1, seed=3)[0], float) - base).mean()
    d1 = np.abs(np.asarray(perturb(img, "noise", 0.9, seed=3)[0], float) - base).mean()
    assert d1 > d0, f"noise must increase with severity ({d0} vs {d1})"
    # contrast factor decreases
    _, p_lo = perturb(img, "contrast", 0.2, seed=3)
    _, p_hi = perturb(img, "contrast", 0.8, seed=3)
    assert p_hi["alpha"] < p_lo["alpha"]
    # distractor count scales
    _, n_lo = perturb(img, "distractors", 0.25, seed=3)
    _, n_hi = perturb(img, "distractors", 1.0, seed=3)
    assert n_hi["n_distractors"] > n_lo["n_distractors"] >= 0
    # severity is clamped
    _, p_clamped = perturb(img, "noise", 7.0, seed=1)
    assert p_clamped["severity"] == 1.0


def test_fuzzer_baseline_gate() -> None:
    from fuzzer import MinimalPerturbationFuzzer
    s = generate("simple_bar", seed=11)
    # a model that ALWAYS answers wrong → baseline gate trips at R=0
    fn = lambda img, q, **kw: json.dumps({"answer": "definitely-not-it"})
    fz = MinimalPerturbationFuzzer(s, fn, seed=1)
    res = fz.fuzz(axes=("combined",))
    assert res.status == "baseline_incorrect"
    assert res.robustness_index == 0.0
    assert not res.baseline_correct


def test_fuzzer_robust_model_scores_high() -> None:
    from fuzzer import MinimalPerturbationFuzzer
    s = generate("chart", seed=3)
    fn = lambda img, q, **kw: json.dumps(
        {"answer": s.ground_truth["answer"], "confidence": 0.99})
    fz = MinimalPerturbationFuzzer(s, fn, seed=1)
    res = fz.fuzz(axes=("combined", "noise"))
    assert res.status == "no_failure"
    assert res.robustness_index == 100.0
    assert res.per_axis["noise"].robustness == 100.0


def test_fuzzer_finds_first_failure() -> None:
    from fuzzer import MinimalPerturbationFuzzer, build_answer_fn
    s = generate("chart", seed=42)
    fn = build_answer_fn(s, "gpt-4o", demo=True)
    seen = []
    fz = MinimalPerturbationFuzzer(s, fn, seed=7, on_step=seen.append)
    fz.model = "GPT-4o"
    res = fz.fuzz(axes=("combined", "noise", "contrast", "distractors"))

    assert res.baseline_correct, "demo model must pass the clean image"
    assert 0.0 < res.robustness_index < 100.0, "search must find a failure"
    assert res.status == "ok"
    assert res.first_failure is not None and not res.first_failure.correct
    # binary search: ≤ max_steps + probes per axis, never unbounded
    assert res.total_calls <= 4 * (fz.max_steps + 3), res.total_calls
    # every step went through the callback (dashboard animation hook)
    assert len(seen) == res.total_calls
    # determinism: same seed → identical R
    fz2 = MinimalPerturbationFuzzer(s, build_answer_fn(s, "gpt-4o", demo=True),
                                    seed=7)
    fz2.model = "GPT-4o"
    res2 = fz2.fuzz(axes=("combined", "noise", "contrast", "distractors"))
    assert res2.robustness_index == res.robustness_index, "R must be stable"
    # serialisable
    d = res.as_dict()
    json.dumps(d)
    assert d["robustness_index"] == res.robustness_index


def test_fuzzer_ranks_models_by_robustness() -> None:
    from fuzzer.visual_fuzzer import fuzz_models
    s = generate("micro_ocr", seed=5)
    out = fuzz_models(s, ["gpt-4o", "llava-1.6-7b"], demo=True, seed=3)
    assert set(out) == {"gpt-4o", "llava-1.6-7b"}
    strong = out["gpt-4o"].robustness_index
    weak = out["llava-1.6-7b"].robustness_index
    assert strong > weak, f"expected gpt-4o ({strong}) > llava ({weak})"
    assert all(0.0 <= v.robustness_index <= 100.0 for v in out.values())


def _main() -> int:
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")
           and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL  {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  ERROR {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_main())
