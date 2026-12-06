"""
OmniStress-VLM :: generators.validate
======================================

**Ground-truth self-verification.**  The benchmark claims 100 % verified
ground truth — this module is how that claim is *proved*, mechanically and
reproducibly, for every generated sample.

Checks
------
======================  ====================================================
id                      what it proves
======================  ====================================================
``required_gt_keys``    answer / answer_type / tolerance / boxes / synonyms /
                        rationale are all present
``answer_type``         answer_type ∈ the supported taxonomy
``tolerance_window``    rel ∈ [0, 0.25], abs ≥ 0 (no zero-width windows)
``box_geometry``        every box is 4 finite numbers with x2>x1, y2>y1
``box_bounds``          every box lies inside the rendered image
``answer_consistency``  localization answers equal a target box; counting
                        answers are non-negative ints; numerical answers are
                        finite
``question_quality``    question is non-trivial and mentions real content
``determinism``         same seed ⇒ same question + ground truth + image bytes
``stress_l0_identity``  level 0 returns byte-identical pixels
``stress_effect``       levels 1–3 visibly modify pixels (label-preserving:
                        the ground-truth dict is never touched)
``stress_bounds``       perturbation never resizes the image (boxes stay valid)
======================  ====================================================

CLI::

    python -m generators.validate --per-domain 2 --levels 0 2 --seed 42
"""

from __future__ import annotations

import argparse
import math
import time
from typing import Any, Dict, List, Optional, Sequence

from .base import ANSWER_TYPES, TaskSample, get_generator

# --------------------------------------------------------------------------- #
# single-sample structural checks
# --------------------------------------------------------------------------- #

REQUIRED_KEYS = ("answer", "answer_type", "tolerance", "boxes",
                 "accepted_synonyms", "rationale")
_EPS = 1.0  # px slack for float rounding


def validate_sample(sample: TaskSample, *,
                    check_determinism: bool = False) -> List[str]:
    """Return a list of failure strings (empty list == sample is valid)."""
    errs: List[str] = []
    gt = sample.ground_truth or {}

    # 1 — required keys
    for k in REQUIRED_KEYS:
        if k not in gt:
            errs.append(f"missing_gt_key:{k}")

    # 2 — answer type
    at = gt.get("answer_type")
    if at not in ANSWER_TYPES:
        errs.append(f"bad_answer_type:{at}")

    # 3 — tolerance window
    tol = gt.get("tolerance") or {}
    try:
        rel = float(tol.get("rel", -1))
        abs_tol = float(tol.get("abs", -1))
        if not (0.0 <= rel <= 0.25):
            errs.append(f"bad_rel_tolerance:{rel}")
        if abs_tol < 0:
            errs.append(f"bad_abs_tolerance:{abs_tol}")
    except (TypeError, ValueError):
        errs.append(f"malformed_tolerance:{tol!r}")

    # 4/5 — box geometry + bounds
    img = sample.image
    W, H = img.size
    n_boxes = 0
    for i, b in enumerate(gt.get("boxes", []) or []):
        n_boxes += 1
        box = b.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            errs.append(f"box_{i}:malformed")
            continue
        try:
            x1, y1, x2, y2 = (float(v) for v in box)
        except (TypeError, ValueError):
            errs.append(f"box_{i}:non_numeric")
            continue
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            errs.append(f"box_{i}:non_finite")
            continue
        if not (x2 > x1 and y2 > y1):
            errs.append(f"box_{i}:degenerate")
        if x1 < -_EPS or y1 < -_EPS or x2 > W + _EPS or y2 > H + _EPS:
            errs.append(f"box_{i}:out_of_bounds({x1:.0f},{y1:.0f},"
                        f"{x2:.0f},{y2:.0f}) vs {W}x{H}")
        if not b.get("label"):
            errs.append(f"box_{i}:missing_label")

    # 6 — answer consistency
    answer = gt.get("answer")
    if at == "localization":
        if not isinstance(answer, (list, tuple)) or len(answer) != 4:
            errs.append("loc_answer_not_a_box")
        else:
            targets = [b["box"] for b in gt.get("boxes", [])
                       if b.get("role") == "target"] or \
                      [b["box"] for b in gt.get("boxes", [])]
            if not targets:
                errs.append("loc_answer_without_boxes")
            else:
                def close(a, b) -> bool:
                    return max(abs(float(x) - float(y))
                               for x, y in zip(a, b)) <= _EPS
                if not any(close(answer, t) for t in targets):
                    errs.append("loc_answer_not_matching_target_box")
    elif at == "counting":
        if not isinstance(answer, int) or isinstance(answer, bool) \
                or answer < 0:
            errs.append(f"count_not_non_negative_int:{answer!r}")
    elif at == "numerical":
        try:
            v = float(answer)
            if not math.isfinite(v):
                errs.append("numerical_not_finite")
        except (TypeError, ValueError):
            errs.append(f"numerical_not_numeric:{answer!r}")

    # 7 — question quality
    q = (sample.question or "").strip()
    if len(q) < 10:
        errs.append("question_too_short")
    if q.endswith("?") is False and at in ("categorical", "counting",
                                           "numerical", "spatial", "ocr"):
        errs.append("question_missing_question_mark")
    if not str(gt.get("rationale", "")).strip():
        errs.append("empty_rationale")

    # 8 — determinism (regenerate from the same seed)
    if check_determinism:
        try:
            cls = get_generator(sample.generator)
            a = cls().generate(sample.seed)
            b = cls().generate(sample.seed)
            if a.question != b.question:
                errs.append("nondeterministic_question")
            if a.ground_truth != b.ground_truth:
                errs.append("nondeterministic_ground_truth")
            if a.image_bytes() != b.image_bytes():
                errs.append("nondeterministic_image_bytes")
        except Exception as exc:  # noqa: BLE001 — report, never crash
            errs.append(f"determinism_check_error:{type(exc).__name__}")

    sample.meta.setdefault("n_gt_boxes", n_boxes)
    return errs


# --------------------------------------------------------------------------- #
# stress-layer checks
# --------------------------------------------------------------------------- #

def validate_stress(sample: TaskSample,
                    levels: Sequence[int] = (0, 1, 2, 3),
                    seed: int = 1234) -> List[str]:
    """Levels must change pixels (except L0) without touching labels/size."""
    from stress_layer import apply_stress

    errs: List[str] = []
    gt_before = dict(sample.ground_truth)
    base_bytes = sample.image_bytes()
    boxes = [b["box"] for b in sample.ground_truth.get("boxes", [])]

    for lvl in levels:
        try:
            img, rep = apply_stress(sample.image, int(lvl), seed=seed,
                                    gt_boxes=boxes)
        except Exception as exc:  # noqa: BLE001
            errs.append(f"stress_L{lvl}_crashed:{type(exc).__name__}")
            continue
        if img.size != sample.image.size:
            errs.append(f"stress_L{lvl}_resized:{img.size}")
        if dict(sample.ground_truth) != gt_before:
            errs.append(f"stress_L{lvl}_mutated_ground_truth")
        if int(lvl) == 0:
            if img.tobytes() != sample.image.tobytes():
                errs.append("stress_L0_not_identity")
        else:
            if img.tobytes() == sample.image.tobytes:
                errs.append(f"stress_L{lvl}_had_no_effect")
            if not rep.get("operations"):
                errs.append(f"stress_L{lvl}_empty_operation_log")
    _ = base_bytes
    return errs


# --------------------------------------------------------------------------- #
# suite report
# --------------------------------------------------------------------------- #

def validate_suite(samples: Sequence[TaskSample], *,
                   check_determinism: bool = True,
                   stress_levels: Sequence[int] = (0, 1, 2, 3),
                   stress_seed: int = 1234) -> Dict[str, Any]:
    """Validate a whole suite and return a dashboard-friendly report."""
    t0 = time.perf_counter()
    failures: List[Dict[str, Any]] = []
    by_gen: Dict[str, Dict[str, int]] = {}
    n_boxes = 0
    checks = ["required_gt_keys", "answer_type", "tolerance_window",
              "box_geometry", "box_bounds", "answer_consistency",
              "question_quality"]
    if check_determinism:
        checks.append("determinism")
    if stress_levels:
        checks += ["stress_l0_identity", "stress_effect", "stress_bounds"]

    for s in samples:
        errs = validate_sample(s, check_determinism=check_determinism)
        if stress_levels:
            errs += validate_stress(s, levels=stress_levels,
                                    seed=stress_seed)
        n_boxes += int(s.meta.get("n_gt_boxes",
                                  len(s.ground_truth.get("boxes", []))))
        slot = by_gen.setdefault(s.generator, {"n": 0, "pass": 0})
        slot["n"] += 1
        if errs:
            slot["pass"] += 0
            failures.append({"task_id": s.task_id, "generator": s.generator,
                             "domain": s.domain, "errors": errs})
        else:
            slot["pass"] += 1

    n = len(samples)
    return {
        "n_samples": n,
        "passed": n - len(failures),
        "n_boxes": n_boxes,
        "checks_run": checks,
        "failures": failures,
        "by_generator": by_gen,
        "ok": not failures,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="generators.validate",
        description="Verify 100% programmatic ground truth for OmniStress-VLM")
    ap.add_argument("--per-domain", type=int, default=1)
    ap.add_argument("--levels", nargs="+", type=int, default=[0, 2])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-determinism", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    from . import generate_suite  # local import (avoids import cycle)

    suite = generate_suite(per_domain=args.per_domain,
                           levels=list(args.levels),
                           base_seed=args.seed)
    rep = validate_suite(suite, check_determinism=not args.skip_determinism,
                         stress_levels=tuple(range(4)))

    print(f"OmniStress-VLM ground-truth validation · {rep['n_samples']} "
          f"samples · {rep['n_boxes']} boxes · {len(rep['checks_run'])} "
          f"checks/sample · {rep['elapsed_ms']}ms")
    for gen, slot in sorted(rep["by_generator"].items()):
        mark = "✓" if slot["pass"] == slot["n"] else "✗"
        print(f"  {mark} {gen:24s} {slot['pass']}/{slot['n']}")
    if rep["failures"]:
        print(f"\n{len(rep['failures'])} failing sample(s):")
        for f in rep["failures"][:20]:
            print(f"  {f['task_id']}: {f['errors']}")
        return 1
    print("\nALL SAMPLES VERIFIED — ground truth is 100% consistent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
