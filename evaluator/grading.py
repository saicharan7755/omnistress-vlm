"""
OmniStress-VLM :: evaluator.grading
===================================

Deterministic grading engine — no LLM in the loop, ever.

* **Categorical / OCR**  -- normalized string match (case-insensitive,
  punctuation/articles stripped, synonym sets from ground truth).
* **Counting**           -- exact integer match.
* **Numerical**          -- dynamic tolerance: pass when
  ``|p - t| <= max(abs_tol, rel_tol * |t|)`` (default rel_tol = 2 %).
* **Localization**       -- IoU, pass at ``IoU >= 0.5`` (configurable).

Error attribution maps failures onto a stable taxonomy used by the dashboard:

    OCR_FAILURE · SPATIAL_HALLUCINATION · CALCULATION_ERROR ·
    COUNTING_ERROR · LOCALIZATION_ERROR · CLASSIFICATION_ERROR ·
    PARSE_FAILURE · REFUSAL
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence

from .schemas import GradeResult, ModelResponse

DEFAULT_IOU_THRESHOLD = 0.5
DEFAULT_REL_TOL = 0.02

_ARTICLES = re.compile(r"^(a|an|the)\s+", re.IGNORECASE)
_PUNCT = re.compile(r"[^\w\s%.\-+]")


# --------------------------------------------------------------------------- #
# normalization
# --------------------------------------------------------------------------- #

def normalize_text(s: Any) -> str:
    """Lower-case, ASCII-fold, strip punctuation/articles, collapse spaces."""
    if s is None:
        return ""
    if isinstance(s, (int, float)):
        s = f"{s:g}" if isinstance(s, float) else str(s)
    s = str(s)
    s = unicodedata.normalize("NFKD", s)
    s = s.encode("ascii", "ignore").decode("ascii")
    s = s.lower().replace("_", " ").replace("-", " ")
    s = _PUNCT.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip(" .,;:!?")   # drop edge punctuation
    s = _ARTICLES.sub("", s)
    return s


def _as_float(v: Any) -> Optional[float]:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        cleaned = v.replace(",", "").replace("%", "").strip()
        m = re.search(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", cleaned)
        if m:
            try:
                return float(m.group())
            except ValueError:
                return None
    return None


# --------------------------------------------------------------------------- #
# error attribution
# --------------------------------------------------------------------------- #

def attribute_error(answer_type: str, domain: str, *, parsed: bool = True,
                    refused: bool = False, stress_level: int = 0
                    ) -> str:
    """Map a failed task onto the benchmark error taxonomy."""
    if refused:
        return "REFUSAL"
    if not parsed:
        return "PARSE_FAILURE"
    if answer_type == "localization":
        return "LOCALIZATION_ERROR"
    if answer_type in ("numerical", "counting"):
        return "CALCULATION_ERROR"
    if answer_type == "ocr":
        return "OCR_FAILURE"
    if domain == "spatial" or answer_type == "spatial":
        return "SPATIAL_HALLUCINATION"
    if answer_type == "categorical":
        # spatial domains failing categorical questions are usually
        # hallucinated relations rather than vocabulary misses
        if domain == "spatial":
            return "SPATIAL_HALLUCINATION"
        return "CLASSIFICATION_ERROR"
    return "CLASSIFICATION_ERROR"


# --------------------------------------------------------------------------- #
# graders
# --------------------------------------------------------------------------- #

def grade_categorical(gt: Dict[str, Any], predicted: Any,
                      ) -> tuple[bool, float, float, str]:
    expected = gt["answer"]
    exp_n = normalize_text(expected)
    got_n = normalize_text(predicted)
    synonyms = {normalize_text(s) for s in gt.get("accepted_synonyms", [])}
    synonyms |= {exp_n}

    if not got_n:
        return False, 0.0, 0.0, "empty prediction"
    if got_n in synonyms:
        return True, 1.0, 1.0, f"'{got_n}' matched"

    # Word-boundary containment (handles "the red triangle" vs "red triangle"
    # while refusing substring traps like pred "7" against answer "1.47" —
    # plain `in` would let any single digit pass any numeric ground truth).
    for syn in synonyms:
        if not syn:
            continue
        inside = re.search(rf"\b{re.escape(syn)}\b", got_n) is not None
        outside = re.search(rf"\b{re.escape(got_n)}\b", syn) is not None
        if (inside or outside) and abs(len(got_n) - len(syn)) <= 12:
            return True, 0.9, 1.0, f"partial match '{syn}' ≈ '{got_n}'"
    return False, 0.0, 1.0, f"'{got_n}' ∉ {sorted(synonyms)}"


def grade_counting(gt: Dict[str, Any], predicted: Any
                   ) -> tuple[bool, float, float, str]:
    expected = int(gt["answer"])
    got = _as_float(predicted)
    if got is None:
        return False, 0.0, float(expected), "non-numeric count"
    if abs(got - round(got)) > 1e-6:
        return False, 0.0, float(expected), f"{got} is not an integer"
    gi = int(round(got))
    if gi == expected:
        return True, 1.0, float(expected), "exact count"
    err = abs(gi - expected) / max(1, abs(expected))
    score = max(0.0, 1.0 - err)
    return False, score, float(expected), f"got {gi}, expected {expected}"


def grade_numerical(gt: Dict[str, Any], predicted: Any
                    ) -> tuple[bool, float, float, str]:
    expected = float(gt["answer"])
    got = _as_float(predicted)
    if got is None:
        return False, 0.0, expected, "non-numeric prediction"

    tol = gt.get("tolerance", {}) or {}
    rel = float(tol.get("rel", DEFAULT_REL_TOL))
    abs_tol = float(tol.get("abs", 0.0))
    allowed = max(abs_tol, rel * abs(expected))
    # never allow a zero-width window
    allowed = max(allowed, 1e-9)

    err = abs(got - expected)
    rel_err = err / max(abs(expected), 1e-9)
    passed = err <= allowed
    # partial credit: 1 at 0 error, 0.5 at the tolerance boundary, →0 beyond
    if passed:
        score = 1.0 - 0.5 * (err / allowed)
    else:
        score = max(0.0, 0.5 * (allowed / err))
    return passed, max(0.0, min(1.0, score)), expected, \
        f"err={err:.4g} vs allowed={allowed:.4g} (rel_err={rel_err:.2%})"


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    ub = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = ua + ub - inter
    return float(inter / union) if union > 0 else 0.0


def grade_localization(gt: Dict[str, Any], pred: ModelResponse,
                       threshold: float = DEFAULT_IOU_THRESHOLD
                       ) -> tuple[bool, float, Optional[float], str]:
    """Best-match IoU between any predicted box and any GT box."""
    gt_boxes = [b["box"] for b in gt.get("boxes", []) if b.get("box")]
    pred_boxes = [list(b.box) for b in pred.boxes]
    if not pred_boxes and isinstance(pred.answer, (list, tuple)) \
            and len(pred.answer) == 4:
        pred_boxes = [[float(x) for x in pred.answer]]
    if not gt_boxes:
        return True, 1.0, 1.0, "no GT boxes"
    if not pred_boxes:
        return False, 0.0, 0.0, "no predicted boxes"

    best = max(iou(g, p) for g in gt_boxes for p in pred_boxes)
    passed = best >= threshold
    return passed, min(1.0, best), best, f"best IoU={best:.3f} (≥{threshold})"


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #

def grade(gt: Dict[str, Any], response: Optional[ModelResponse],
          *, domain: str = "", parse_error: str = "",
          raw_output: str = "", stress_level: int = 0,
          iou_threshold: float = DEFAULT_IOU_THRESHOLD) -> GradeResult:
    """Grade one model response against verified ground truth."""
    answer_type = gt.get("answer_type", "categorical")

    if response is None:
        return GradeResult(
            passed=False, score=0.0, metric=answer_type, metric_value=None,
            expected=gt.get("answer"), predicted=None,
            error_type=attribute_error(answer_type, domain, parsed=False),
            detail=f"parse failure: {parse_error or 'unknown'}",
        )

    refused = bool(re.search(r"\b(cannot|can't|unable to|i won't|sorry)\b",
                             str(response.answer), re.IGNORECASE)) \
        and answer_type != "categorical"
    if refused:
        return GradeResult(
            passed=False, score=0.0, metric=answer_type,
            expected=gt.get("answer"), predicted=response.answer,
            error_type="REFUSAL", detail="model refused to answer")

    if answer_type == "categorical":
        ok, score, _, detail = grade_categorical(gt, response.answer)
        mv = 1.0 if ok else 0.0
        err = "NONE" if ok else attribute_error(answer_type, domain)
        return GradeResult(passed=ok, score=score, metric="exact_match",
                           metric_value=mv, expected=gt.get("answer"),
                           predicted=response.answer, tolerance_used=1.0,
                           error_type=err,
                           detail=detail + (f" [{parse_error}]" if parse_error else ""))

    if answer_type == "counting":
        ok, score, exp, detail = grade_counting(gt, response.answer)
        err = "NONE" if ok else attribute_error(answer_type, domain)
        return GradeResult(passed=ok, score=score, metric="exact_count",
                           metric_value=score, expected=exp,
                           predicted=response.answer, tolerance_used=0.0,
                           error_type=err, detail=detail)

    if answer_type == "numerical":
        ok, score, exp, detail = grade_numerical(gt, response.answer)
        tol = gt.get("tolerance", {}) or {}
        allowed = max(float(tol.get("abs", 0.0)),
                      float(tol.get("rel", DEFAULT_REL_TOL)) * abs(exp))
        err = "NONE" if ok else attribute_error(answer_type, domain)
        return GradeResult(passed=ok, score=score, metric="relative_error",
                           metric_value=None, expected=exp,
                           predicted=response.answer,
                           tolerance_used=allowed, error_type=err, detail=detail)

    if answer_type == "localization":
        ok, score, best, detail = grade_localization(gt, response,
                                                     threshold=iou_threshold)
        err = "NONE" if ok else attribute_error(answer_type, domain)
        return GradeResult(passed=ok, score=score, metric="iou",
                           metric_value=best, expected=gt.get("answer"),
                           predicted=[list(b.box) for b in response.boxes] or
                           response.answer,
                           tolerance_used=iou_threshold, error_type=err,
                           detail=detail)

    # spatial / ocr fall back to normalized string matching
    ok, score, _, detail = grade_categorical(gt, response.answer)
    err = "NONE" if ok else attribute_error(answer_type, domain)
    return GradeResult(passed=ok, score=score, metric="exact_match",
                       metric_value=1.0 if ok else 0.0,
                       expected=gt.get("answer"), predicted=response.answer,
                       tolerance_used=1.0, error_type=err, detail=detail)


__all__ = ["grade", "grade_categorical", "grade_counting", "grade_numerical",
           "grade_localization", "normalize_text", "iou", "attribute_error",
           "DEFAULT_IOU_THRESHOLD", "DEFAULT_REL_TOL"]
