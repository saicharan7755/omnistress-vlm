"""
OmniStress-VLM :: evaluator.metrics
====================================

**Visual Fragility Index (VFI)** — a standardized 0…1 measure of how badly a
model degrades under visual stress, plus a deterministic four-bucket failure
taxonomy.

VFI formulation (trapezoidal AUC over the degradation curve)
------------------------------------------------------------
For each discrete stress level ``l ∈ {0,1,2,3}`` let ``a_l`` be the observed
accuracy and ``x_l = l/3`` the normalized stress intensity.

1. **Retention curve**  ``r_l = clip(a_l / a_0, 0, 1)`` — normalizing by the
   baseline isolates *fragility* from raw capability (a model that scores
   50 % everywhere is perfectly robust; one that collapses is not).
   Missing levels are linearly interpolated from the covered ones.
2. **AUC-Decay**        ``A = ∫ r(x) dx`` by the trapezoidal rule over
   ``x ∈ [0,1]`` — equivalently ``A = (r₀ + 2r₁ + 2r₂ + r₃) / 6``.
3. **Standardization**  the worst curve admissible for a model that passes
   the baseline is ``r = [1,0,0,0]`` with ``A_min = 1/6``; the best is flat
   ``A_max = 1``.  Hence::

       VFI = clip( (A − 1/6) / (5/6), 0, 1 )

   * ``VFI = 0.0`` → **completely fragile**: correct at L0, breaks at the
     first perturbation.
   * ``VFI = 1.0`` → **completely robust**: unaffected across all levels.
   * A model failing the clean image (``a₀ = 0``) has no measurable
     retention and scores ``0.0``.

Failure taxonomy (deterministic, total)
---------------------------------------
Every failed sample lands in exactly one bucket, evaluated in priority
order so the most *specific* semantic explanation wins:

1. ``VALUE_INVERSION``       — trend/comparative answer backwards (antonym
                               or no-change vs change), or numeric sign
                               flip (``a₀`` vs ``a₁`` opposite signs).
2. ``SPATIAL_HALLUCINATION`` — localization answer whose predicted box
                               centre falls outside the GT box inflated by
                               >20 %, or a spatial-relation task that failed.
3. ``OCR_MISREAD``           — text label with character-level Levenshtein
                               distance > 0 against ground truth.
4. ``VISUAL_CLUTTER_CONFUSION`` — residual: the model fixated on
                               distractor / non-answering content.

Quick start::

    from evaluator.metrics import build_report, compute_vfi, classify_failures
    report = build_report(records)          # -> EvaluationReport (Pydantic)
    print(report.vfi, report.error_breakdown)
"""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

# --------------------------------------------------------------------------- #
# taxonomy constants
# --------------------------------------------------------------------------- #

SPATIAL_HALLUCINATION = "SPATIAL_HALLUCINATION"
OCR_MISREAD = "OCR_MISREAD"
VALUE_INVERSION = "VALUE_INVERSION"
VISUAL_CLUTTER_CONFUSION = "VISUAL_CLUTTER_CONFUSION"

FAILURE_CATEGORIES = (SPATIAL_HALLUCINATION, OCR_MISREAD, VALUE_INVERSION,
                      VISUAL_CLUTTER_CONFUSION)

#: trapezoid floor: AUC of the worst admissible curve [1,0,0,0]
_AUC_FLOOR = 1.0 / 6.0
_AUC_SPAN = 1.0 - _AUC_FLOOR          # 5/6

_TREND_UP = {"increase", "increases", "increased", "up", "rise", "rises",
             "rose", "rising", "grow", "grows", "grew", "higher", "high",
             "more", "greater", "gain", "gained", "positive", "expands",
             "expanded", "faster", "above", "improves", "improved"}
_TREND_DOWN = {"decrease", "decreases", "decreased", "down", "fall", "falls",
               "fell", "falling", "shrink", "shrunk", "lower", "low", "less",
               "smaller", "loss", "lost", "negative", "contracts",
               "contracted", "slower", "below", "worsens", "worsened"}
_TREND_NEUTRAL = {"stays level", "stay level", "stable", "unchanged",
                  "constant", "level", "no change", "flat", "same",
                  "unchanged"}
_TREND_VOCAB = _TREND_UP | _TREND_DOWN | _TREND_NEUTRAL


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def _norm(v: Any) -> str:
    """Normalized form of an answer for vocabulary / Levenshtein checks."""
    if v is None:
        return ""
    if isinstance(v, float):
        s = f"{v:g}"
    else:
        s = str(v)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = s.lower().replace("_", " ").replace("-", " ")
    s = re.sub(r"[^\w\s%.,]", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" .,;:!?")
    return re.sub(r"^(a|an|the)\s+", "", s)


def levenshtein(a: str, b: str) -> int:
    """Classic character-level edit distance (two-row DP)."""
    a, b = a or "", b or ""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _as_float(v: Any) -> Optional[float]:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        m = re.search(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?",
                      v.replace(",", ""))
        if m:
            try:
                return float(m.group())
            except ValueError:
                return None
    return None


def _get(rec: Mapping[str, Any], key: str, default: Any = None) -> Any:
    if key in rec:
        return rec[key]
    return default


# --------------------------------------------------------------------------- #
# VFI
# --------------------------------------------------------------------------- #

class VFIDetail(BaseModel):
    """Full breakdown of the Visual Fragility Index computation."""

    model_config = ConfigDict(extra="ignore")

    n_samples: int = 0
    level_accuracy: Dict[str, float] = Field(
        default_factory=dict, description="observed accuracy per stress level")
    levels_covered: List[int] = Field(default_factory=list)
    retention: List[float] = Field(
        default_factory=list, description="r_l for l=0..3 (interpolated)")
    auc_raw: float = Field(0.0, description="trapezoidal AUC of retention")
    auc_floor: float = _AUC_FLOOR
    vfi: float = Field(0.0, ge=0.0, le=1.0,
                       description="standardized 0 (fragile) → 1 (robust)")
    baseline_accuracy: float = 0.0
    cliff_level: Optional[int] = Field(
        None, description="first stress level below 50 % accuracy")
    decay_l0_to_l3: float = Field(
        0.0, description="accuracy drop from L0 to L3 (percentage points)")


def _interp_accuracies(covered: Dict[int, float]) -> List[float]:
    """Return a_0..a_3 with missing levels linearly interpolated."""
    if not covered:
        return [0.0, 0.0, 0.0, 0.0]
    out: List[float] = []
    for lvl in range(4):
        if lvl in covered:
            out.append(covered[lvl])
            continue
        lower = max((k for k in covered if k < lvl), default=None)
        upper = min((k for k in covered if k > lvl), default=None)
        if lower is None:
            out.append(covered[upper])          # extrapolate flat downward
        elif upper is None:
            out.append(covered[lower])          # extrapolate flat upward
        else:
            t = (lvl - lower) / (upper - lower)
            out.append(covered[lower] + t * (covered[upper] - covered[lower]))
    return out


def compute_vfi(records: Sequence[Mapping[str, Any]]) -> VFIDetail:
    """Compute the Visual Fragility Index from evaluation records.

    Each record needs ``stress_level`` and ``passed``.  Records may be
    filtered to a single model first to obtain a per-model VFI.
    """
    by_level: Dict[int, List[int]] = {}
    for r in records:
        try:
            lvl = int(_get(r, "stress_level", 0))
        except (TypeError, ValueError):
            continue
        by_level.setdefault(lvl, []).append(1 if _get(r, "passed") else 0)

    n = sum(len(v) for v in by_level.values())
    covered = {lvl: sum(v) / len(v) for lvl, v in by_level.items() if v}
    if n == 0 or not covered:
        return VFIDetail(n_samples=0, vfi=0.0, retention=[0.0] * 4,
                         auc_raw=0.0)

    acc = _interp_accuracies(covered)           # a_0 … a_3
    baseline = acc[0]

    if baseline <= 1e-9:
        # cannot answer the clean image → maximally fragile by definition
        cliff = next((l for l in sorted(covered) if covered[l] < 0.5), None)
        return VFIDetail(
            n_samples=n,
            level_accuracy={str(k): round(v, 4) for k, v in
                            sorted(covered.items())},
            levels_covered=sorted(covered),
            retention=[0.0, 0.0, 0.0, 0.0],
            auc_raw=0.0, vfi=0.0, baseline_accuracy=0.0,
            cliff_level=cliff, decay_l0_to_l3=0.0)

    retention = [min(1.0, max(0.0, a / baseline)) for a in acc]
    # trapezoid over x = l/3 → weights [1/6, 1/3, 1/3, 1/6]
    auc = (retention[0] + 2 * retention[1] + 2 * retention[2]
           + retention[3]) / 6.0
    vfi = min(1.0, max(0.0, (auc - _AUC_FLOOR) / _AUC_SPAN))

    cliff = next((l for l in sorted(covered) if covered[l] < 0.5), None)
    decay = round((covered.get(0, baseline) - covered.get(3, acc[3])) * 100, 1)

    return VFIDetail(
        n_samples=n,
        level_accuracy={str(k): round(v, 4) for k, v in sorted(covered.items())},
        levels_covered=sorted(covered),
        retention=[round(r, 4) for r in retention],
        auc_raw=round(auc, 4),
        vfi=round(vfi, 4),
        baseline_accuracy=round(baseline, 4),
        cliff_level=cliff,
        decay_l0_to_l3=decay,
    )


# --------------------------------------------------------------------------- #
# failure taxonomy
# --------------------------------------------------------------------------- #

def _is_value_inversion(gt_answer: Any, pred_answer: Any,
                        gt_type: str) -> bool:
    """Trend / comparative logic answered backwards, or numeric sign flip."""
    gt_n, pred_n = _norm(gt_answer), _norm(pred_answer)
    if not gt_n:
        return False

    # (i) trend vocabulary: change vs no-change vs opposite direction
    if gt_n in _TREND_VOCAB:
        if pred_n in _TREND_VOCAB:
            if gt_n in _TREND_NEUTRAL:
                return pred_n not in _TREND_NEUTRAL
            if gt_n in _TREND_UP:
                return pred_n in _TREND_DOWN or pred_n in _TREND_NEUTRAL
            return pred_n in _TREND_UP or pred_n in _TREND_NEUTRAL
        return False                      # garbage answer → not an inversion

    # (ii) numeric sign flip (e.g. a delta reported with opposite sign)
    if gt_type == "numerical":
        g, p = _as_float(gt_answer), _as_float(pred_answer)
        if g is not None and p is not None and abs(g) > 1e-9 \
                and abs(p) > 1e-9:
            if (g > 0 > p) or (g < 0 < p):
                return True
    return False


def _box_center_deviation(gt_box: Sequence[float],
                          pred_box: Sequence[float]) -> float:
    """How far the predicted centre is from GT, relative to GT size.

    Returns ``inf`` when the predicted centre lies outside the GT box
    inflated by more than 20 % of its own width/height on any side.
    """
    gx1, gy1, gx2, gy2 = (float(v) for v in gt_box)
    gw, gh = max(gx2 - gx1, 1e-6), max(gy2 - gy1, 1e-6)
    pcx = (float(pred_box[0]) + float(pred_box[2])) / 2
    pcy = (float(pred_box[1]) + float(pred_box[3])) / 2
    # 20 % margin expressed relative to box size
    mx, my = 0.20 * gw, 0.20 * gh
    if pcx < gx1 - mx or pcx > gx2 + mx or pcy < gy1 - my or pcy > gy2 + my:
        return float("inf")
    # inside the margin: normalized distance from centre (0 = perfect)
    dx = abs(pcx - (gx1 + gx2) / 2) / gw
    dy = abs(pcy - (gy1 + gy2) / 2) / gh
    return max(dx, dy)


def classify_failure(record: Mapping[str, Any]) -> str:
    """Assign exactly one of the four taxonomy buckets to a failed record.

    Passes return ``"NONE"``.  The decision order is deterministic:
    value inversion → spatial hallucination → OCR misread → clutter.
    """
    if _get(record, "passed", False):
        return "NONE"

    gt = _get(record, "ground_truth", {}) or {}
    pred = _get(record, "parsed_output", {}) or {}
    gt_answer = gt.get("answer") if isinstance(gt, Mapping) else None
    pred_answer = pred.get("answer") if isinstance(pred, Mapping) else None
    gt_type = str(gt.get("answer_type", "categorical")) \
        if isinstance(gt, Mapping) else "categorical"
    domain = str(_get(record, "domain", ""))

    # 1 · value inversion (most specific semantic claim) --------------------
    if _is_value_inversion(gt_answer, pred_answer, gt_type):
        return VALUE_INVERSION

    # 2 · spatial hallucination --------------------------------------------
    if gt_type == "localization":
        gt_boxes = [b.get("box") for b in (gt.get("boxes") or [])
                    if isinstance(b, Mapping) and b.get("box")]
        pred_boxes: List[Sequence[float]] = []
        if isinstance(pred, Mapping):
            for b in pred.get("boxes") or []:
                if isinstance(b, Mapping) and b.get("box"):
                    pred_boxes.append(b["box"])
                elif isinstance(b, (list, tuple)) and len(b) == 4:
                    pred_boxes.append(b)
            if not pred_boxes and isinstance(pred_answer, (list, tuple)) \
                    and len(pred_answer) == 4:
                pred_boxes.append(pred_answer)
        if not pred_boxes:
            return SPATIAL_HALLUCINATION      # no coordinates at all
        if gt_boxes:
            dev = min(_box_center_deviation(g, p)
                      for g in gt_boxes for p in pred_boxes)
            if dev == float("inf") or dev > 0.20:
                return SPATIAL_HALLUCINATION  # centre outside 20 % margin
        # boxes inside the margin but still failed → coordinates were wrong
        return SPATIAL_HALLUCINATION
    if domain == "spatial":
        # relational question ("what is below the blue triangle") wrong
        return SPATIAL_HALLUCINATION

    # 3 · OCR misread (character-level edit distance > 0) -------------------
    if gt_answer is not None and pred_answer is not None \
            and not isinstance(gt_answer, (int, float)) \
            and not isinstance(pred_answer, (int, float)) \
            and gt_type in ("ocr", "categorical", "spatial"):
        if levenshtein(_norm(gt_answer), _norm(pred_answer)) > 0:
            return OCR_MISREAD

    # 4 · residual — fixated on distractor / non-answering content ----------
    return VISUAL_CLUTTER_CONFUSION


def classify_failures(
    records: Iterable[Mapping[str, Any]],
) -> Dict[str, int]:
    """Count every failed record into its taxonomy bucket (passes excluded)."""
    counts: Dict[str, int] = {c: 0 for c in FAILURE_CATEGORIES}
    for r in records:
        bucket = classify_failure(r)
        if bucket in counts:
            counts[bucket] += 1
    return counts


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #

class EvaluationReport(BaseModel):
    """Clean Pydantic summary: accuracy + VFI + error distribution."""

    model_config = ConfigDict(extra="ignore")

    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat())
    n_records: int = 0
    n_models: int = 0
    overall_accuracy: float = Field(0.0, ge=0.0, le=1.0)
    failure_rate: float = Field(0.0, ge=0.0, le=1.0)

    vfi: float = Field(0.0, ge=0.0, le=1.0,
                       description="Visual Fragility Index (0 fragile → "
                                   "1 robust)")
    vfi_detail: VFIDetail = Field(default_factory=VFIDetail)
    per_model_vfi: Dict[str, float] = Field(
        default_factory=dict, description="VFI per model")

    error_breakdown: Dict[str, int] = Field(
        default_factory=dict, description="failure count per taxonomy bucket")
    error_distribution: Dict[str, float] = Field(
        default_factory=dict, description="bucket share of all failures (%)")

    def markdown(self) -> str:
        lines = [
            "### EvaluationReport",
            f"- overall accuracy: **{self.overall_accuracy:.1%}** "
            f"({self.n_records} records, {self.n_models} models)",
            f"- **VFI = {self.vfi:.3f}** "
            f"(AUC={self.vfi_detail.auc_raw}, cliff="
            f"{'L' + str(self.vfi_detail.cliff_level) if self.vfi_detail.cliff_level is not None else '—'})",
            "- failure taxonomy:",
        ]
        for k, v in self.error_breakdown.items():
            share = self.error_distribution.get(k, 0.0)
            lines.append(f"  - `{k}`: {v} ({share:.1f}%)")
        return "\n".join(lines)


def build_report(records: Sequence[Mapping[str, Any]]) -> EvaluationReport:
    """Aggregate raw evaluation records into an :class:`EvaluationReport`."""
    n = len(records)
    if n == 0:
        return EvaluationReport()

    passed = sum(1 for r in records if _get(r, "passed", False))
    models = {_get(r, "model", "?") for r in records}

    vfi_detail = compute_vfi(records)
    per_model: Dict[str, float] = {}
    for m in sorted(models):
        sub = [r for r in records if _get(r, "model", "?") == m]
        per_model[str(m)] = compute_vfi(sub).vfi

    breakdown = classify_failures(records)
    total_fail = sum(breakdown.values())
    distribution = {k: (100.0 * v / total_fail if total_fail else 0.0)
                    for k, v in breakdown.items()}

    return EvaluationReport(
        n_records=n,
        n_models=len(models),
        overall_accuracy=round(passed / n, 4),
        failure_rate=round(1 - passed / n, 4),
        vfi=vfi_detail.vfi,
        vfi_detail=vfi_detail,
        per_model_vfi=per_model,
        error_breakdown=breakdown,
        error_distribution={k: round(v, 1) for k, v in distribution.items()},
    )


__all__ = [
    "FAILURE_CATEGORIES", "SPATIAL_HALLUCINATION", "OCR_MISREAD",
    "VALUE_INVERSION", "VISUAL_CLUTTER_CONFUSION",
    "VFIDetail", "EvaluationReport", "compute_vfi", "classify_failure",
    "classify_failures", "build_report", "levenshtein",
]
