"""
OmniStress-VLM :: fuzzer.visual_fuzzer
======================================

**Minimal Perturbation to Failure** — a gradient-free adversarial search loop
that finds the *smallest* visual distortion at which a target VLM flips from
a correct answer to a hallucination.

The loop
--------
1. Start from a programmatic image + verified question the model answers
   **correctly** at severity 0 (baseline gate — if it can't answer the clean
   image, there is nothing to fuzz).
2. Binary-search severity ``s ∈ [0, 1]`` across three perturbation axes:

   ==============  ==========================================
   axis            mapping at severity *s*
   ==============  ==========================================
   ``noise``       Gaussian σ = s · σ_max  (pixel stddev)
   ``contrast``    α = 1 − s · (1 − α_min)
   ``distractors`` N = round(s · N_max) clutter marks
   ``combined``    all three scaled together (primary search)
   ==============  ==========================================

3. Each evaluation perturbs the image, calls ``answer_fn`` and grades the
   reply with the *same deterministic engine* used by the benchmark
   (:func:`evaluator.grading.grade`).  The first incorrect answer stops that
   axis' search.
4. The **Robustness Index** ``R ∈ [0, 100]`` is the largest severity the
   model *provably tolerated* (last correct step):

   * ``R = 0``   → failed on the clean image (baseline gate)
   * ``R = 10``  → minor noise already caused a hallucination
   * ``R = 100`` → survived maximum distortion on every searched axis

The search is deterministic (seeded), gradient-free, and each step is
reported through an optional ``on_step`` callback so the dashboard can
animate the search live and display the exact failing frame.

Usage::

    from fuzzer import MinimalPerturbationFuzzer, build_answer_fn

    fn = build_answer_fn(sample, "gpt-4o", demo=True)
    fz = MinimalPerturbationFuzzer(sample, fn, seed=7)
    result = fz.fuzz(axes=("combined", "noise", "contrast", "distractors"))
    print(result.robustness_index, result.first_failure)
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from evaluator.grading import grade
from evaluator.schemas import parse_response

# --------------------------------------------------------------------------- #
# perturbation axes
# --------------------------------------------------------------------------- #

#: axis name → (sigma_max px, alpha_min, distractor_max N)
AXIS_PROFILES: Dict[str, Dict[str, float]] = {
    "noise":       {"sigma_max": 60.0, "alpha_min": 1.00, "n_max": 0},
    "contrast":    {"sigma_max": 0.0,  "alpha_min": 0.15, "n_max": 0},
    "distractors": {"sigma_max": 0.0,  "alpha_min": 1.00, "n_max": 60},
    "combined":    {"sigma_max": 60.0, "alpha_min": 0.15, "n_max": 60},
}

AXIS_TITLES = {
    "noise": "Noise injection (σ)",
    "contrast": "Contrast attenuation (α)",
    "distractors": "Distractor density (N)",
    "combined": "Combined severity",
}


def _rng(seed: int, *parts: Any) -> random.Random:
    h = hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()
    return random.Random(int(h[:16], 16) ^ (seed & 0xFFFFFFFF))


def add_distractors(img: Image.Image, n: int, rng: random.Random,
                    protect: Optional[Sequence[Sequence[float]]] = None
                    ) -> Image.Image:
    """Paint exactly ``n`` distractor marks (delegates to stress_layer)."""
    from stress_layer.distractor import add_clutter
    if n <= 0:
        return img
    return add_clutter(img, rng, intensity=1.0, protect=protect, marks=n)


def perturb(image: Image.Image, axis: str, severity: float,
            seed: int = 0, protect: Optional[Sequence[Sequence[float]]] = None
            ) -> Tuple[Image.Image, Dict[str, Any]]:
    """Apply axis ``axis`` at normalized severity ``s ∈ [0, 1]``.

    Deterministic for ``(image, axis, severity, seed)``.  Returns the
    perturbed image plus the concrete parameter dict (σ, α, N) used.
    """
    if axis not in AXIS_PROFILES:
        raise ValueError(f"unknown axis {axis!r}; known {sorted(AXIS_PROFILES)}")
    s = float(min(1.0, max(0.0, severity)))
    prof = AXIS_PROFILES[axis]
    sigma = s * prof["sigma_max"]
    alpha = 1.0 - s * (1.0 - prof["alpha_min"])
    n = int(round(s * prof["n_max"]))

    img = image.convert("RGB")
    ops: List[str] = []

    # 1) contrast attenuation
    if alpha < 0.999:
        img = ImageEnhance.Contrast(img).enhance(alpha)
        img = ImageEnhance.Color(img).enhance(0.35 + 0.65 * alpha)
        ops.append(f"contrast α={alpha:.2f}")

    # 2) gaussian noise (σ on the 0–255 pixel scale)
    if sigma > 0.05:
        arr = np.asarray(img, dtype=np.float32)
        noise = np.random.default_rng(
            int(hashlib.sha1(f"{seed}|{axis}|{s:.4f}".encode())
                .hexdigest()[:8], 16)).normal(0.0, sigma, arr.shape[:2])
        arr = np.clip(arr + noise[:, :, None], 0, 255)
        img = Image.fromarray(arr.astype(np.uint8), "RGB")
        ops.append(f"gaussian σ={sigma:.1f}")

    # 3) distractors (masked away from GT boxes so labels stay valid)
    if n > 0:
        img = add_distractors(img, n, _rng(seed, axis, round(s, 4)), protect)
        ops.append(f"distractors N={n}")

    return img, {"axis": axis, "severity": round(s, 4), "sigma": round(sigma, 2),
                 "alpha": round(alpha, 3), "n_distractors": n, "ops": ops}


# --------------------------------------------------------------------------- #
# data structures
# --------------------------------------------------------------------------- #

@dataclass
class FuzzStep:
    """One evaluated point of the search."""

    axis: str
    severity: float
    sigma: float
    alpha: float
    n_distractors: int
    correct: bool
    answer: str
    expected: str
    error_type: str = "NONE"
    latency_ms: float = 0.0
    elapsed_ms: float = 0.0
    image: Optional[Image.Image] = field(default=None, repr=False)

    def summary(self) -> Dict[str, Any]:
        d = asdict(self)
        d.pop("image", None)
        return d


@dataclass
class AxisSearchResult:
    axis: str
    found_failure: bool
    last_correct: float          # largest tolerated severity
    first_fail: Optional[float]  # smallest failing severity
    robustness: float            # 0–100 for this axis
    steps: List[FuzzStep] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["steps"] = [s.summary() for s in self.steps]
        return d


@dataclass
class FuzzResult:
    """Full output of one fuzzing run."""

    task_id: str
    model: str
    baseline_correct: bool
    status: str                  # ok | baseline_incorrect | no_failure
    robustness_index: float      # R ∈ [0, 100]  (primary)
    per_axis: Dict[str, AxisSearchResult] = field(default_factory=dict)
    first_failure: Optional[FuzzStep] = None
    total_calls: int = 0
    wall_time_s: float = 0.0
    notes: str = ""

    @property
    def failing_axis(self) -> Optional[str]:
        if not self.per_axis or self.first_failure is None:
            return None
        return self.first_failure.axis

    def as_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "model": self.model,
            "baseline_correct": self.baseline_correct,
            "status": self.status,
            "robustness_index": self.robustness_index,
            "failing_axis": self.failing_axis,
            "per_axis": {k: v.as_dict() for k, v in self.per_axis.items()},
            "first_failure": (self.first_failure.summary()
                              if self.first_failure else None),
            "total_calls": self.total_calls,
            "wall_time_s": round(self.wall_time_s, 3),
            "notes": self.notes,
        }

    def markdown(self) -> str:
        lines = [
            f"## Robustness report — {self.model} · {self.task_id}",
            "",
            f"- **Robustness Index R = {self.robustness_index:.1f} / 100**",
            f"- status: `{self.status}` · baseline correct: "
            f"`{self.baseline_correct}` · model calls: {self.total_calls}",
        ]
        if self.first_failure:
            f = self.first_failure
            lines += [
                f"- first failure at **severity {f.severity:.3f}** on axis "
                f"`{f.axis}` (σ={f.sigma:.1f}, α={f.alpha:.2f}, "
                f"N={f.n_distractors})",
                f"- model answered `{f.answer}` — expected `{f.expected}` "
                f"→ `{f.error_type}`",
            ]
        for axis, res in self.per_axis.items():
            mark = "✗" if res.found_failure else "✓"
            lines.append(f"- {mark} `{axis}`: R={res.robustness:.0f} "
                         f"({len(res.steps)} evaluations)")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# answer functions
# --------------------------------------------------------------------------- #

AnswerFn = Callable[[Image.Image, str], str]


def build_answer_fn(sample: Any, model_key: str, demo: bool = True,
                    timeout_s: float = 40.0) -> AnswerFn:
    """Return ``answer_fn(image, question) -> raw_text`` for a model.

    * ``demo=True``  → deterministic simulated VLM (presentation-safe; the
      same task + model always flips at the same severity).
    * ``demo=False`` → live API call via the existing provider transport;
      any API error raises so the caller can fall back.
    """
    gt = sample.ground_truth
    if demo:
        return _demo_answer_fn(sample, model_key)
    return _live_answer_fn(sample, model_key, timeout_s=timeout_s)


def _plausible_wrong(rng: random.Random, gt: Dict[str, Any]) -> Tuple[str, str]:
    """Believable wrong answer (never random garbage)."""
    at = gt.get("answer_type", "categorical")
    ans = gt.get("answer")
    if at in ("numerical", "counting"):
        try:
            v = float(ans)
            if at == "counting":
                wrong: Any = max(0, int(v) + rng.choice([-2, -1, 1, 1, 2]))
            else:
                # guarantee the error leaves the tolerance window
                # (allowed = max(abs_tol, rel_tol·|v|)) — otherwise a
                # "wrong" answer would still grade as correct
                tol = gt.get("tolerance", {}) or {}
                allowed = max(float(tol.get("abs", 0.0)),
                              float(tol.get("rel", 0.02)) * abs(v), 1e-9)
                step = allowed * rng.uniform(2.5, 6.0) + 1e-6
                wrong = round(v + step * rng.choice([-1.0, 1.0]), 4)
            return (json.dumps({"answer": wrong, "confidence": 0.4,
                                "reasoning": "misread axis / off-by-one"}),
                    "CALCULATION_ERROR")
        except (TypeError, ValueError):
            pass
    if at == "localization":
        boxes = [b["box"] for b in gt.get("boxes", []) if b.get("role") == "target"] \
            or [b["box"] for b in gt.get("boxes", [])]
        if boxes:
            x1, y1, x2, y2 = boxes[0]
            # offset far enough that IoU < 0.5 for any box size
            w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
            dx = rng.choice([-1, 1]) * (w * rng.uniform(0.8, 1.6) + 40)
            dy = rng.choice([-1, 1]) * (h * rng.uniform(0.8, 1.6) + 30)
            box = [round(x1 + dx, 1), round(y1 + dy, 1),
                   round(x2 + dx, 1), round(y2 + dy, 1)]
            return (json.dumps({"answer": box, "boxes": [{"box": box}],
                                "confidence": 0.35,
                                "reasoning": "attended to the salient region"}),
                    "LOCALIZATION_ERROR")
    if at == "ocr":
        return (json.dumps({"answer": rng.choice(["####", "—", "n/a", "7?"]),
                            "confidence": 0.3,
                            "reasoning": "glyph boundaries unreadable"}),
                "OCR_FAILURE")
    if at == "counting":
        return (json.dumps({"answer": rng.randint(0, 9), "confidence": 0.3,
                            "reasoning": "crowded scene, lost track"}),
                "COUNTING_ERROR")
    syn = gt.get("accepted_synonyms") or []
    pool = [w for w in ("unknown", "unclear", "none", "the other one")
            if w not in syn]
    return (json.dumps({"answer": rng.choice(pool) if pool else "unknown",
                        "confidence": 0.25,
                        "reasoning": "no grounded evidence at this severity"}),
            "SPATIAL_HALLUCINATION")


def _demo_answer_fn(sample: Any, model_key: str) -> AnswerFn:
    """Deterministic simulated VLM with a plausible per-model robustness.

    The failure threshold is derived from a stable hash of
    ``(model, task_id, axis)`` so the same demo always breaks at the same
    frame, while stronger models tolerate more distortion on average.
    """
    gt = sample.ground_truth
    task_id = getattr(sample, "task_id", "task")
    domain = getattr(sample, "domain", "charts")

    # per-model base skill (mirrors evaluator.runner._MOCK_PROFILES intent)
    base = {"gpt-4o": 0.74, "gpt-4o-mini": 0.58, "claude-3.5-sonnet": 0.70,
            "gemini-1.5-pro": 0.62, "llava-1.6-7b": 0.30,
            "qwen2-vl-7b": 0.36}.get(model_key, 0.60)
    # domain biases: OCR/graphics degrade faster than layout
    bias = {"ocr": -0.14, "charts": -0.06, "spatial": -0.04, "ui": 0.03}\
        .get(domain, 0.0)
    # axis fragility: noise is hardest, distractors matter most for OCR
    axis_bias = {"noise": -0.10, "contrast": -0.06, "distractors": -0.08,
                 "combined": -0.14}

    def answer_fn(image: Image.Image, question: str,
                  severity: float = 0.0, axis: str = "combined") -> str:
        thr = base + bias + axis_bias.get(axis, 0.0)
        thr += (_hash_unit(task_id, model_key, axis) - 0.5) * 0.18
        thr = min(0.97, max(0.06, thr))
        if severity < thr:
            payload = {"answer": gt.get("answer"), "confidence":
                       round(min(0.97, 0.55 + severity * 0.4), 2),
                       "reasoning": "values read directly from the stimulus"}
            return json.dumps(payload)
        rng = _rng(7, task_id, model_key, axis, round(severity, 3))
        text, _err = _plausible_wrong(rng, gt)
        return text

    return answer_fn


def _hash_unit(*parts: Any) -> float:
    h = hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def _live_answer_fn(sample: Any, model_key: str,
                    timeout_s: float = 40.0) -> AnswerFn:
    """Live API answer function (OpenAI / Anthropic / Google / OpenRouter)."""
    import asyncio

    import httpx

    from evaluator.runner import PROMPT_TEMPLATE, model_spec_from_env

    spec = model_spec_from_env(model_key)
    key = spec.key
    if not key:
        raise RuntimeError(f"missing API key env {spec.api_key_env}")

    def answer_fn(image: Image.Image, question: str,
                  severity: float = 0.0, axis: str = "combined") -> str:
        import base64
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        uri = ("data:image/png;base64,"
               + base64.b64encode(buf.getvalue()).decode())
        text = PROMPT_TEMPLATE.format(question=question)

        async def _call() -> str:
            if spec.provider == "anthropic":
                payload = {"model": spec.model_id, "max_tokens": spec.max_tokens,
                           "temperature": 0.0,
                           "messages": [{"role": "user", "content": [
                               {"type": "image", "source": {
                                   "type": "base64", "media_type": "image/png",
                                   "data": uri.split(",", 1)[1]}},
                               {"type": "text", "text": text}]}]}
                headers = {"x-api-key": key,
                           "anthropic-version": "2023-06-01"}
                url = f"{spec.base_url.rstrip('/')}/messages"
            else:  # openai-compatible (openai + openrouter)
                payload = {"model": spec.model_id, "temperature": 0.0,
                           "max_tokens": spec.max_tokens,
                           "messages": [{"role": "user", "content": [
                               {"type": "text", "text": text},
                               {"type": "image_url", "image_url": {
                                   "url": uri, "detail": "high"}}]}]}
                headers = {"Authorization": f"Bearer {key}"}
                url = f"{spec.base_url.rstrip('/')}/chat/completions"
            async with httpx.AsyncClient(
                    timeout=httpx.Timeout(timeout_s, connect=10.0)) as client:
                r = await client.post(url, json=payload, headers=headers)
                r.raise_for_status()
                data = r.json()
            if spec.provider == "anthropic":
                return "".join(b.get("text", "") for b in data["content"]
                               if b.get("type") == "text")
            return data["choices"][0]["message"]["content"] or ""

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(_call())
        # already inside a loop → run in a fresh thread
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            return ex.submit(lambda: asyncio.run(_call())).result()

    return answer_fn


# --------------------------------------------------------------------------- #
# the search
# --------------------------------------------------------------------------- #

class MinimalPerturbationFuzzer:
    """Gradient-free binary search for the first failing perturbation.

    Parameters
    ----------
    sample:
        A ``TaskSample`` (image + question + verified ground truth).
    answer_fn:
        ``fn(image, question, severity=..., axis=...) -> raw_text``.  The
        extra keyword arguments are optional — live functions that ignore
        them still work (``**kwargs``-style signatures).
    on_step:
        Optional callback invoked after every evaluation with the
        :class:`FuzzStep` (including the perturbed image) — used by the
        Streamlit UI to animate the search live.
    max_steps:
        Binary-search depth per axis (8 → resolution 1/256 ≈ 0.4 %).
    """

    def __init__(self, sample: Any, answer_fn: AnswerFn, *,
                 seed: int = 0, max_steps: int = 8,
                 on_step: Optional[Callable[[FuzzStep], None]] = None,
                 keep_images: bool = True) -> None:
        self.sample = sample
        self.answer_fn = answer_fn
        self.seed = int(seed)
        self.max_steps = int(max_steps)
        self.on_step = on_step
        self.keep_images = bool(keep_images)
        self.calls = 0
        self._cache: Dict[Tuple[str, float], FuzzStep] = {}
        gt = getattr(sample, "ground_truth", {}) or {}
        self.gt = gt
        self.protect = [b["box"] for b in gt.get("boxes", [])]

    # -- one evaluation --------------------------------------------------- #
    def _evaluate(self, axis: str, severity: float) -> FuzzStep:
        key = (axis, round(severity, 6))
        if key in self._cache:
            return self._cache[key]

        t0 = time.perf_counter()
        img, params = perturb(self.sample.image, axis, severity,
                              seed=self.seed, protect=self.protect)
        question = self.sample.question
        try:
            raw = self._call(img, question, severity, axis)
        except Exception as exc:  # API failure → report, don't fabricate
            raw = json.dumps({"answer": "__API_ERROR__",
                              "error": f"{type(exc).__name__}: {exc}"})
        self.calls += 1
        response, parse_err = parse_response(
            raw, self.gt.get("answer_type", "categorical"))
        result = grade(self.gt, response,
                       domain=getattr(self.sample, "domain", ""),
                       parse_error=parse_err, raw_output=raw,
                       stress_level=0)
        step = FuzzStep(
            axis=axis, severity=round(severity, 4),
            sigma=params["sigma"], alpha=params["alpha"],
            n_distractors=params["n_distractors"],
            correct=result.passed,
            answer=str(response.answer) if response else "",
            expected=str(self.gt.get("answer")),
            error_type=result.error_type,
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
            image=img if self.keep_images else None,
        )
        self._cache[key] = step
        if self.on_step is not None:
            try:
                self.on_step(step)
            except Exception:  # UI callbacks must never kill the search
                pass
        return step

    def _call(self, img: Image.Image, question: str,
              severity: float, axis: str) -> str:
        try:
            return self.answer_fn(img, question, severity=severity, axis=axis)
        except TypeError:
            # plain fn(image, question) signature
            return self.answer_fn(img, question)

    # -- baseline gate ----------------------------------------------------- #
    def verify_baseline(self) -> FuzzStep:
        """Severity-0 evaluation — the model must be correct to proceed."""
        return self._evaluate("combined", 0.0)

    # -- binary search on one axis ----------------------------------------- #
    def search_axis(self, axis: str, baseline_ok: bool) -> AxisSearchResult:
        if not baseline_ok:
            return AxisSearchResult(axis=axis, found_failure=True,
                                    last_correct=0.0, first_fail=0.0,
                                    robustness=0.0, steps=[])

        # probe the extreme: if it survives, nothing to find on this axis
        hi_step = self._evaluate(axis, 1.0)
        if hi_step.correct:
            return AxisSearchResult(axis=axis, found_failure=False,
                                    last_correct=1.0, first_fail=None,
                                    robustness=100.0,
                                    steps=[hi_step])

        lo, hi = 0.0, 1.0            # lo correct, hi failing (invariant)
        last_correct, first_fail = 0.0, 1.0
        steps: List[FuzzStep] = [hi_step]
        for _ in range(self.max_steps):
            mid = (lo + hi) / 2.0
            step = self._evaluate(axis, mid)
            steps.append(step)
            if step.correct:
                lo, last_correct = mid, mid
            else:
                hi, first_fail = mid, mid
            if hi - lo < 1e-3:
                break
        robust = round(100.0 * last_correct, 1)
        return AxisSearchResult(axis=axis, found_failure=True,
                                last_correct=round(last_correct, 4),
                                first_fail=round(first_fail, 4),
                                robustness=robust, steps=steps)

    # -- full run ----------------------------------------------------------- #
    def fuzz(self, axes: Sequence[str] = ("combined",)) -> FuzzResult:
        t_start = time.perf_counter()
        self.calls = 0
        self._cache.clear()

        baseline = self.verify_baseline()
        if not baseline.correct:
            return FuzzResult(
                task_id=getattr(self.sample, "task_id", "?"),
                model=getattr(self, "model", "?"),
                baseline_correct=False, status="baseline_incorrect",
                robustness_index=0.0, per_axis={}, first_failure=baseline,
                total_calls=self.calls,
                wall_time_s=time.perf_counter() - t_start,
                notes="Model could not answer the clean image — nothing to "
                      "fuzz (R = 0 by definition).")

        per_axis: Dict[str, AxisSearchResult] = {}
        first_failure: Optional[FuzzStep] = None
        first_fail_sev = 2.0
        for axis in axes:
            res = self.search_axis(axis, baseline_ok=True)
            per_axis[axis] = res
            if res.found_failure and res.first_fail is not None \
                    and res.first_fail < first_fail_sev:
                first_fail_sev = res.first_fail
                for st in res.steps:
                    if not st.correct and st.severity == res.first_fail:
                        first_failure = st
                        break

        # primary R: combined axis if searched, else the *worst* axis
        if "combined" in per_axis:
            primary = per_axis["combined"].robustness
        elif per_axis:
            primary = min(r.robustness for r in per_axis.values())
        else:
            primary = 100.0

        status = "ok" if first_failure else "no_failure"
        notes = ("First failure found — see failing frame." if first_failure
                 else "Survived maximum severity on every searched axis.")
        return FuzzResult(
            task_id=getattr(self.sample, "task_id", "?"),
            model=getattr(self, "model", "?"),
            baseline_correct=True, status=status,
            robustness_index=round(primary, 1), per_axis=per_axis,
            first_failure=first_failure, total_calls=self.calls,
            wall_time_s=time.perf_counter() - t_start, notes=notes)


def fuzz_models(sample: Any, model_keys: Sequence[str], *,
                demo: bool = True, axes: Sequence[str] = ("combined",),
                seed: int = 0, on_step: Optional[Callable[[FuzzStep], None]] = None
                ) -> Dict[str, FuzzResult]:
    """Fuzz the same task across several models (robustness comparison)."""
    out: Dict[str, FuzzResult] = {}
    for mk in model_keys:
        fn = build_answer_fn(sample, mk, demo=demo)
        fz = MinimalPerturbationFuzzer(sample, fn, seed=seed, on_step=on_step)
        fz.model = mk
        out[mk] = fz.fuzz(axes=axes)
    return out


__all__ = [
    "AXIS_PROFILES", "AXIS_TITLES", "FuzzStep", "AxisSearchResult",
    "FuzzResult", "MinimalPerturbationFuzzer", "perturb", "add_distractors",
    "build_answer_fn", "fuzz_models",
]
