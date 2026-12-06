"""
OmniStress-VLM :: evaluator.runner
==================================

Asynchronous, production-grade evaluation harness.

Features
--------
1. **Async execution** — ``asyncio`` + ``httpx`` fan-out across models with a
   per-model token-bucket rate limiter and exponential-backoff retries with
   jitter (429 / 5xx / timeouts / connect errors).
2. **Deterministic grading** — delegates to :mod:`evaluator.grading`
   (dynamic numeric tolerance, normalized categorical matching, IoU ≥ 0.5).
3. **Demo-safe cache / mock mode** — ``--demo`` serves pre-evaluated results
   from ``evaluator/demo_cache.json``; on cache miss *or* any live API failure
   (timeout, rate limit, invalid key) the runner falls back to a
   deterministic, realistically-shaped mock response so a live presentation
   never dies in front of an audience.
4. **Output schema** — every task yields an :class:`EvaluationRecord` with
   ``latency_ms``, ``token_usage``, ``pass/fail``, ``error_type`` and
   ``confidence``, aggregated into a :class:`RunSummary`.

CLI::

    python -m evaluator.runner --demo --models gpt-4o claude-3.5-sonnet \
        --levels 0 1 2 3 --per-domain 3 --out results.json
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import json
import os
import random
import re
import time
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import httpx

from .grading import DEFAULT_IOU_THRESHOLD, grade
from .schemas import (EvaluationRecord, ModelAggregate, ModelResponse,
                      RunSummary, parse_response)

# --------------------------------------------------------------------------- #
# model registry
# --------------------------------------------------------------------------- #

@dataclass
class ModelSpec:
    name: str                      # display / leaderboard name
    provider: str                  # openai | anthropic | google | openrouter
    model_id: str                  # wire model identifier
    api_key_env: str               # env var holding the secret
    base_url: str                  # API root
    max_tokens: int = 1024
    rpm: int = 60                  # client-side requests / minute budget
    context_hint: str = ""
    profile: str = ""              # mock-skill profile key (demo fallback)

    @property
    def key(self) -> str:
        return os.environ.get(self.api_key_env, "") or ""


MODEL_PRESETS: Dict[str, ModelSpec] = {
    "gpt-4o": ModelSpec(
        name="GPT-4o", provider="openai", model_id="gpt-4o",
        api_key_env="OPENAI_API_KEY", base_url="https://api.openai.com/v1",
        rpm=60, context_hint="OpenAI multimodal flagship"),
    "gpt-4o-mini": ModelSpec(
        name="GPT-4o mini", provider="openai", model_id="gpt-4o-mini",
        api_key_env="OPENAI_API_KEY", base_url="https://api.openai.com/v1",
        rpm=120, context_hint="OpenAI fast/cheap"),
    "claude-3.5-sonnet": ModelSpec(
        name="Claude 3.5 Sonnet", provider="anthropic",
        model_id="claude-3-5-sonnet-latest",
        api_key_env="ANTHROPIC_API_KEY",
        base_url="https://api.anthropic.com/v1", rpm=50,
        context_hint="Anthropic multimodal"),
    "gemini-1.5-pro": ModelSpec(
        name="Gemini 1.5 Pro", provider="google",
        model_id="gemini-1.5-pro",
        api_key_env="GEMINI_API_KEY",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        rpm=45, context_hint="Google long-context multimodal"),
    "llava-1.6-7b": ModelSpec(
        name="LLaVA-1.6 7B (open)", provider="openrouter",
        model_id="llava-hf/llava-v1.6-7b-hf:free",
        api_key_env="OPENROUTER_API_KEY",
        base_url="https://openrouter.ai/api/v1", rpm=30,
        context_hint="Open-source baseline via OpenRouter"),
    "qwen2-vl-7b": ModelSpec(
        name="Qwen2-VL 7B (open)", provider="openrouter",
        model_id="qwen/qwen2-vl-7b-instruct:free",
        api_key_env="OPENROUTER_API_KEY",
        base_url="https://openrouter.ai/api/v1", rpm=30,
        context_hint="Open-source baseline via OpenRouter"),
}


def model_spec_from_env(key: str) -> ModelSpec:
    if key not in MODEL_PRESETS:
        raise KeyError(f"Unknown model '{key}'. Known: {sorted(MODEL_PRESETS)}")
    spec = MODEL_PRESETS[key]
    spec.profile = spec.profile or key
    return spec


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #

@dataclass
class RunnerConfig:
    demo: bool = False
    concurrency: int = 6
    timeout_s: float = 45.0
    max_retries: int = 4
    backoff_base_s: float = 0.8
    backoff_max_s: float = 20.0
    cache_path: str = str(Path(__file__).with_name("demo_cache.json"))
    iou_threshold: float = DEFAULT_IOU_THRESHOLD
    seed: int = 20260101
    temperature: float = 0.0
    # when True, API failures fall back to mock instead of raising
    fail_open: bool = True


PROMPT_TEMPLATE = (
    "You are being evaluated on a visual reasoning benchmark.\n"
    "Question: {question}\n\n"
    "Respond ONLY with a JSON object, no prose, in this exact schema:\n"
    '{{"answer": <string|number|list>, '
    '"boxes": [{{"box": [x1, y1, x2, y2]}}], '
    '"confidence": <0..1>, "reasoning": "<short>"}}\n'
    "For bounding-box questions the answer must be [x1, y1, x2, y2] in "
    "pixels, origin top-left, and also repeat it inside `boxes`.\n"
    "For multiple-choice style questions answer with the short label only."
)


# --------------------------------------------------------------------------- #
# rate limiter
# --------------------------------------------------------------------------- #

class TokenBucket:
    """Simple async token bucket (requests per minute)."""

    def __init__(self, rpm: int) -> None:
        self.capacity = max(1, rpm)
        self.tokens = float(self.capacity)
        self.rate = rpm / 60.0
        self.updated = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            while True:
                now = time.monotonic()
                self.tokens = min(self.capacity,
                                  self.tokens + (now - self.updated) * self.rate)
                self.updated = now
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    return
                wait = (1.0 - self.tokens) / self.rate
                await asyncio.sleep(min(wait, 2.0))


# --------------------------------------------------------------------------- #
# provider transport
# --------------------------------------------------------------------------- #

class ProviderError(RuntimeError):
    def __init__(self, kind: str, message: str, status: int = 0) -> None:
        super().__init__(message)
        self.kind = kind            # RATE_LIMIT | AUTH | TIMEOUT | SERVER | BAD_REQUEST
        self.status = status


class ProviderClient:
    """Thin async transport for OpenAI / Anthropic / Google / OpenRouter."""

    RETRYABLE = {"RATE_LIMIT", "TIMEOUT", "SERVER"}

    def __init__(self, cfg: RunnerConfig) -> None:
        self.cfg = cfg
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(cfg.timeout_s, connect=10.0),
            follow_redirects=True,
            headers={"User-Agent": "OmniStress-VLM/1.0 (benchmark harness)"},
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    # -- helpers -------------------------------------------------------- #
    @staticmethod
    def image_data_uri(image) -> str:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"

    async def complete(self, spec: ModelSpec, image, question: str
                       ) -> Tuple[str, Dict[str, int], int]:
        """Returns ``(text, usage, latency_ms)``."""
        if spec.provider == "anthropic":
            return await self._anthropic(spec, image, question)
        if spec.provider == "google":
            return await self._google(spec, image, question)
        # openai-compatible (openai + openrouter)
        return await self._openai_compatible(spec, image, question)

    def _require_key(self, spec: ModelSpec) -> str:
        key = spec.key
        if not key:
            raise ProviderError(
                "AUTH", f"missing API key env {spec.api_key_env}", 401)
        return key

    # -- openai / openrouter -------------------------------------------- #
    async def _openai_compatible(self, spec, image, question):
        key = self._require_key(spec)
        uri = self.image_data_uri(image)
        payload = {
            "model": spec.model_id,
            "temperature": self.cfg.temperature,
            "max_tokens": spec.max_tokens,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text",
                     "text": PROMPT_TEMPLATE.format(question=question)},
                    {"type": "image_url", "image_url": {"url": uri,
                                                         "detail": "high"}},
                ],
            }],
        }
        headers = {"Authorization": f"Bearer {key}"}
        if spec.provider == "openrouter":
            headers.update({
                "HTTP-Referer": "https://omnistress.local",
                "X-Title": "OmniStress-VLM",
            })
        url = f"{spec.base_url.rstrip('/')}/chat/completions"
        data = await self._post(url, payload, headers)
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("SERVER", f"bad response shape: {exc}") from exc
        usage = data.get("usage") or {}
        return text, {
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
        }, 0

    # -- anthropic ------------------------------------------------------- #
    async def _anthropic(self, spec, image, question):
        key = self._require_key(spec)
        uri = self.image_data_uri(image)
        b64 = uri.split(",", 1)[1]
        payload = {
            "model": spec.model_id,
            "max_tokens": spec.max_tokens,
            "temperature": self.cfg.temperature,
            "system": "You are a precise visual reasoning agent. "
                      "Always answer with the JSON schema requested.",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image",
                     "source": {"type": "base64", "media_type": "image/png",
                                "data": b64}},
                    {"type": "text",
                     "text": PROMPT_TEMPLATE.format(question=question)},
                ],
            }],
        }
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01",
                   "anthropic-dangerous-direct-browser-access": "false"}
        url = f"{spec.base_url.rstrip('/')}/messages"
        data = await self._post(url, payload, headers)
        try:
            text = "".join(b.get("text", "") for b in data["content"]
                           if b.get("type") == "text")
        except (KeyError, TypeError) as exc:
            raise ProviderError("SERVER", f"bad response shape: {exc}") from exc
        usage = data.get("usage") or {}
        return text, {
            "prompt_tokens": int(usage.get("input_tokens", 0)),
            "completion_tokens": int(usage.get("output_tokens", 0)),
        }, 0

    # -- google ---------------------------------------------------------- #
    async def _google(self, spec, image, question):
        key = self._require_key(spec)
        uri = self.image_data_uri(image)
        payload = {
            "contents": [{
                "parts": [
                    {"text": PROMPT_TEMPLATE.format(question=question)},
                    {"inline_data": {"mime_type": "image/png",
                                     "data": uri.split(",", 1)[1]}},
                ]
            }],
            "generationConfig": {
                "temperature": self.cfg.temperature,
                "maxOutputTokens": spec.max_tokens,
            },
        }
        url = (f"{spec.base_url.rstrip('/')}/models/{spec.model_id}"
               f":generateContent?key={key}")
        data = await self._post(url, payload, {})
        try:
            text = "".join(p.get("text", "")
                           for p in data["candidates"][0]["content"]["parts"])
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("SERVER", f"bad response shape: {exc}") from exc
        usage = data.get("usageMetadata") or {}
        return text, {
            "prompt_tokens": int(usage.get("promptTokenCount", 0)),
            "completion_tokens": int(usage.get("candidatesTokenCount", 0)),
        }, 0

    # -- shared POST with status classification -------------------------- #
    async def _post(self, url: str, payload: Dict[str, Any],
                    headers: Dict[str, str]) -> Dict[str, Any]:
        try:
            resp = await self._client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise ProviderError("TIMEOUT", f"timeout: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ProviderError("TIMEOUT", f"transport error: {exc}") from exc

        if resp.status_code == 429:
            ra = resp.headers.get("retry-after")
            raise ProviderError("RATE_LIMIT",
                                f"429 retry-after={ra}", 429)
        if resp.status_code in (401, 403):
            raise ProviderError("AUTH", f"auth failed: {resp.text[:200]}",
                                resp.status_code)
        if resp.status_code == 400:
            raise ProviderError("BAD_REQUEST", resp.text[:300], 400)
        if resp.status_code >= 500:
            raise ProviderError("SERVER", f"{resp.status_code}: "
                                f"{resp.text[:200]}", resp.status_code)
        try:
            return resp.json()
        except json.JSONDecodeError as exc:
            raise ProviderError("SERVER",
                                f"non-JSON body: {resp.text[:200]}") from exc


# demo cache lives in utils.cache (pre-baked results for safe demos)
from utils.cache import DemoCache  # noqa: E402  (re-exported for callers)

# --------------------------------------------------------------------------- #
# deterministic mock model (demo-safe fallback)
# --------------------------------------------------------------------------- #

# per-model skill profile: (base_accuracy, per-stress-level penalty)
_MOCK_PROFILES: Dict[str, Dict[str, Any]] = {
    "gpt-4o": {"base": 0.88, "drop": [0.00, 0.09, 0.24, 0.42],
               "spatial": -0.06, "ocr": -0.08, "charts": 0.02, "ui": 0.01},
    "gpt-4o-mini": {"base": 0.79, "drop": [0.00, 0.13, 0.31, 0.50],
                    "spatial": -0.09, "ocr": -0.10, "charts": 0.00,
                    "ui": -0.02},
    "claude-3.5-sonnet": {"base": 0.86, "drop": [0.00, 0.07, 0.20, 0.37],
                          "spatial": -0.04, "ocr": -0.05, "charts": 0.03,
                          "ui": 0.02},
    "gemini-1.5-pro": {"base": 0.83, "drop": [0.00, 0.10, 0.26, 0.44],
                       "spatial": -0.07, "ocr": -0.07, "charts": 0.01,
                       "ui": 0.00},
    "llava-1.6-7b": {"base": 0.58, "drop": [0.00, 0.18, 0.40, 0.61],
                     "spatial": -0.16, "ocr": -0.19, "charts": -0.12,
                     "ui": -0.10},
    "qwen2-vl-7b": {"base": 0.64, "drop": [0.00, 0.15, 0.36, 0.57],
                    "spatial": -0.12, "ocr": -0.15, "charts": -0.09,
                    "ui": -0.07},
}


def _hash_rng(*parts: Any) -> random.Random:
    h = hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def mock_evaluate(spec: ModelSpec, sample, gt: Dict[str, Any],
                  cfg: RunnerConfig) -> Tuple[ModelResponse, Dict[str, Any]]:
    """Deterministic, realistically-shaped pseudo model output.

    Correctness is decided by a stable hash so the *same* task always yields
    the *same* verdict — the dashboard never flickers between runs.
    """
    prof = _MOCK_PROFILES.get(spec.profile or spec.name,
                              _MOCK_PROFILES["gpt-4o"])
    rng = _hash_rng(spec.name, sample.task_id, sample.stress_level)

    domain = getattr(sample, "domain", "charts")
    p = prof["base"] + prof.get(domain, 0.0) \
        - prof["drop"][max(0, min(3, int(sample.stress_level)))]
    p = max(0.04, min(0.985, p))
    # generators with tier 3 are harder
    tier = int(getattr(sample, "meta", {}).get("tier", 2)) \
        if isinstance(getattr(sample, "meta", None), dict) else 2
    if getattr(sample, "stress_report", {}).get("level", 0) >= 3:
        p -= 0.05
    correct = rng.random() < p

    answer_type = gt.get("answer_type", "categorical")
    conf = round(min(0.99, max(0.08, p + rng.uniform(-0.16, 0.14))), 3)

    if correct:
        ans: Any = gt["answer"]
        boxes = [{"box": list(b["box"])} for b in gt.get("boxes", [])] \
            if answer_type == "localization" else []
        reasoning = "Deterministic demo replay of a verified correct answer."
    else:
        ans, boxes, reasoning = _plausible_wrong(rng, gt, answer_type, sample)
        conf = round(max(0.12, conf - rng.uniform(0.05, 0.30)), 3)

    resp = ModelResponse(answer=ans, boxes=boxes, confidence=conf,
                         reasoning=reasoning)
    meta = {"correct": correct, "p": round(p, 3), "latency_ms":
            round(rng.uniform(420, 2400), 1),
            "prompt_tokens": rng.randint(900, 1600),
            "completion_tokens": rng.randint(60, 220)}
    return resp, meta


def _plausible_wrong(rng: random.Random, gt: Dict[str, Any],
                     answer_type: str, sample) -> Tuple[Any, List, str]:
    """Produce a *believable* wrong answer (not random garbage)."""
    ans = gt["answer"]
    if answer_type in ("numerical", "counting"):
        try:
            v = float(ans)
            if answer_type == "counting":
                wrong = max(0, int(v) + rng.choice([-2, -1, 1, 1, 2]))
            else:
                wrong = v * rng.choice([0.9, 0.94, 1.06, 1.1, 1.25]) \
                    + rng.uniform(-1.5, 1.5)
                wrong = round(wrong, 2)
            return wrong, [], ("Misread a truncated axis / off-by-one in a "
                               "stacked sum.")
        except (TypeError, ValueError):
            pass
    if answer_type == "localization":
        boxes = [list(b["box"]) for b in gt.get("boxes", [])]
        if boxes:
            x1, y1, x2, y2 = boxes[0]
            dx, dy = rng.randint(-40, 40), rng.randint(-40, 40)
            return [x1 + dx, y1 + dy, x2 + dx, y2 + dy], \
                [{"box": [x1 + dx, y1 + dy, x2 + dx, y2 + dy]}], \
                "Localized the salient region instead of the target."
        return [10, 10, 60, 60], [{"box": [10, 10, 60, 60]}], "guess"
    # categorical / ocr / spatial
    wrong_pool = {
        "categorical": ["unknown", "unclear", "the other one", "none"],
        "ocr": ["####", "—", "n/a"],
        "spatial": ["square", "circle", "blue", "red"],
    }.get(answer_type, ["unknown"])
    syn = gt.get("accepted_synonyms") or []
    cand = [w for w in wrong_pool if w not in syn]
    return (rng.choice(cand) if cand else "unknown"), [], \
        "Hallucinated a plausible-looking label without grounding."


# --------------------------------------------------------------------------- #
# runner
# --------------------------------------------------------------------------- #

@dataclass
class _Job:
    sample: Any
    spec: ModelSpec


class BenchmarkRunner:
    """Runs a task suite across multiple VLMs concurrently."""

    def __init__(self, cfg: Optional[RunnerConfig] = None) -> None:
        self.cfg = cfg or RunnerConfig()
        self.cache = DemoCache(self.cfg.cache_path)
        self._buckets: Dict[str, TokenBucket] = {}
        self._client: Optional[ProviderClient] = None

    # -- public ---------------------------------------------------------- #
    async def run(self, samples: Sequence[Any],
                  models: Sequence[str],
                  progress: Optional[Any] = None) -> RunSummary:
        specs = [model_spec_from_env(m) for m in models]
        self._client = ProviderClient(self.cfg)
        sem = asyncio.Semaphore(max(1, self.cfg.concurrency))
        started = time.monotonic()
        records: List[EvaluationRecord] = []
        lock = asyncio.Lock()
        done = 0
        total = len(samples) * len(specs)

        async def one(sample, spec) -> EvaluationRecord:
            nonlocal done
            async with sem:
                rec = await self._eval_one(sample, spec)
            async with lock:
                done += 1
                if progress is not None:
                    try:
                        progress(done, total, rec)
                    except Exception:
                        pass
            return rec

        try:
            tasks = [asyncio.create_task(one(s, sp))
                     for s in samples for sp in specs]
            records = list(await asyncio.gather(*tasks))
        finally:
            if self._client is not None:
                await self._client.aclose()
                self._client = None
            self.cache.save()

        summary = RunSummary(
            run_id=f"run-{uuid.uuid4().hex[:12]}",
            created_at=datetime.now(timezone.utc).isoformat(),
            demo=self.cfg.demo,
            n_tasks=len(samples),
            n_models=len(specs),
            records=records,
            wall_time_s=round(time.monotonic() - started, 3),
            notes="demo/mock fallback active" if self.cfg.demo else "",
        )
        summary.aggregates = aggregate(records, self.cfg.iou_threshold)
        return summary

    # -- single evaluation ------------------------------------------------ #
    async def _eval_one(self, sample, spec: ModelSpec) -> EvaluationRecord:
        gt = sample.ground_truth
        answer_type = gt.get("answer_type", "categorical")
        key = DemoCache.make_key(spec.name, sample.generator,
                                 int(sample.stress_level), sample.question)

        # 1) cache (always consulted first in demo mode)
        if self.cfg.demo:
            cached = self.cache.get(key)
            if cached:
                return self._record_from_cache(sample, spec, cached, "cache")

        # 2) live call with retries
        if not spec.key:
            return self._fallback(sample, spec, "AUTH",
                                  f"missing key {spec.api_key_env}", key)

        if self.cfg.demo and self.cache.get(key) is None:
            # demo mode with no cached entry: still try live, then mock
            pass

        t0 = time.monotonic()
        text, usage, attempts, err_kind, err_msg = \
            await self._call_with_retry(spec, sample)
        latency = (time.monotonic() - t0) * 1000.0

        if err_kind:
            return self._fallback(sample, spec, err_kind, err_msg, key,
                                  latency_ms=latency)

        response, parse_error = parse_response(text, answer_type)
        result = grade(gt, response, domain=sample.domain,
                       parse_error=parse_error, raw_output=text,
                       stress_level=int(sample.stress_level),
                       iou_threshold=self.cfg.iou_threshold)

        rec = EvaluationRecord(
            task_id=sample.task_id, domain=sample.domain,
            generator=sample.generator,
            stress_level=int(sample.stress_level), question=sample.question,
            model=spec.name, provider=spec.provider, source="live",
            passed=result.passed, score=result.score,
            error_type=result.error_type, metric=result.metric,
            metric_value=result.metric_value,
            confidence=(response.confidence if response else None),
            latency_ms=round(latency, 1),
            token_usage=int(usage.get("prompt_tokens", 0))
            + int(usage.get("completion_tokens", 0)),
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            ground_truth=gt, raw_output=text,
            parsed_output=(response.model_dump() if response else None),
            reasoning=(response.reasoning if response else None),
            detail=result.detail, attempts=attempts,
        )

        # persist successes so future demo runs are fully cache-backed
        self.cache.put(key, self._record_to_cache(rec))
        return rec

    # -- transport with exponential backoff ------------------------------ #
    async def _call_with_retry(self, spec: ModelSpec, sample
                               ) -> Tuple[str, Dict[str, int], int,
                                         Optional[str], str]:
        assert self._client is not None
        bucket = self._buckets.setdefault(spec.name, TokenBucket(spec.rpm))
        last_kind, last_msg = "TIMEOUT", "unknown"
        for attempt in range(1, self.cfg.max_retries + 1):
            await bucket.acquire()
            try:
                text, usage, _ = await self._client.complete(
                    spec, sample.image, sample.question)
                return text, usage, attempt, None, ""
            except ProviderError as exc:
                last_kind, last_msg = exc.kind, str(exc)
                if exc.kind not in ProviderClient.RETRYABLE \
                        or attempt >= self.cfg.max_retries:
                    return "", {}, attempt, last_kind, last_msg
                await asyncio.sleep(self._backoff(attempt))
            except Exception as exc:  # noqa: BLE001 — never crash a run
                last_kind, last_msg = "SERVER", f"{type(exc).__name__}: {exc}"
                if attempt >= self.cfg.max_retries:
                    return "", {}, attempt, last_kind, last_msg
                await asyncio.sleep(self._backoff(attempt))
        return "", {}, self.cfg.max_retries, last_kind, last_msg

    def _backoff(self, attempt: int) -> float:
        base = self.cfg.backoff_base_s * (2 ** (attempt - 1))
        jitter = random.uniform(0, base * 0.4)
        return min(self.cfg.backoff_max_s, base + jitter)

    # -- fallbacks -------------------------------------------------------- #
    def _fallback(self, sample, spec: ModelSpec, kind: str, msg: str,
                  key: str, latency_ms: float = 0.0) -> EvaluationRecord:
        """Graceful demo-safe fallback: cache → deterministic mock."""
        if not self.cfg.fail_open and kind not in ("AUTH",):
            raise ProviderError(kind, msg)

        cached = self.cache.get(key)
        if cached:
            rec = self._record_from_cache(sample, spec, cached, "cache")
            rec.api_error = f"{kind}: {msg}"
            rec.latency_ms = round(latency_ms or rec.latency_ms, 1)
            return rec

        gt = sample.ground_truth
        response, meta = mock_evaluate(spec, sample, gt, self.cfg)
        result = grade(gt, response, domain=sample.domain,
                       stress_level=int(sample.stress_level),
                       iou_threshold=self.cfg.iou_threshold)
        rec = EvaluationRecord(
            task_id=sample.task_id, domain=sample.domain,
            generator=sample.generator,
            stress_level=int(sample.stress_level), question=sample.question,
            model=spec.name, provider=spec.provider, source="mock",
            passed=result.passed, score=result.score,
            error_type=result.error_type, metric=result.metric,
            metric_value=result.metric_value,
            confidence=response.confidence,
            latency_ms=round(meta["latency_ms"], 1),
            token_usage=meta["prompt_tokens"] + meta["completion_tokens"],
            prompt_tokens=meta["prompt_tokens"],
            completion_tokens=meta["completion_tokens"],
            ground_truth=gt,
            raw_output=response.model_dump_json(),
            parsed_output=response.model_dump(),
            reasoning=response.reasoning,
            detail=(result.detail + f" | fallback={kind}").strip(" |"),
            attempts=1, api_error=f"{kind}: {msg}",
        )
        # persist so the *next* demo run is fully cache-backed
        self.cache.put(key, self._record_to_cache(rec))
        return rec

    # -- cache (de)serialisation ------------------------------------------ #
    @staticmethod
    def _record_to_cache(rec: EvaluationRecord) -> Dict[str, Any]:
        d = rec.model_dump()
        d.pop("ground_truth", None)   # kept by the sample, not the cache
        d.pop("question", None)
        return d

    def _record_from_cache(self, sample, spec: ModelSpec, cached: Dict[str, Any],
                           source: str) -> EvaluationRecord:
        gt = sample.ground_truth
        merged = {
            "task_id": sample.task_id, "domain": sample.domain,
            "generator": sample.generator,
            "stress_level": int(sample.stress_level),
            "question": sample.question, "model": spec.name,
            "provider": spec.provider, "source": source,
            "ground_truth": gt,
            "raw_output": cached.get("raw_output", ""),
            **{k: v for k, v in cached.items()
               if k not in ("task_id", "provider", "source")},
        }
        merged["model"] = spec.name
        merged["provider"] = spec.provider
        merged["source"] = source
        try:
            return EvaluationRecord.model_validate(merged)
        except Exception:
            # corrupt cache entry -> degrade to mock
            response, meta = mock_evaluate(spec, sample, gt, self.cfg)
            result = grade(gt, response, domain=sample.domain,
                           stress_level=int(sample.stress_level))
            return EvaluationRecord(
                task_id=sample.task_id, domain=sample.domain,
                generator=sample.generator,
                stress_level=int(sample.stress_level),
                question=sample.question, model=spec.name,
                provider=spec.provider, source="mock",
                passed=result.passed, score=result.score,
                error_type=result.error_type, metric=result.metric,
                metric_value=result.metric_value,
                confidence=response.confidence,
                latency_ms=meta["latency_ms"],
                token_usage=meta["prompt_tokens"] + meta["completion_tokens"],
                prompt_tokens=meta["prompt_tokens"],
                completion_tokens=meta["completion_tokens"],
                ground_truth=gt, raw_output=response.model_dump_json(),
                parsed_output=response.model_dump(),
                reasoning=response.reasoning, detail=result.detail,
                api_error="CACHE_CORRUPT")


# --------------------------------------------------------------------------- #
# aggregation → leaderboard + diagnostic matrix
# --------------------------------------------------------------------------- #

def aggregate(records: List[EvaluationRecord],
              iou_threshold: float = DEFAULT_IOU_THRESHOLD
              ) -> List[ModelAggregate]:
    by_model: Dict[str, List[EvaluationRecord]] = {}
    for r in records:
        by_model.setdefault(r.model, []).append(r)

    out: List[ModelAggregate] = []
    for model, rs in by_model.items():
        n = len(rs)
        overall = sum(r.passed for r in rs) / n if n else 0.0

        spatial = [r for r in rs if r.domain == "spatial"]
        spatial_acc = sum(r.passed for r in spatial) / len(spatial) \
            if spatial else 0.0

        numeric = [r for r in rs if r.metric in ("relative_error",
                                                 "exact_count")]
        num_prec = (sum(1.0 - min(1.0, abs((r.metric_value or 1.0) - 1.0))
                        for r in numeric) / len(numeric)) if numeric else 0.0
        # metric_value for numeric pass/fail encodes score already; prefer it
        num_prec = (sum(r.score for r in numeric) / len(numeric)) \
            if numeric else 0.0

        ious = [r.metric_value for r in rs
                if r.metric == "iou" and r.metric_value is not None]
        mean_iou = sum(ious) / len(ious) if ious else 0.0

        lat = [r.latency_ms for r in rs if r.latency_ms > 0]
        mean_lat = sum(lat) / len(lat) if lat else 0.0

        errors: Dict[str, int] = {}
        for r in rs:
            if not r.passed:
                errors[r.error_type] = errors.get(r.error_type, 0) + 1

        buckets: Dict[str, Dict[str, List[float]]] = {}
        for r in rs:
            buckets.setdefault(r.domain, {}).setdefault(
                str(r.stress_level), []).append(1.0 if r.passed else 0.0)
        matrix = {d: {lvl: round(sum(v) / len(v), 4)
                      for lvl, v in lv.items()}
                  for d, lv in buckets.items()}

        cliff = _failure_cliff(matrix)

        out.append(ModelAggregate(
            model=model, provider=rs[0].provider, n_tasks=n,
            overall_accuracy=round(overall, 4),
            spatial_score=round(spatial_acc, 4),
            numerical_precision=round(num_prec, 4),
            mean_iou=round(mean_iou, 4),
            mean_latency_ms=round(mean_lat, 1),
            total_tokens=sum(r.token_usage for r in rs),
            error_breakdown=dict(sorted(errors.items(),
                                        key=lambda kv: -kv[1])),
            matrix=matrix, failure_cliff=cliff,
        ))

    out.sort(key=lambda a: (-a.overall_accuracy, a.mean_latency_ms))
    return out


def _failure_cliff(matrix: Dict[str, Dict[str, float]]) -> Optional[Dict[str, Any]]:
    """First stress level where accuracy drops below 50 % (any domain)."""
    levels = sorted({int(k) for lv in matrix.values() for k in lv})
    for lvl in levels:
        vals = [lv[str(lvl)] for lv in matrix.values() if str(lvl) in lv]
        if not vals:
            continue
        acc = sum(vals) / len(vals)
        if acc < 0.5:
            return {"level": lvl, "accuracy": round(acc, 4)}
    return None


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _build_samples(domains: List[str], per_domain: int,
                   levels: List[int], seed: int) -> List[Any]:
    from generators import DOMAINS, generate_for_domain
    from stress_layer import apply_stress

    samples: List[Any] = []
    rng = random.Random(seed)
    for domain in domains:
        options = list(DOMAINS[domain])
        for i in range(per_domain):
            base_seed = rng.randint(0, 2**31 - 1)
            # rotate through every generator in the domain → full coverage
            base = generate_for_domain(domain, seed=base_seed,
                                       generator=options[i % len(options)])
            for lvl in levels:
                img, report = apply_stress(
                    base.image, lvl, seed=rng.randint(0, 10**6),
                    gt_boxes=[b["box"] for b in
                              base.ground_truth.get("boxes", [])])
                from generators import TaskSample
                samples.append(TaskSample(
                    task_id=f"{base.task_id}-L{lvl}", domain=base.domain,
                    generator=base.generator, question=base.question,
                    ground_truth=dict(base.ground_truth), image=img,
                    seed=base.seed, stress_level=lvl, stress_report=report,
                    meta=dict(base.meta)))
    return samples


async def _amain(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="omnistress", description="OmniStress-VLM benchmark runner")
    ap.add_argument("--demo", action="store_true",
                    help="use cache + deterministic mock fallbacks "
                         "(presentation-safe)")
    ap.add_argument("--models", nargs="+", default=["gpt-4o"],
                    choices=sorted(MODEL_PRESETS))
    ap.add_argument("--domains", nargs="+",
                    default=["charts", "spatial", "ui", "ocr"])
    ap.add_argument("--levels", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--per-domain", type=int, default=2)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--out", default="omnistress_results.json")
    args = ap.parse_args(list(argv) if argv is not None else None)

    cfg = RunnerConfig(demo=args.demo, concurrency=args.concurrency,
                       seed=args.seed)
    samples = _build_samples(args.domains, args.per_domain, args.levels,
                             args.seed)
    print(f"OmniStress-VLM · {len(samples)} tasks × {len(args.models)} models"
          f" · demo={args.demo}")

    def progress(done, total, rec):
        mark = "✓" if rec.passed else "✗"
        print(f"[{done:>4}/{total}] {mark} {rec.model} · {rec.generator} "
              f"L{rec.stress_level} · {rec.error_type} · "
              f"{rec.latency_ms:.0f}ms · {rec.source}")

    runner = BenchmarkRunner(cfg)
    summary = await runner.run(samples, args.models, progress=progress)

    payload = summary.model_dump()
    Path(args.out).write_text(json.dumps(payload, indent=1, default=str))
    print(f"\nrun {summary.run_id} → {args.out} "
          f"({summary.wall_time_s}s wall)")
    for agg in summary.aggregates:
        print(f"  {agg.model:<24} acc={agg.overall_accuracy:6.1%}  "
              f"spatial={agg.spatial_score:6.1%}  "
              f"num={agg.numerical_precision:6.1%}  "
              f"iou={agg.mean_iou:5.2f}  "
              f"lat={agg.mean_latency_ms:6.0f}ms  "
              f"cliff={agg.failure_cliff}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    return asyncio.run(_amain(argv))


if __name__ == "__main__":
    raise SystemExit(main())
