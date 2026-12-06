"""
OmniStress-VLM :: evaluator.schemas
===================================

Pydantic models shared by the harness, the grading engine and the dashboard.

Model responses are *forced* into :class:`ModelResponse` so downstream code
never sees free-form text: everything arrives as ``answer`` + optional
``boxes`` + ``confidence``.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator

AnswerType = Literal["categorical", "counting", "numerical", "localization",
                     "spatial", "ocr"]


class BoundingBox(BaseModel):
    """Axis-aligned box in pixel coordinates, origin top-left."""

    model_config = ConfigDict(extra="ignore")

    box: List[float]

    @field_validator("box")
    @classmethod
    def _four(cls, v: List[float]) -> List[float]:
        if len(v) != 4:
            raise ValueError("bbox must be [x1, y1, x2, y2]")
        x1, y1, x2, y2 = (float(x) for x in v)
        return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]


class ModelResponse(BaseModel):
    """Structured JSON the VLM is asked to emit."""

    model_config = ConfigDict(extra="ignore")

    answer: Union[str, int, float, List[float]]
    boxes: List[BoundingBox] = Field(default_factory=list)
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    reasoning: Optional[str] = None

    @field_validator("answer", mode="before")
    @classmethod
    def _coerce(cls, v: Any) -> Any:
        if isinstance(v, str):
            return v.strip()
        return v


class GradeResult(BaseModel):
    """Outcome of deterministic grading for one task."""

    passed: bool
    score: float = Field(ge=0.0, le=1.0, description="0..1 partial credit")
    metric: str
    metric_value: Optional[float] = None
    expected: Any
    predicted: Any
    tolerance_used: Optional[float] = None
    error_type: str = "NONE"
    detail: str = ""


class EvaluationRecord(BaseModel):
    """Everything the dashboard needs for one (model × task) evaluation."""

    task_id: str
    domain: str
    generator: str
    stress_level: int
    question: str

    model: str
    provider: str = "openai"
    source: Literal["live", "cache", "mock"] = "live"

    passed: bool
    score: float
    error_type: str = "NONE"
    metric: str = ""
    metric_value: Optional[float] = None

    confidence: Optional[float] = None
    latency_ms: float = 0.0
    token_usage: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    ground_truth: Any = None
    raw_output: str = ""
    parsed_output: Optional[Dict[str, Any]] = None
    reasoning: Optional[str] = None
    detail: str = ""

    attempts: int = 1
    api_error: Optional[str] = None


class ModelAggregate(BaseModel):
    """Leaderboard row."""

    model: str
    provider: str = "openai"
    n_tasks: int = 0
    overall_accuracy: float = 0.0
    spatial_score: float = 0.0
    numerical_precision: float = 0.0
    mean_iou: float = 0.0
    mean_latency_ms: float = 0.0
    total_tokens: int = 0
    error_breakdown: Dict[str, int] = Field(default_factory=dict)
    # per-domain × per-stress accuracy matrix: [domain][level] -> 0..1
    matrix: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    failure_cliff: Optional[Dict[str, Any]] = None


class RunSummary(BaseModel):
    """Top-level output of a benchmark run."""

    run_id: str
    created_at: str
    demo: bool = False
    n_tasks: int = 0
    n_models: int = 0
    records: List[EvaluationRecord] = Field(default_factory=list)
    aggregates: List[ModelAggregate] = Field(default_factory=list)
    wall_time_s: float = 0.0
    notes: str = ""


# --------------------------------------------------------------------------- #
# response parsing helpers
# --------------------------------------------------------------------------- #

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)
_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Pull the first JSON object out of a possibly chatty model reply."""
    if not text:
        return None
    m = _FENCE.search(text)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    m = _JSON_BLOCK.search(text)
    if m:
        candidate = m.group(0)
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            # try progressively smaller suffixes (trailing prose)
            for end in range(len(candidate), 1, -1):
                if candidate[end - 1] != "}":
                    continue
                try:
                    return json.loads(candidate[:end])
                except json.JSONDecodeError:
                    continue
    return None


def parse_response(text: str, answer_type: str = "categorical"
                   ) -> tuple[Optional[ModelResponse], str]:
    """Parse model text into a :class:`ModelResponse`.

    Returns ``(response, parse_error)``.  If JSON parsing fails, the whole
    string is wrapped as a plain-text ``answer`` (best effort) so grading can
    still run and record a parse-level failure rather than crashing.
    """
    if not text or not text.strip():
        return None, "EMPTY_RESPONSE"

    data = extract_json(text)
    if data is not None:
        try:
            resp = ModelResponse.model_validate(data)
            if isinstance(resp.answer, str) and not resp.answer:
                return None, "MISSING_ANSWER"
            return resp, ""
        except Exception as exc:  # pydantic ValidationError etc.
            # fall back to treating the raw text as the answer
            return ModelResponse(answer=text.strip()), f"SCHEMA_ERROR:{exc}"

    # plain text fallback
    if answer_type == "localization":
        nums = re.findall(r"-?\d+(?:\.\d+)?", text)
        if len(nums) >= 4:
            box = [float(x) for x in nums[:4]]
            try:
                return ModelResponse(answer=box,
                                     boxes=[BoundingBox(box=box)]), ""
            except Exception as exc:
                return None, f"BOX_PARSE_ERROR:{exc}"
    return ModelResponse(answer=text.strip()), "NON_JSON_RESPONSE"


__all__ = ["BoundingBox", "ModelResponse", "GradeResult", "EvaluationRecord",
           "ModelAggregate", "RunSummary", "extract_json", "parse_response",
           "AnswerType"]
