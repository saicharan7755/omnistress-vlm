"""
OmniStress-VLM :: evaluator
===========================

Evaluation harness: async multi-model runner, deterministic grading, and a
demo-safe cache/mock layer.

Quick start::

    from evaluator import BenchmarkRunner, RunnerConfig

    runner = BenchmarkRunner(RunnerConfig(demo=True))
    summary = asyncio.run(runner.run(samples, models=["gpt-4o"]))
"""

from .grading import (DEFAULT_IOU_THRESHOLD, DEFAULT_REL_TOL, attribute_error,
                      grade, iou, normalize_text)
from .runner import (BenchmarkRunner, MODEL_PRESETS, RunnerConfig,
                     model_spec_from_env)
from .schemas import (EvaluationRecord, GradeResult, ModelAggregate,
                      ModelResponse, RunSummary, parse_response)

__all__ = [
    "BenchmarkRunner", "RunnerConfig", "MODEL_PRESETS", "model_spec_from_env",
    "grade", "iou", "normalize_text", "attribute_error",
    "DEFAULT_IOU_THRESHOLD", "DEFAULT_REL_TOL",
    "EvaluationRecord", "GradeResult", "ModelAggregate", "ModelResponse",
    "RunSummary", "parse_response",
]
