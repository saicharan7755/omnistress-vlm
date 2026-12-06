"""
OmniStress-VLM — deterministic grading unit tests.

Run with::

    python -m pytest tests/ -q      # or: python tests/test_grading.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluator.grading import (  # noqa: E402
    grade, iou, normalize_text, attribute_error)
from evaluator.schemas import ModelResponse, parse_response  # noqa: E402
from generators import ground_truth  # noqa: E402


def test_normalize_text() -> None:
    assert normalize_text("The  RED_triangle!") == "red triangle"
    assert normalize_text("Q1-Q2") == "q1 q2"
    assert normalize_text("12.50%") == "12.50%"


def test_iou() -> None:
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert abs(iou([0, 0, 10, 10], [5, 0, 15, 10]) - 1 / 3) < 1e-9


def test_categorical_synonyms() -> None:
    gt = ground_truth("increase", "categorical",
                      synonyms=["increase", "up", "rises"])
    ok = grade(gt, ModelResponse(answer="  INCREASE. "), domain="charts")
    assert ok.passed and ok.score == 1.0
    ok2 = grade(gt, ModelResponse(answer="it goes up"), domain="charts")
    assert ok2.passed
    bad = grade(gt, ModelResponse(answer="decrease"), domain="charts")
    assert not bad.passed and bad.error_type == "CLASSIFICATION_ERROR"


def test_numerical_tolerance() -> None:
    gt = ground_truth(100.0, "numerical", tolerance={"abs": 0.5, "rel": 0.02})
    assert grade(gt, ModelResponse(answer="101.5")).passed       # +1.5% ≤ 2%
    assert not grade(gt, ModelResponse(answer="104")).passed     # +4%
    assert not grade(gt, ModelResponse(answer="not a number")).passed
    # zero expected value must not divide by zero
    gt0 = ground_truth(0.0, "numerical", tolerance={"abs": 0.5, "rel": 0.02})
    assert grade(gt0, ModelResponse(answer=0.2)).passed


def test_counting() -> None:
    gt = ground_truth(5, "counting")
    assert grade(gt, ModelResponse(answer="5")).passed
    assert grade(gt, ModelResponse(answer=" 5 ")).passed
    assert not grade(gt, ModelResponse(answer=6)).passed


def test_localization_iou() -> None:
    gt = ground_truth([10, 10, 50, 50], "localization",
                      boxes=[{"label": "btn", "box": [10, 10, 50, 50],
                              "role": "target"}])
    good = grade(gt, ModelResponse(answer=[12, 12, 52, 52],
                                   boxes=[{"box": [12, 12, 52, 52]}]))
    assert good.passed and good.metric == "iou" and good.metric_value > 0.7
    far = grade(gt, ModelResponse(answer=[300, 300, 360, 360],
                                  boxes=[{"box": [300, 300, 360, 360]}]))
    assert not far.passed and far.error_type == "LOCALIZATION_ERROR"


def test_parse_response_json_and_fallback() -> None:
    r, err = parse_response('{"answer": 42, "confidence": 0.9}')
    assert err == "" and r is not None and r.answer == 42
    r2, err2 = parse_response('Sure! Here you go: {"answer": "blue"} hope '
                              'that helps')
    assert r2 is not None and r2.answer == "blue"
    r3, err3 = parse_response("the answer is just prose")
    assert r3 is not None and err3 == "NON_JSON_RESPONSE"
    r4, err4 = parse_response("")
    assert r4 is None and err4 == "EMPTY_RESPONSE"


def test_error_attribution() -> None:
    assert attribute_error("ocr", "ocr") == "OCR_FAILURE"
    assert attribute_error("spatial", "spatial") == "SPATIAL_HALLUCINATION"
    assert attribute_error("numerical", "charts") == "CALCULATION_ERROR"
    assert attribute_error("localization", "ui") == "LOCALIZATION_ERROR"
    assert attribute_error("categorical", "charts", parsed=False) == "PARSE_FAILURE"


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
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_main())
