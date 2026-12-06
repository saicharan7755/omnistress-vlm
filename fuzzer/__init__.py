"""
OmniStress-VLM :: fuzzer
========================

Adversarial robustness search — "Minimal Perturbation to Failure".
"""

from .visual_fuzzer import (
    AXIS_PROFILES,
    AXIS_TITLES,
    AxisSearchResult,
    FuzzResult,
    FuzzStep,
    MinimalPerturbationFuzzer,
    build_answer_fn,
    fuzz_models,
    perturb,
)

__all__ = [
    "AXIS_PROFILES", "AXIS_TITLES", "AxisSearchResult", "FuzzResult",
    "FuzzStep", "MinimalPerturbationFuzzer", "build_answer_fn",
    "fuzz_models", "perturb",
]
