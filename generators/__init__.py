"""
OmniStress-VLM :: generators
============================

Programmatic image + ground-truth generators.

Usage::

    from generators import REGISTRY, generate

    sample = generate("chart", seed=42)      # -> TaskSample
    sample.image.save("chart.png")
    print(sample.question, sample.ground_truth)

Available generators (11 total across 3 difficulty tiers)
---------------------------------------------------------
===========================  ==================  =========
name                         domain              tier
===========================  ==================  =========
simple_bar                   charts              1   (warm-up)
shape_count                  spatial             1   (warm-up)
large_text                   ocr                 1   (warm-up)
simple_wireframe             ui                  1   (warm-up)
chart                        charts              2   (baseline)
spatial                      spatial             2   (baseline)
ui_wireframe                 ui                  2   (baseline)
depth_occlusion              spatial             3   (adversarial)
deceptive_chart              charts              3   (adversarial)
micro_ocr                    ocr                 3   (adversarial)
coordinate_inversion         spatial             3   (adversarial)
===========================  ==================  =========

Ground-truth self-verification::

    python -m generators.validate            # proves 100% verified GT
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

from .base import (
    ANSWER_TYPES,
    REGISTRY,
    BaseTaskGenerator,
    TaskSample,
    get_font,
    get_generator,
    ground_truth,
    iou,
    normalize_answer_text,
    register,
)
from . import adversarial as _adversarial  # noqa: F401  (registers 4 classes)
from . import chart_gen as _chart  # noqa: F401
from . import easy_tier as _easy  # noqa: F401  (registers 4 tier-1 classes)
from . import spatial_gen as _spatial  # noqa: F401
from . import ui_gen as _ui  # noqa: F401
# NOTE: `generators.validate` is imported lazily (import validate) so that
# `python -m generators.validate` runs cleanly without runpy warnings.

#: generator name → benchmark domain
DOMAINS: Dict[str, List[str]] = {
    "charts": ["chart", "deceptive_chart", "simple_bar"],
    "spatial": ["spatial", "depth_occlusion", "coordinate_inversion",
                "shape_count"],
    "ui": ["ui_wireframe", "simple_wireframe"],
    "ocr": ["micro_ocr", "large_text"],
}

DOMAIN_TITLES = {
    "charts": "Charts & Numerical",
    "spatial": "Spatial Reasoning",
    "ui": "UI / Layout",
    "ocr": "OCR & Dense Text",
}

GENERATOR_TITLES = {k: getattr(v, "title", k) for k, v in REGISTRY.items()}


def generate(name: str, seed: Optional[int] = None,
             **kwargs: Any) -> TaskSample:
    """Instantiate generator ``name`` and produce a verified task sample."""
    cls = get_generator(name)
    return cls(**kwargs).generate(seed)


def generate_for_domain(domain: str, seed: Optional[int] = None,
                        generator: Optional[str] = None) -> TaskSample:
    """Pick a generator inside ``domain``.

    The pick is **deterministic** whenever a seed is supplied (derived from
    the seed via a local ``random.Random``), so cache keys and suites are
    reproducible across processes.
    """
    options = DOMAINS.get(domain)
    if not options:
        raise KeyError(f"Unknown domain '{domain}'. Known: {sorted(DOMAINS)}")
    if generator in options:
        name = generator
    elif seed is not None:
        name = options[random.Random(int(seed)).randrange(len(options))]
    else:
        name = random.choice(options)
    return generate(name, seed)


def generate_suite(domains: Optional[List[str]] = None,
                   per_domain: int = 3,
                   levels: List[int] = (0, 1, 2, 3),
                   base_seed: int = 1234) -> List[TaskSample]:
    """Deterministic multi-domain suite used by the benchmark runner."""
    from stress_layer import apply_stress  # local import (avoids cycles)

    domains = domains or list(DOMAINS)
    out: List[TaskSample] = []
    rng = random.Random(base_seed)
    for domain in domains:
        options = DOMAINS[domain]
        for i in range(per_domain):
            seed = rng.randint(0, 2**31 - 1)
            # rotate through every generator in the domain so a suite of
            # per_domain >= len(options) exercises ALL of them
            base = generate_for_domain(domain, seed=seed,
                                       generator=options[i % len(options)])
            for lvl in levels:
                img, report = apply_stress(base.image, lvl, rng.randint(0, 10**6),
                                           gt_boxes=[b["box"] for b in
                                                     base.ground_truth.get("boxes", [])])
                out.append(TaskSample(
                    task_id=f"{base.task_id}-L{lvl}",
                    domain=base.domain, generator=base.generator,
                    question=base.question,
                    ground_truth=dict(base.ground_truth),
                    image=img, seed=base.seed, stress_level=lvl,
                    stress_report=report, meta=dict(base.meta),
                ))
    return out


__all__ = [
    "ANSWER_TYPES", "DOMAINS", "DOMAIN_TITLES", "GENERATOR_TITLES",
    "REGISTRY", "BaseTaskGenerator", "TaskSample", "generate",
    "generate_for_domain", "generate_suite", "get_font", "ground_truth",
    "iou", "normalize_answer_text", "register",
]
