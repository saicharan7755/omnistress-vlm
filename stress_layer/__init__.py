"""
OmniStress-VLM :: stress_layer
==============================

Adversarial perturbation engine — two focused modules behind one namespace:

* :mod:`stress_layer.perturbations` — noise, contrast, blur, rotations
  (the four cumulative stress levels + ``perturb_custom`` for the sandbox).
* :mod:`stress_layer.distractor`    — visual watermarks, fake legends,
  clutter (semantically tempting but irrelevant content).

``from stress_layer import apply_stress`` keeps working exactly as before.
"""

from __future__ import annotations

from .distractor import add_clutter, add_fake_legend, add_watermark
from .perturbations import (
    LEVEL_DESCRIPTIONS,
    LEVEL_NAMES,
    StressReport,
    add_gaussian_noise,
    apply_stress,
    perturb_custom,
    rotate_box,
    rotate_image,
    set_contrast,
    stress_label,
)

__all__ = ["apply_stress", "perturb_custom", "stress_label", "StressReport",
           "LEVEL_NAMES", "LEVEL_DESCRIPTIONS", "add_gaussian_noise",
           "set_contrast", "rotate_image", "rotate_box", "add_clutter",
           "add_fake_legend", "add_watermark"]
