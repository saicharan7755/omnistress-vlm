"""
OmniStress-VLM — ground-truth validation tests.

Proves the "100 % verified ground truth" claim mechanically:

* every generator emits structurally valid GT (keys, tolerance, boxes),
* boxes lie inside the image and are non-degenerate,
* localization answers match their target boxes,
* the same seed reproduces byte-identical images,
* the stress layer never mutates ground truth or resizes the image.

Run::

    python tests/test_validation.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generators import REGISTRY, generate, generate_suite  # noqa: E402
from generators.validate import (  # noqa: E402
    validate_sample,
    validate_stress,
    validate_suite,
)
from stress_layer import apply_stress  # noqa: E402


def test_every_generator_emits_valid_ground_truth() -> None:
    for name in sorted(REGISTRY):
        for seed in (7, 1234):
            sample = generate(name, seed=seed)
            errs = validate_sample(sample)
            assert not errs, f"{name} seed={seed}: {errs}"


def test_boxes_are_inside_the_image() -> None:
    for name in sorted(REGISTRY):
        s = generate(name, seed=99)
        W, H = s.image.size
        for b in s.ground_truth["boxes"]:
            x1, y1, x2, y2 = b["box"]
            assert x2 > x1 and y2 > y1, f"{name}: degenerate {b['box']}"
            assert 0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H, \
                f"{name}: out of bounds {b['box']} vs {W}x{H}"


def test_localization_answers_match_target_boxes() -> None:
    checked = 0
    for name in sorted(REGISTRY):
        s = generate(name, seed=4242)
        gt = s.ground_truth
        if gt["answer_type"] != "localization":
            continue
        checked += 1
        targets = [b["box"] for b in gt["boxes"]
                   if b.get("role") == "target"] or \
                  [b["box"] for b in gt["boxes"]]
        assert any(max(abs(float(a) - float(t))
                       for a, t in zip(gt["answer"], tb)) <= 1.0
                   for tb in targets), f"{name}: answer {gt['answer']} " \
                                       f"does not match any target box"
    assert checked >= 1, "expected at least one localization task"


def test_determinism_same_seed_same_bytes() -> None:
    for name in sorted(REGISTRY):
        a = generate(name, seed=31337)
        b = generate(name, seed=31337)
        assert a.question == b.question, f"{name}: question drift"
        assert a.ground_truth == b.ground_truth, f"{name}: GT drift"
        assert a.image_bytes() == b.image_bytes(), f"{name}: image drift"


def test_stress_layer_preserves_labels_and_size() -> None:
    for name in ("chart", "spatial", "ui_wireframe", "micro_ocr",
                 "simple_bar", "large_text"):
        s = generate(name, seed=555)
        errs = validate_stress(s, levels=(0, 1, 2, 3), seed=77)
        assert not errs, f"{name}: {errs}"


def test_stress_changes_pixels_at_high_levels() -> None:
    s = generate("chart", seed=8)
    clean, _ = apply_stress(s.image, 0, seed=1)
    noisy, rep = apply_stress(s.image, 2, seed=1)
    assert clean.tobytes() == s.image.tobytes(), "L0 must be identity"
    assert noisy.tobytes() != s.image.tobytes(), "L2 must alter pixels"
    assert any(op.startswith(("clutter", "distractor", "axis"))
               for op in rep["operations"]), rep["operations"]


def test_suite_report_is_clean() -> None:
    suite = generate_suite(per_domain=1, levels=[0, 3], base_seed=2026)
    rep = validate_suite(suite, check_determinism=False,
                         stress_levels=(0, 3))
    assert rep["ok"], rep["failures"]
    assert rep["n_samples"] == len(suite)
    assert rep["n_boxes"] > 0
    # all registered generators appear in at least one domain listing
    from generators import DOMAINS
    listed = {g for gens in DOMAINS.values() for g in gens}
    assert listed == set(REGISTRY), set(REGISTRY) ^ listed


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
