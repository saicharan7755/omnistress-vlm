# OmniStress-VLM — Judge Q&A

Concise, authoritative answers to the questions that decide hackathon
judges' scores. Each answer is ≤45 seconds spoken, with the proof-point a
judge can verify on screen.

---

## (a) "How is this different from existing vision benchmarks?"

> **Existing benchmarks are static artifacts; ours is a function.**
>
> ChartQA, MM-Vet, TextVQA are frozen sets of images and questions. That
> creates two structural problems we don't have:
>
> 1. **Contamination.** A frozen set leaks. HumanEval was in pretraining
>    corpora within weeks of release; by the time a model reports a number
>    on it, you can't separate skill from memorization. OmniStress-VLM
>    generates every image, question and answer *from a seed at evaluation
>    time*. There is no artifact to leak — a model cannot have seen
>    seed `42`'s chart because we render it two seconds before asking.
>
> 2. **A single scalar.** Static benchmarks give you one accuracy number.
>    We give you a *surface*: 11 generators × 4 stress levels × 4 domains,
>    graded by exact match / dynamic tolerance / IoU, and reduced to a
>    **failure cliff** — the exact perturbation level where each model drops
>    below 50% — plus a **Robustness Index** from an adversarial search that
>    finds the minimal perturbation causing the first wrong answer.
>
> The closest relatives are synthetic-CQA generators (e.g. FigureQA,
> DVQA) and corruption suites (ImageNet-C). We combine both *and* add
> adversarial scenarios built from documented VLM failure modes —
> depth-occlusion illusion, truncated/dual-axis deception, 9px micro-OCR,
> mirrored coordinate frames — each with mathematically verified ground
> truth including sub-pixel bounding boxes.

**Proof on screen:** *Ground-truth integrity card* → `880 samples, 0 defects`;
*Breaking Point Matrix* → per-model cliff markers.

---

## (b) "How do you guarantee your ground truth has no bugs?"

> **We don't trust it — we verify it, mechanically, on every load.**
>
> Ground truth is never written by a human or a model. It's *derived*:
> the value comes from the same NumPy array handed to Matplotlib; the
> bounding box from the renderer's own window extent; the occlusion count
> from per-shape pixel masks; the depth answer from the z-index stack.
> Same parameters ⇒ same pixels ⇒ same answer.
>
> Then `generators/validate.py` runs **11 checks per sample**:
>
> - structural: required keys, answer-type taxonomy, tolerance window
> - geometric: box non-degenerate, inside image bounds, labelled
> - semantic: localization answers must equal a target box; counting
>   answers must be non-negative integers; numerical answers finite
> - **determinism**: same seed ⇒ byte-identical image, question and GT
> - **stress invariance**: level 0 is identity; levels 1–3 visibly change
>   pixels but never mutate the ground-truth dict or resize the image
>
> And the tests *earn their keep*: they caught five real defects during
> development — questions missing terminal punctuation, a crash summing a
> `"392ms"` column, and — most seriously — a substring-matching bug in the
> categorical grader that let answer `"7"` pass against ground truth
> `"1.47"`. We fixed the grader to word-boundary matching and re-seeded
> every result.
>
> `python -m generators.validate` exits non-zero on any violation, so CI
> can gate releases on it.

**Proof on screen:** run `python tests/test_validation.py` → `7/7 passed`;
dashboard integrity card shows `48/48` with 11 checks each.

---

## (c) "Can models just train on your synthetic images to cheat?"

> **They can train on the *style* — they cannot memorize the *answers*,
> and that's precisely the experiment we'd welcome.**
>
> Three layers of defense:
>
> 1. **Infinite supply, seed-held-out evaluation.** The generator is
>    parametric: palette, data, layout, labels, geometry all randomize per
>    seed. A model trained on 10,000 of our charts has memorized
>    *chart-ness*, not the evaluation — we hold out seeds, and the answer
>    to seed 99991 is computed only at eval time. This is the same logic
>    that makes synthetic pretraining legitimate: learning the *distribution*
>    is the goal; leaking the *test* is impossible when the test doesn't
>    exist until it's asked.
>
> 2. **The adversarial axes punish style-overfitting directly.** A model
>    that learned "clean matplotlib look" degrades fastest under our
>    level-2/level-3 stress and the three-axis fuzzer — that's what the
>    Robustness Index measures. If you train on our clean renders and R
>    still collapses at σ=20, you've proven the failure mode, not hidden it.
>
> 3. **We'd publish the red-team result.** If someone fine-tunes on
>    OmniStress-VLM and scores 100%, that's not a broken benchmark —
>    that's a *finding*: it quantifies synthetic-data contamination
>    sensitivity, which is exactly the research question this project
>    exists to answer. The honest countermeasure is already in the design:
>    regenerate with new seeds, keep the generator versioned, and report
>    held-out-seed accuracy — which the export bundle supports out of the
>    box.

**Proof on screen:** *Export tab* → Parquet columns include
`difficulty_level` / `evaluation_metric`; re-run with `--seed 99991` to
show fresh, unseen tasks generated live.

---

## Bonus: anticipated follow-ups

| Follow-up | Answer |
|---|---|
| *"Isn't synthetic too easy?"* | Tier-3 adversarial generators are engineered from published failure modes; our leaderboard shows closed models losing 25–40 points from L0→L3 and open 7B models failing at L0 — this is not an easy set. |
| *"Why no human-preference or open-ended answers?"* | Deliberate: the rubric prizes *verified* ground truth. Everything we grade is objectively checkable — exact match, ±2% tolerance, IoU ≥ 0.5. No LLM judge anywhere in the loop. |
| *"What about video / 3D?"* | The `BaseTaskGenerator` interface is domain-agnostic — return `image + question + ground_truth`. The stress layer and grading engine need no changes to accept new generators. |
| *"How do you handle API failures mid-demo?"* | Demo-safe mode: JSON cache first, deterministic mock fallback on any timeout/rate-limit/missing key. A live presentation never dies — and every record is tagged `source: live\|cache\|mock` so you always know what you're looking at. |
| *"What's the engineering reuse?"* | `utils/exporter.py` writes HuggingFace Parquet, a harness-compatible ZIP, and an audit report; `fuzzer/visual_fuzzer.py` is a drop-in robustness probe for *any* `(image, question, answer_fn)` triple — including models we don't ship presets for. |
