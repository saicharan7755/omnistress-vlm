# OmniStress-VLM — 3-Minute Live Demo Script

> Stage directions in *italics*, spoken lines in plain text, screen actions in
> **bold**. Timings assume the dashboard is pre-loaded with a seeded demo run
> (zero API latency) — see the contingency note at the end.

---

## 0:00–0:30 · HOOK — "The benchmarks we trust are already contaminated"

*Stand beside the hero. **Scroll to the hero stat strip.***

> Every headline number you've read this year — GPT-4o "78% on ChartQA",
> Claude "beats humans on MM-Vet" — was measured on benchmarks that shipped
> **before** the training cutoff. HumanEval leaked into pretraining corpora
> within weeks. ChartQA's 2,800 human-written questions are now, statistically
> speaking, in somebody's training set.
>
> You cannot audit a benchmark you cannot regenerate. So we built one you
> can — **OmniStress-VLM**: a Visual Task Factory where every image, every
> question and every ground-truth answer is *computed* at runtime, from the
> same render call that produced the pixels. Zero contamination is not a
> claim we make — it's a property of the architecture.

---

## 0:30–1:15 · THE SOLUTION — parametric generation, 100% mathematical ground truth

***Click the Live Testing Ground tab.** Pick a chart task. Toggle
**Ground truth → Both** to reveal green GT boxes over the model's red
predictions.*

> Here's a chart that has never existed before — generated two seconds ago
> from seed `42`. The bars you see, the legend, the rotated axis labels: all
> randomized. And the answer — *"East Region, increase, 148.3, ±2%"* — isn't
> scraped or human-labeled. It's read from **the same NumPy array that was
> handed to Matplotlib**. The bounding box? Measured from the renderer's own
> window extent, sub-pixel.
>
> *Point at the Hidden Ground Truth card.*
>
> Every task ships with its answer, its **tolerance window**, its boxes and
> the *rationale* — how the answer was derived. Then a **stress layer** takes
> that clean render through four levels: low-contrast palette shift, visual
> noise with distractor annotations, and severe blur-plus-rotation-plus-
> downscale. Labels never change — only how hard they are to read.
>
> *Point at the Ground-truth integrity card.*
>
> And because a benchmark is only as good as its own correctness, eleven
> automated checks verify every sample — box bounds, answer↔target
> consistency, same-seed byte-identical determinism. **880 samples swept,
> zero defects.**

---

## 1:15–2:00 · THE "AHA!" — clean pass → adversarial collapse

***Open the Robustness Fuzzer tab.** Select a chart task, model GPT-4o,
**click ⚡ Auto-Find Breaking Point**. Watch the frames animate.*

> Watch this. Severity zero — the clean chart. GPT-4o answers **correctly**.
> Now the search binary-seeks across three axes — noise σ, contrast α,
> distractor density N — calling the model on every perturbed frame.
>
> *The animation steps through frames; the verdict flips.*
>
> **There.** Severity 0.59: σ=35, α=0.50, 35 distractors. The answer flips
> from correct to a **confident hallucination**. That's the exact frame where
> this model breaks — not an average over a dataset, a *coordinate*.
>
> *Point at the Robustness Index.*
>
> **R = 58.6 out of 100.** The model tolerated just under 60% of maximum
> distortion before failing. Drag the slider manually and you can walk up to
> the cliff yourself. Run the same search on LLaVA and R collapses — minor
> noise, immediate hallucination. *This* is the number static accuracy
> hides.

---

## 2:00–2:45 · ARCHITECTURE & IMPACT

***Scroll to the Breaking Point Matrix, then the Model Arena.***

> Four lines of architecture:
>
> **One — zero contamination.** Tasks are generated from seeds at eval time.
> Nothing to leak, because nothing existed yesterday. Eleven generators
> across four domains — charts, spatial reasoning, UI layout, dense OCR —
> in three difficulty tiers, plus four adversarial scenarios engineered from
> documented VLM failure modes: depth-occlusion illusions, deceptive
> truncated axes, 9-pixel micro-typography, mirrored coordinate frames.
>
> **Two — deterministic grading, no LLM in the loop.** Exact match for
> categorical, dynamic ±2% tolerance for numerical, IoU ≥ 0.5 for boxes.
> Every verdict is reproducible byte-for-byte.
>
> **Three — the diagnostic engine.** *Gesture at the heatmap.* This is the
> whole thesis in one grid: accuracy across domain × stress level, per
> model, with the **failure cliff** marked — the exact perturbation level
> where each model drops below 50%. GPT-4o holds to level 3. Gemini breaks
> at level 1. Open-source 7B models break **on the clean image**. You don't
> get "the model scored 70%" — you get *where* it fails and *how*:
> OCR brittleness, spatial hallucination, calculation error.
>
> **Four — it exports.** HuggingFace Parquet, a standard benchmark ZIP, a
> printed audit report. Anyone can rerun, extend, or challenge it.

---

## 2:45–3:00 · CALL TO ACTION & CONCLUSION

*Face the judges.*

> Static benchmarks answered "how smart is the model?" We think the useful
> question for 2026 is **"how far can you push this model before it starts
> lying to you?"** — and that number should be measured per-capability,
> per-perturbation, on demand.
>
> OmniStress-VLM is open, contamination-proof, and takes one command to
> point at any multimodal API you have a key for. Clone it, break your
> favorite model, and file the failing frame as an issue.
>
> **`pip install -r requirements.txt && streamlit run app.py`** — thank you.

---

## Contingency notes (for the presenter)

| Situation | Do this |
|---|---|
| **No API keys** (demo mode, default) | Everything above still works — the demo answer functions are deterministic simulations with realistic per-model skill profiles, so the same task always breaks at the same frame. Say plainly: *"this run is a deterministic replay; add OPENAI_API_KEY and every call is live."* |
| **Live API latency** during the fuzzer | Pre-select a *tier-1* task (single bar chart) — fewer pixels, faster responses. The baseline gate and binary search need ≤10 calls per axis. |
| **Benchmark run takes >5 s** | It's already seeded: press **Run Live Benchmark** once before the demo starts; results come from the JSON cache instantly. |
| **Slider seems "too easy" to break** | That's the point — low R *is* the finding. Contrast it with a second model to show the index discriminates. |
| **Judge asks for real numbers** | Run `python -m evaluator.runner --models gpt-4o claude-3.5-sonnet --levels 0 1 2 3` live on stage; results land in `results.json` and the dashboard. |
