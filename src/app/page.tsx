import type { Metadata } from "next";
import { db } from "@/db";
import { sql } from "drizzle-orm";
import { TopBar } from "@/components/TopBar";
import Reveal from "@/components/Reveal";
import TestingGround from "@/components/TestingGround";
import { BreakingPointMatrix, Arena } from "@/components/DiagnosticMatrix";
import { ExportPanel } from "@/components/ExportPanel";
import { ArenaFilters } from "@/components/ArenaFilters";
import Link from "next/link";

export const dynamic = "force-dynamic";

export const metadata: Metadata = {
  title: "OmniStress-VLM · Parametric Visual Reasoning & Stress-Testing Benchmark",
  description:
    "A Visual Task Factory that generates image tasks with 100% programmatic ground truth, applies four levels of adversarial visual stress, and evaluates VLMs with deterministic grading.",
};

const GENERATORS = [
  {
    name: "SimpleBarChartGenerator",
    domain: "Charts",
    img: "/images/samples/simple-bar.png",
    tier: "TIER 1",
    body: "Warm-up: a single bar series with the value printed above every bar. Measures chart literacy — which bar, what value — before multi-series or deceptive scaling enters the picture.",
    tags: ["warm-up", "value labels", "arg-max"],
  },
  {
    name: "ShapeCountGenerator",
    domain: "Spatial",
    img: "/images/samples/shape-count.png",
    tier: "TIER 1",
    body: "Warm-up: non-overlapping shapes on a jittered 3×3 grid. Count a colour+shape pair, name the colour of a unique shape, or count everything — exact geometry boxes, no occlusion.",
    tags: ["warm-up", "counting", "no occlusion"],
  },
  {
    name: "LargeTextOCRGenerator",
    domain: "OCR",
    img: "/images/samples/large-text.png",
    tier: "TIER 1",
    body: "Warm-up: 46–60px high-contrast words with an amber highlight frame. Read the highlighted word, locate a word's box, or count words — plain reading before micro-typography.",
    tags: ["warm-up", "highlight", "reading"],
  },
  {
    name: "SimpleWireframeGenerator",
    domain: "UI",
    img: "/images/samples/simple-wireframe.png",
    tier: "TIER 1",
    body: "Warm-up: one header, one field, two buttons. Read the primary button label or its bounding box — the whole layout legible at a glance.",
    tags: ["warm-up", "buttons", "bbox"],
  },
  {
    name: "ChartGenerator",
    domain: "Charts",
    img: "/images/samples/chart-clean.jpg",
    tier: "TIER 2",
    body: "Grouped / stacked bars, lines, scatter. Randomized palettes, custom legends, rotated axis labels. Values, arg-maxes, deltas and shares are read from the same arrays handed to Matplotlib.",
    tags: ["numerical", "legend", "rotated ticks"],
  },
  {
    name: "SpatialGeometryGenerator",
    domain: "Spatial",
    img: "/images/samples/spatial-clean.png",
    tier: "TIER 2",
    body: "Overlapping shapes with per-shape pixel masks: occlusion fractions, z-order, and relative-position queries (“what is directly below the blue triangle?”) verified geometrically.",
    tags: ["occlusion", "z-order", "relative position"],
  },
  {
    name: "UIWireframeGenerator",
    domain: "UI",
    img: "/images/samples/ui-wireframe.jpg",
    tier: "TIER 2",
    body: "Synthetic dashboards — top bar, sidebar nav, KPI cards, form fields, data table, action buttons — with sub-pixel element bounding boxes for localization and OCR questions.",
    tags: ["bboxes", "layout", "table cells"],
  },
  {
    name: "DepthOcclusionGenerator",
    domain: "Spatial",
    img: "/images/samples/depth-occlusion.png",
    tier: "TIER 3",
    body: "Translucent shapes at α=168 layered by z-index with numbered tags. The question targets the lowest depth layer — models habitually report the most salient top shape instead.",
    tags: ["adversarial", "depth", "translucency"],
  },
  {
    name: "DeceptiveChartGenerator",
    domain: "Charts",
    img: "/images/samples/deceptive-chart.jpg",
    tier: "TIER 3",
    body: "Dual-axis chart with truncated Y-axes, an inverted right axis and red=positive / green=negative semantics. Ground truth extracts true values and detects trend reversal.",
    tags: ["adversarial", "truncated axis", "inverted"],
  },
  {
    name: "MicroOCRGenerator",
    domain: "OCR",
    img: "/images/samples/micro-ocr.png",
    tier: "TIER 3",
    body: "Dense 9px mixed-font tables, half-pitch grid lines, rotated margin annotations and a flowchart strip. Every cell carries a sub-pixel textbbox measured after supersampling.",
    tags: ["adversarial", "9px glyphs", "sub-pixel"],
  },
  {
    name: "CoordinateInversionGenerator",
    domain: "Spatial",
    img: "/images/samples/coord-inversion.png",
    tier: "TIER 3",
    body: "Frames whose origin sits at the bottom-right, top-right, or is rotated 90°/mirrored. Frame-relative vs screen-relative questions are computed by transforming coordinates.",
    tags: ["adversarial", "mirrored frame", "transform"],
  },
] as const;

const STRESS = [
  {
    lvl: "L0",
    name: "Clean",
    img: "/images/samples/spatial-clean.png",
    body: "Identity. The untouched programmatic render — every answer verifiable from render parameters.",
    ops: ["identity"],
  },
  {
    lvl: "L1",
    name: "Low Contrast",
    img: "/images/samples/chart-clean.jpg",
    body: "Contrast crushed to 0.45–0.68, desaturated, then a duotone / channel-swap / tint wash.",
    ops: ["contrast", "saturation", "palette shift"],
  },
  {
    lvl: "L2",
    name: "Visual Noise",
    img: "/images/samples/chart-noise.jpg",
    body: "Clutter strokes, distractor annotations, axis noise, film grain and vignette — masked away from GT boxes so labels stay valid.",
    ops: ["clutter", "distractors", "axis noise", "grain"],
  },
  {
    lvl: "L3",
    name: "Severe",
    img: "/images/samples/spatial-severe.png",
    body: "Gaussian blur 1.4–2.6px, ±14° rotation, 0.55–0.74× downscale-upscale and block quantization.",
    ops: ["blur", "rotate", "downscale", "quantize"],
  },
] as const;

export default async function HomePage() {
  let dbOk = false;
  try {
    await db.execute(sql`select 1`);
    dbOk = true;
  } catch {
    dbOk = false;
  }

  return (
    <>
      <TopBar />

      <main id="top" className="relative z-10">
        {/* ============================= HERO ============================= */}
        <section className="relative min-h-[92vh] overflow-hidden pt-14">
          <div className="absolute inset-0">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src="/images/hero-lab.jpg"
              alt=""
              className="h-full w-full object-cover object-center opacity-45"
            />
            <div className="absolute inset-0 bg-gradient-to-b from-[#0A0E14]/70 via-[#0A0E14]/55 to-[#0A0E14]" />
            <div className="absolute inset-0 bg-gradient-to-r from-[#0A0E14] via-transparent to-transparent" />
          </div>

          <div className="relative mx-auto flex min-h-[calc(92vh-3.5rem)] max-w-[1400px] flex-col justify-center px-5 py-16 sm:px-8">
            <Reveal>
              <div className="kicker">
                Visual Task Factory · Hackathon Build 2026
              </div>
              <h1 className="hero-title mt-5 max-w-[16ch]">
                Stress-test how models <em>actually</em> see.
              </h1>
              <p className="mt-6 max-w-[58ch] text-[16.5px] leading-relaxed text-[#A9B6CA]">
                OmniStress-VLM generates visual tasks <b className="text-[#E6EDF7]">programmatically</b>{" "}
                — image, question and ground truth derived from the same render
                parameters — then applies four levels of adversarial visual
                stress and grades GPT-4o, Claude 3.5 Sonnet and Gemini 1.5 Pro
                with a deterministic, LLM-free engine.
              </p>

              <div className="mt-9 flex flex-wrap gap-3">
                <a href="#ground" className="btn-primary">
                  Open testing ground
                </a>
                <a href="#matrix" className="btn-ghost">
                  View breaking points
                </a>
              </div>

                <dl className="mt-14 grid max-w-4xl grid-cols-2 gap-px overflow-hidden rounded-xl border border-[#1E2836] bg-[#1E2836] sm:grid-cols-4">
                {[
                  ["11", "task generators"],
                  ["3", "difficulty tiers"],
                  ["100%", "verified ground truth"],
                  ["384", "graded evaluations"],
                ].map(([v, k]) => (
                  <div key={k} className="bg-[#0D131C] px-5 py-4">
                    <dt className="font-mono text-[26px] font-bold tracking-tight text-[#FFB020]">
                      {v}
                    </dt>
                    <dd className="mt-1 font-mono text-[10.5px] uppercase tracking-[0.16em] text-[#8A97AB]">
                      {k}
                    </dd>
                  </div>
                ))}
              </dl>
            </Reveal>
          </div>
        </section>

        {/* ========================= 01 FACTORY ========================== */}
        <section id="factory" className="mx-auto max-w-[1400px] px-5 py-24 sm:px-8">
          <Reveal>
            <div className="section-num">01 — CORE GENERATORS</div>
            <h2 className="section-title mt-3">
              Eleven generators. Zero human labels.
            </h2>
            <p className="section-lede mt-4">
              Every task ships as <code className="text-[#FFB020]">image + question + ground_truth</code>{" "}
              where the answer, its tolerance window and every bounding box are
              computed from the render call itself — so accuracy is verifiable
              by construction, never by crowd judgment. Four tiers-1 warm-ups,
              three tier-2 baselines and four tier-3 adversarial scenarios form
              the difficulty ladder.
            </p>
          </Reveal>

          <div className="mt-10 grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
            {GENERATORS.map((g, i) => (
              <Reveal key={g.name} delay={i * 60}>
                <article className="panel group flex h-full flex-col overflow-hidden">
                  <div className="relative aspect-[16/10] overflow-hidden border-b border-[#1E2836] bg-black">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={g.img}
                      alt={`${g.name} sample output`}
                      className="h-full w-full object-cover object-top transition-transform duration-700 group-hover:scale-[1.04]"
                    />
                    <span className="absolute left-3 top-3 rounded border border-[#1E2836] bg-[#0A0E14]/85 px-2 py-1 font-mono text-[10px] font-bold tracking-wider text-[#FFB020]">
                      {g.tier}
                    </span>
                    <span className="absolute right-3 top-3 rounded border border-[#1E2836] bg-[#0A0E14]/85 px-2 py-1 font-mono text-[10px] font-bold tracking-wider text-[#8A97AB]">
                      {g.domain.toUpperCase()}
                    </span>
                  </div>
                  <div className="flex flex-1 flex-col p-5">
                    <h3 className="font-mono text-[14px] font-bold text-[#E6EDF7]">
                      {g.name}
                    </h3>
                    <p className="mt-2 flex-1 text-[13px] leading-relaxed text-[#8A97AB]">
                      {g.body}
                    </p>
                    <div className="mt-4 flex flex-wrap gap-1.5">
                      {g.tags.map((t) => (
                        <span key={t} className="op-chip">
                          {t}
                        </span>
                      ))}
                    </div>
                  </div>
                </article>
              </Reveal>
            ))}
          </div>
        </section>

        {/* ========================== 02 STRESS ========================== */}
        <section id="stress" className="hairline">
          <div className="mx-auto max-w-[1400px] px-5 py-24 sm:px-8">
            <Reveal>
              <div className="section-num">02 — ADVERSARIAL STRESS LAYER</div>
              <h2 className="section-title mt-3">
                Four levels. Cumulative, deterministic, label-preserving.
              </h2>
              <p className="section-lede mt-4">
                Perturbations change <i>how</i> the answer looks, never{" "}
                <i>what</i> it is. Clutter is masked away from ground-truth
                boxes, and the full operation log ships with every sample.
              </p>
            </Reveal>

            <div className="mt-10 grid gap-4 md:grid-cols-2 xl:grid-cols-4">
              {STRESS.map((s, i) => (
                <Reveal key={s.lvl} delay={i * 70}>
                  <div className="panel flex h-full flex-col overflow-hidden">
                    <div className="relative aspect-[4/3] border-b border-[#1E2836] bg-black">
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img
                        src={s.img}
                        alt={`Stress level ${s.lvl}`}
                        className="h-full w-full object-cover"
                        style={{
                          filter:
                            i === 0
                              ? "none"
                              : i === 1
                                ? "contrast(0.62) saturate(0.5)"
                                : i === 2
                                  ? "contrast(0.62) saturate(0.5)"
                                  : "contrast(0.62) saturate(0.5) blur(1.1px)",
                        }}
                      />
                      <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-[#0A0E14] to-transparent px-4 pb-3 pt-8">
                        <span className="font-mono text-[22px] font-bold tracking-tight text-[#FFB020]">
                          {s.lvl}
                        </span>
                        <span className="ml-2 font-mono text-[12px] font-bold uppercase tracking-wider text-[#E6EDF7]">
                          {s.name}
                        </span>
                      </div>
                    </div>
                    <div className="flex flex-1 flex-col p-5">
                      <p className="flex-1 text-[13px] leading-relaxed text-[#8A97AB]">
                        {s.body}
                      </p>
                      <div className="mt-4 flex flex-wrap gap-1.5">
                        {s.ops.map((o) => (
                          <span key={o} className="op-chip">
                            {o}
                          </span>
                        ))}
                      </div>
                    </div>
                  </div>
                </Reveal>
              ))}
            </div>
          </div>
        </section>

        {/* ====================== 03 TESTING GROUND ====================== */}
        <section id="ground" className="hairline">
          <div className="mx-auto max-w-[1400px] px-5 py-24 sm:px-8">
            <Reveal>
              <div className="flex flex-wrap items-end justify-between gap-6">
                <div>
                  <div className="section-num">03 — LIVE TESTING GROUND</div>
                  <h2 className="section-title mt-3">
                    Stimulus, truth, output, verdict.
                  </h2>
                </div>
                <div className="flex flex-wrap gap-2 font-mono text-[11px]">
                  <span className="op-chip text-[#2BD98A]">■ ground truth</span>
                  <span className="op-chip text-[#FF5C7A]">■ prediction</span>
                  <span className="op-chip">toggle overlays</span>
                </div>
              </div>
              <p className="section-lede mt-4">
                Pick a task, toggle between ground-truth and model-predicted
                boxes, and inspect the full chain: hidden answer, tolerance
                window, raw model output, structured parse and the PASS/FAIL
                badge with error attribution.
              </p>
            </Reveal>

            <div className="mt-10">
              <TestingGround />
            </div>
          </div>
        </section>

        {/* ========================= 04 MATRIX =========================== */}
        <section id="matrix" className="hairline bg-[#080C12]">
          <div className="mx-auto max-w-[1400px] px-5 py-24 sm:px-8">
            <Reveal>
              <div className="section-num">04 — THE VLM BREAKING POINT</div>
              <h2 className="section-title mt-3">
                Where accuracy falls off the cliff.
              </h2>
              <p className="section-lede mt-4">
                Domain × stress level, per model. The red marker flags the exact
                perturbation level where the selected model drops below 50%
                accuracy — the diagnostic signature separates OCR brittleness
                from spatial hallucination and calculation error.
              </p>
            </Reveal>

            <div className="mt-10">
              <BreakingPointMatrix />
            </div>
          </div>
        </section>

        {/* ========================== 05 ARENA =========================== */}
        <section id="arena" className="hairline">
          <div className="mx-auto max-w-[1400px] px-5 py-24 sm:px-8">
            <Reveal>
              <div className="section-num">05 — MODEL ARENA</div>
              <h2 className="section-title mt-3">
                Six models, five axes of failure.
              </h2>
              <p className="section-lede mt-4">
                Ranked by overall accuracy with spatial reasoning, numerical
                precision, mean IoU and latency alongside. Filter by stress
                level and domain to isolate a capability.
              </p>
            </Reveal>

            <div className="mt-8">
              <ArenaFilters>
                <Arena />
              </ArenaFilters>
            </div>
          </div>
        </section>

        {/* ========================== 06 EXPORT ========================== */}
        <section id="export" className="hairline bg-[#080C12]">
          <div className="mx-auto max-w-[1400px] px-5 py-24 sm:px-8">
            <Reveal>
              <div className="section-num">06 — EXPORT</div>
              <h2 className="section-title mt-3">Take the suite with you.</h2>
              <p className="section-lede mt-4">
                One click downloads the generated image–question–answer pairs
                with ground truth, tolerances, boxes and every evaluation
                record.
              </p>
            </Reveal>
            <div className="mt-10">
              <ExportPanel />
            </div>
          </div>
        </section>

        {/* ========================== FOOTER ============================= */}
        <footer className="hairline">
          <div className="mx-auto max-w-[1400px] px-5 py-16 sm:px-8">
            <div className="grid gap-10 md:grid-cols-[1.4fr_1fr_1fr]">
              <div>
                <div className="flex items-center gap-2.5">
                  <svg width="24" height="24" viewBox="0 0 32 32" aria-hidden="true">
                    <rect x="1" y="1" width="30" height="30" rx="7" fill="#0D131C" stroke="#2A3648" />
                    <path d="M9 21.5 L16 8.5 L23 21.5 Z" fill="none" stroke="#FFB020" strokeWidth="2.1" strokeLinejoin="round" />
                    <circle cx="16" cy="17.4" r="3.4" fill="none" stroke="#2BD98A" strokeWidth="2.1" />
                    <rect x="20.5" y="6.5" width="5" height="5" fill="#FF5C7A" opacity="0.9" />
                  </svg>
                  <span className="font-mono text-[13px] font-bold text-[#E6EDF7]">
                    OmniStress<span className="text-[#FFB020]">-VLM</span>
                  </span>
                </div>
                <p className="mt-4 max-w-[46ch] text-[13.5px] leading-relaxed text-[#8A97AB]">
                  Parametric Visual Reasoning &amp; Stress-Testing Benchmark
                  Engine. Programmatic generation → adversarial perturbation →
                  async multi-model harness → deterministic grading →
                  diagnostic dashboard.
                </p>
                <div className="mt-5 flex flex-wrap items-center gap-3 font-mono text-[11px]">
                  <span
                    className={`rounded border px-2 py-1 ${
                      dbOk
                        ? "border-[#2BD98A]/50 bg-[#2BD98A]/10 text-[#2BD98A]"
                        : "border-[#FFB020]/50 bg-[#FFB020]/10 text-[#FFB020]"
                    }`}
                  >
                    postgres · {dbOk ? "connected" : "standby"}
                  </span>
                  <span className="rounded border border-[#1E2836] px-2 py-1 text-[#8A97AB]">
                    next.js · drizzle · streamlit
                  </span>
                </div>
              </div>

              <div>
                <div className="label">Pipeline</div>
                <ul className="mt-4 space-y-2 font-mono text-[12.5px] text-[#8A97AB]">
                  {[
                    "generators/ → PIL + Matplotlib",
                    "stress_layer/ → 4 levels",
                    "evaluator/runner.py → asyncio",
                    "evaluator/grading.py → IoU / tol",
                    "app.py → Streamlit console",
                  ].map((l) => (
                    <li key={l} className="flex gap-2">
                      <span className="text-[#FFB020]">▸</span>
                      {l}
                    </li>
                  ))}
                </ul>
              </div>

              <div>
                <div className="label">Verification</div>
                <ul className="mt-4 space-y-2 font-mono text-[12.5px] text-[#8A97AB]">
                  {[
                    "python tests/test_grading.py",
                    "python -m evaluator.runner --demo",
                    "streamlit run app.py",
                  ].map((l) => (
                    <li key={l} className="flex gap-2">
                      <span className="text-[#2BD98A]">▸</span>
                      {l}
                    </li>
                  ))}
                </ul>
                <Link
                  href="#top"
                  className="mt-6 inline-block font-mono text-[11.5px] uppercase tracking-widest text-[#FFB020] hover:underline"
                >
                  ↑ back to top
                </Link>
              </div>
            </div>

            <div className="hairline mt-12 flex flex-wrap items-center justify-between gap-3 pt-6 font-mono text-[11px] text-[#5B6678]">
              <span>© 2026 OmniStress-VLM · built for the Visual Task Factory challenge</span>
              <span>ground truth is derived from render parameters — never from a model</span>
            </div>
          </div>
        </footer>
      </main>
    </>
  );
}
