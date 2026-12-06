"use client";

import { useState } from "react";
import tasks from "@/lib/tasks.json";
import records from "@/lib/records.json";
import leaderboard from "@/lib/leaderboard.json";
import type { Task } from "@/lib/types";

const TASKS = tasks as unknown as Task[];

export function ExportPanel() {
  const [done, setDone] = useState<string | null>(null);

  function download(name: string, data: unknown) {
    const blob = new Blob([JSON.stringify(data, null, 1)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = name;
    a.click();
    URL.revokeObjectURL(url);
    setDone(name);
    setTimeout(() => setDone(null), 4000);
  }

  const suite = {
    benchmark: "OmniStress-VLM",
    version: "1.0.0",
    exported_at: new Date().toISOString(),
    generators: [...new Set(TASKS.map((t) => t.generator))],
    stress_levels: ["clean", "low_contrast", "visual_noise", "severe"],
    tasks: TASKS.map((t) => ({
      task_id: t.id,
      domain: t.domain,
      generator: t.generator,
      stress_level: t.stressLevel,
      question: t.question,
      ground_truth: {
        answer: t.answer,
        answer_type: t.answerType,
        tolerance: t.tolerance,
        boxes: t.boxes,
        rationale: t.rationale,
      },
      model_output: {
        model: t.model,
        passed: t.passed,
        error_type: t.errorType,
        latency_ms: t.latencyMs,
        confidence: t.confidence,
        raw: t.rawOutput,
      },
      image: t.image,
    })),
  };

  const evaluations = {
    benchmark: "OmniStress-VLM",
    records,
    aggregates: leaderboard,
  };

  return (
    <div className="grid gap-4 md:grid-cols-3">
      <div className="panel flex flex-col p-5">
        <div className="label">Dataset</div>
        <div className="mt-1 text-[15px] font-semibold text-[#E6EDF7]">
          Image / question / answer suite
        </div>
        <p className="mt-1 flex-1 text-[12.5px] leading-relaxed text-[#8A97AB]">
          {TASKS.length} showcase tasks with verified ground truth, tolerance
          windows, sub-pixel boxes and model verdicts.
        </p>
        <button
          onClick={() => download("omnistress_suite.json", suite)}
          className="btn-primary mt-3"
        >
          ⤓ Export JSON
        </button>
      </div>

      <div className="panel flex flex-col p-5">
        <div className="label">Evaluations</div>
        <div className="mt-1 text-[15px] font-semibold text-[#E6EDF7]">
          Raw records + aggregates
        </div>
        <p className="mt-1 flex-1 text-[12.5px] leading-relaxed text-[#8A97AB]">
          {records.length} evaluation records across 6 models — latency, tokens,
          error taxonomy, per-domain × per-level accuracy matrices.
        </p>
        <button
          onClick={() => download("omnistress_evaluations.json", evaluations)}
          className="btn-primary mt-3"
        >
          ⤓ Export JSON
        </button>
      </div>

      <div className="panel flex flex-col p-5 ring-1 ring-[#FFB020]/40">
        <div className="label text-[#FFB020]">Full harness</div>
        <div className="mt-1 text-[15px] font-semibold text-[#E6EDF7]">
          Run the real benchmark
        </div>
        <p className="mt-1 flex-1 text-[12.5px] leading-relaxed text-[#8A97AB]">
          The Streamlit platform regenerates the full matrix (domains × stress
          levels × models) and exports a ZIP with every PNG.
        </p>
        <pre className="codeblock mt-3">streamlit run app.py
python -m evaluator.runner --demo \
  --models gpt-4o claude-3.5-sonnet</pre>
      </div>

      {done && (
        <div className="md:col-span-3 rounded-lg border border-[#2BD98A]/50 bg-[#2BD98A]/10 px-4 py-2 font-mono text-xs text-[#2BD98A]">
          ✓ downloaded {done}
        </div>
      )}
    </div>
  );
}
