"use client";

import { useMemo, useState } from "react";
import tasks from "@/lib/tasks.json";
import type { Task } from "@/lib/types";

const TASKS = tasks as unknown as Task[];

type OverlayMode = "gt" | "pred" | "both" | "none";

function pct(v: number, total: number) {
  return `${(v / total) * 100}%`;
}

export default function TestingGround() {
  const [idx, setIdx] = useState(0);
  const [overlay, setOverlay] = useState<OverlayMode>("gt");
  const task = TASKS[idx];

  const parsed = useMemo(() => {
    try {
      return JSON.parse(task.rawOutput) as {
        answer: unknown;
        boxes: { box: number[] }[];
        confidence: number;
        reasoning: string;
      };
    } catch {
      return null;
    }
  }, [task]);

  const verdict = task.passed ? "PASS" : "FAIL";

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
      {/* ---------------- left: stimulus ---------------- */}
      <div className="lg:col-span-7">
        <div className="panel p-3">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap gap-1.5">
              {TASKS.map((t, i) => (
                <button
                  key={t.id}
                  onClick={() => setIdx(i)}
                  className={`chip ${i === idx ? "chip-on" : ""}`}
                  title={t.question}
                >
                  {t.generator.replace(/_/g, " ")} · L{t.stressLevel}
                </button>
              ))}
            </div>
            <div className="flex gap-1.5">
              {(
                [
                  ["gt", "Ground truth"],
                  ["pred", "Prediction"],
                  ["both", "Both"],
                  ["none", "None"],
                ] as [OverlayMode, string][]
              ).map(([k, label]) => (
                <button
                  key={k}
                  onClick={() => setOverlay(k)}
                  className={`chip ${overlay === k ? "chip-on" : ""}`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="relative overflow-hidden rounded-lg border border-[#1E2836] bg-black">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={task.image}
              alt={`Synthetic ${task.generator} stimulus`}
              className="block w-full"
            />
            <svg
              className="pointer-events-none absolute inset-0 h-full w-full"
              viewBox={`0 0 ${task.size[0]} ${task.size[1]}`}
              preserveAspectRatio="none"
            >
              {(overlay === "gt" || overlay === "both") &&
                task.boxes.map((b, i) => (
                  <g key={`g${i}`}>
                    <rect
                      x={b.box[0]}
                      y={b.box[1]}
                      width={b.box[2] - b.box[0]}
                      height={b.box[3] - b.box[1]}
                      fill="none"
                      stroke="#2BD98A"
                      strokeWidth={3}
                      strokeDasharray={b.role === "target" ? "0" : "10 8"}
                    />
                    <text
                      x={b.box[0] + 4}
                      y={b.box[1] - 6 > 12 ? b.box[1] - 6 : b.box[1] + 18}
                      fill="#2BD98A"
                      fontSize={20}
                      fontWeight={700}
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      {b.label}
                    </text>
                  </g>
                ))}
              {(overlay === "pred" || overlay === "both") &&
                task.predBoxes.map((b, i) => (
                  <rect
                    key={`p${i}`}
                    x={b.box[0]}
                    y={b.box[1]}
                    width={b.box[2] - b.box[0]}
                    height={b.box[3] - b.box[1]}
                    fill="rgba(255,92,122,0.10)"
                    stroke="#FF5C7A"
                    strokeWidth={3}
                  />
                ))}
            </svg>
            <div className="absolute bottom-0 left-0 right-0 flex flex-wrap items-center gap-3 bg-gradient-to-t from-black/90 to-transparent px-3 pb-2 pt-8 font-mono text-[11px] tracking-wide text-[#8A97AB]">
              <span className="text-[#2BD98A]">■ ground truth</span>
              <span className="text-[#FF5C7A]">■ model prediction</span>
              <span className="ml-auto">
                {task.size[0]}×{task.size[1]}px · seed-stable
              </span>
            </div>
          </div>

          <p className="mt-3 text-[15px] leading-relaxed text-[#E6EDF7]">
            <span className="mr-2 font-mono text-[11px] uppercase tracking-[0.18em] text-[#FFB020]">
              Question
            </span>
            {task.question}
          </p>

          <div className="mt-3 flex flex-wrap gap-1.5">
            {task.stressOps.map((op) => (
              <span key={op} className="op-chip">
                {op}
              </span>
            ))}
          </div>
        </div>
      </div>

      {/* ---------------- right: verdict stack ---------------- */}
      <div className="flex flex-col gap-4 lg:col-span-5">
        <div
          className={`panel p-4 ${task.passed ? "ring-1 ring-[#2BD98A]/40" : "ring-1 ring-[#FF5C7A]/50"}`}
        >
          <div className="flex items-start justify-between gap-3">
            <div>
              <div className="label">Match verdict</div>
              <div
                className="mt-1 font-mono text-3xl font-bold tracking-tight"
                style={{ color: task.passed ? "#2BD98A" : "#FF5C7A" }}
              >
                {verdict}
              </div>
            </div>
            <div className="text-right">
              <div className="label">Error attribution</div>
              <div className="mt-1 font-mono text-xs font-semibold text-[#FFB020]">
                {task.errorType}
              </div>
              <div className="mt-2 inline-block rounded border border-[#1E2836] px-2 py-0.5 font-mono text-[10px] font-bold tracking-wider text-[#8A97AB]">
                TIER {task.tier} ·{" "}
                {task.tier === 1 ? "warm-up" : task.tier === 2 ? "baseline" : "adversarial"}
              </div>
              <div className="mt-2 font-mono text-[11px] text-[#8A97AB]">
                {task.model} · {task.latencyMs}ms · {task.tokens} tok
              </div>
            </div>
          </div>
          <div className="mt-3 grid grid-cols-3 gap-2 font-mono text-[11px]">
            <div className="stat">
              <span className="label">answer type</span>
              <b>{task.answerType}</b>
            </div>
            <div className="stat">
              <span className="label">tolerance</span>
              <b>
                ±{task.tolerance.rel * 100}% / {task.tolerance.abs}
              </b>
            </div>
            <div className="stat">
              <span className="label">confidence</span>
              <b>{task.confidence.toFixed(2)}</b>
            </div>
          </div>
        </div>

        <div className="panel p-4">
          <div className="label mb-2">Hidden ground truth</div>
          <div className="gt-answer">{task.answerDisplay}</div>
          <p className="mt-2 text-[12.5px] leading-relaxed text-[#8A97AB]">
            {task.rationale}
          </p>
          <div className="mt-3 label">GT boxes [x1, y1, x2, y2]</div>
          <pre className="codeblock mt-1">
            {JSON.stringify(task.boxes.slice(0, 4), null, 1)}
            {task.boxes.length > 4 ? `\n… ${task.boxes.length - 4} more` : ""}
          </pre>
        </div>

        <div className="panel p-4">
          <div className="label mb-2">Model raw output</div>
          <pre className="codeblock">{task.rawOutput}</pre>
          <div className="mt-3 label">Structured parsed output</div>
          <div className="mt-1 grid grid-cols-2 gap-2 font-mono text-[12px]">
            <div className="stat">
              <span className="label">answer</span>
              <b className="truncate">
                {parsed ? String(parsed.answer) : "—"}
              </b>
            </div>
            <div className="stat">
              <span className="label">boxes returned</span>
              <b>{parsed?.boxes?.length ?? 0}</b>
            </div>
          </div>
          <p className="mt-2 text-[12.5px] leading-relaxed text-[#8A97AB]">
            {parsed?.reasoning ?? "—"}
          </p>
        </div>
      </div>
    </div>
  );
}
