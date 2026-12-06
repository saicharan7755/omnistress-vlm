"use client";

import { useMemo, useState } from "react";
import records from "@/lib/records.json";
import leaderboard from "@/lib/leaderboard.json";
import type { Aggregate, Record_ } from "@/lib/types";
import { DOMAINS, LEVELS } from "@/lib/types";
import { useArenaFilters } from "@/components/ArenaFilters";

const RECS = records as unknown as Record_[];
const AGGS = leaderboard as unknown as Aggregate[];

function cellColor(pct: number): string {
  // 0% -> deep crimson, 50% -> amber, 100% -> mint
  if (pct >= 50) {
    const t = (pct - 50) / 50;
    return `rgb(${Math.round(255 - 212 * t)}, ${Math.round(176 + 41 * t)}, ${Math.round(32 + 106 * t)})`;
  }
  const t = pct / 50;
  return `rgb(${Math.round(92 + 163 * t)}, ${Math.round(31 + 145 * t)}, ${Math.round(51 - 19 * t)})`;
}

export function BreakingPointMatrix() {
  const [model, setModel] = useState(AGGS[0]?.model ?? "");

  const grid = useMemo(() => {
    return LEVELS.map((lvl) => {
      const cells = DOMAINS.map((d) => {
        const sub = RECS.filter(
          (r) => r.model === model && r.domain === d.key && r.stress_level === lvl.key,
        );
        const acc = sub.length
          ? (sub.filter((r) => r.passed).length / sub.length) * 100
          : NaN;
        return { domain: d, acc, n: sub.length };
      });
      const valid = cells.filter((c) => !Number.isNaN(c.acc));
      const rowAcc = valid.length
        ? valid.reduce((s, c) => s + c.acc, 0) / valid.length
        : NaN;
      return { level: lvl, cells, rowAcc };
    });
  }, [model]);

  // failure cliff: first level where the model-wide accuracy drops below 50%
  const cliff = useMemo(() => {
    for (const row of grid) {
      if (!Number.isNaN(row.rowAcc) && row.rowAcc < 50) return row.level.key;
    }
    return null;
  }, [grid]);

  const agg = AGGS.find((a) => a.model === model);

  return (
    <div>
      <div className="mb-4 flex flex-wrap items-center gap-2">
        <span className="label mr-1">Model</span>
        {AGGS.map((a) => (
          <button
            key={a.model}
            onClick={() => setModel(a.model)}
            className={`chip ${a.model === model ? "chip-on" : ""}`}
          >
            {a.model}
          </button>
        ))}
      </div>

      <div className="panel overflow-x-auto p-4">
        <table className="w-full min-w-[640px] border-separate border-spacing-1.5">
          <thead>
            <tr>
              <th className="w-40 pb-2 text-left align-bottom">
                <span className="label">Stress level ↓ / Domain →</span>
              </th>
              {DOMAINS.map((d) => (
                <th key={d.key} className="pb-2 text-center">
                  <span className="label">{d.title}</span>
                </th>
              ))}
              <th className="pb-2 text-center">
                <span className="label">Row avg</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {grid.map((row) => (
              <tr key={row.level.key}>
                <td className="pr-3 align-middle">
                  <div className="flex items-baseline gap-2">
                    <span
                      className={`font-mono text-xs font-bold ${
                        cliff === row.level.key ? "text-[#FF5C7A]" : "text-[#8A97AB]"
                      }`}
                    >
                      L{row.level.key}
                    </span>
                    <span className="text-[13px] text-[#E6EDF7]">
                      {row.level.name}
                    </span>
                  </div>
                  <div className="text-[11px] leading-tight text-[#8A97AB]">
                    {row.level.desc}
                  </div>
                  {cliff === row.level.key && (
                    <div className="mt-1 inline-block rounded border border-[#FF5C7A]/60 bg-[#FF5C7A]/10 px-1.5 py-0.5 font-mono text-[10px] font-bold tracking-wider text-[#FF5C7A]">
                      FAILURE CLIFF
                    </div>
                  )}
                </td>
                {row.cells.map((c) => {
                  const isNaN_ = Number.isNaN(c.acc);
                  return (
                    <td key={c.domain.key}>
                      <div
                        className="group relative flex h-16 items-center justify-center rounded-md border border-[#1E2836] transition-transform hover:scale-[1.04]"
                        style={{
                          background: isNaN_
                            ? "repeating-linear-gradient(45deg,#141B26,#141B26 6px,#111722 6px,#111722 12px)"
                            : cellColor(c.acc),
                        }}
                        title={
                          isNaN_
                            ? "no samples"
                            : `${c.acc.toFixed(0)}% over ${c.n} tasks`
                        }
                      >
                        <span
                          className="font-mono text-sm font-bold"
                          style={{
                            color: isNaN_ ? "#4A5568" : "#0A0E14",
                          }}
                        >
                          {isNaN_ ? "—" : `${c.acc.toFixed(0)}%`}
                        </span>
                      </div>
                    </td>
                  );
                })}
                <td>
                  <div
                    className="flex h-16 items-center justify-center rounded-md border border-[#2A3648] bg-[#0D131C]"
                    style={{ color: "#E6EDF7" }}
                  >
                    <span className="font-mono text-sm font-bold">
                      {Number.isNaN(row.rowAcc) ? "—" : `${row.rowAcc.toFixed(0)}%`}
                    </span>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>

        <div className="mt-4 flex flex-wrap items-center gap-4 border-t border-[#1E2836] pt-3 font-mono text-[11px] text-[#8A97AB]">
          <span className="flex items-center gap-1.5">
            <i
              className="inline-block h-3 w-6 rounded-sm"
              style={{ background: cellColor(90) }}
            />
            ≥90%
          </span>
          <span className="flex items-center gap-1.5">
            <i
              className="inline-block h-3 w-6 rounded-sm"
              style={{ background: cellColor(50) }}
            />
            50%
          </span>
          <span className="flex items-center gap-1.5">
            <i
              className="inline-block h-3 w-6 rounded-sm"
              style={{ background: cellColor(5) }}
            />
            0%
          </span>
          <span className="ml-auto">
            {agg
              ? `declared cliff: ${
                  agg.failure_cliff
                    ? `L${agg.failure_cliff.level} (${(agg.failure_cliff.accuracy * 100).toFixed(0)}%)`
                    : "none ≥50%"
                }`
              : ""}
          </span>
        </div>
      </div>
    </div>
  );
}

export function Arena() {
  const { levels: levelFilter, domains: domainFilter } = useArenaFilters();
  const rows = useMemo(() => {
    const filtered = RECS.filter(
      (r) =>
        levelFilter.includes(r.stress_level) &&
        domainFilter.includes(r.domain),
    );
    return AGGS.map((a) => {
      const mine = filtered.filter((r) => r.model === a.model);
      const n = mine.length || 1;
      const acc = (mine.filter((r) => r.passed).length / n) * 100;
      const spatial = mine.filter((r) => r.domain === "spatial");
      const spatialAcc = spatial.length
        ? (spatial.filter((r) => r.passed).length / spatial.length) * 100
        : NaN;
      const numeric = mine.filter(
        (r) => r.metric === "relative_error" || r.metric === "exact_count",
      );
      const numPrec = numeric.length
        ? (numeric.reduce((s, r) => s + r.score, 0) / numeric.length) * 100
        : NaN;
      const ious = mine
        .filter((r) => r.metric === "iou" && r.metric_value !== null)
        .map((r) => r.metric_value as number);
      const meanIou = ious.length
        ? ious.reduce((s, v) => s + v, 0) / ious.length
        : NaN;
      const lat = mine.map((r) => r.latency_ms).filter((v) => v > 0);
      const meanLat = lat.length ? lat.reduce((s, v) => s + v, 0) / lat.length : NaN;
      return {
        model: a.model,
        provider: a.provider,
        n: mine.length,
        acc,
        spatialAcc,
        numPrec,
        meanIou,
        meanLat,
        tokens: mine.reduce((s, r) => s + r.token_usage, 0),
      };
    }).sort((x, y) => y.acc - x.acc);
  }, [levelFilter, domainFilter]);

  const maxLat = Math.max(...rows.map((r) => r.meanLat || 0), 1);

  return (
    <div className="panel overflow-x-auto p-4">
      <table className="w-full min-w-[820px] border-separate border-spacing-0">
        <thead>
          <tr className="border-b border-[#1E2836]">
            {[
              "#",
              "Model",
              "Overall accuracy",
              "Spatial reasoning",
              "Numerical precision",
              "Mean IoU",
              "Latency",
              "Tokens",
            ].map((h, i) => (
              <th
                key={h}
                className={`pb-3 ${i === 0 || i === 1 ? "text-left" : "text-right"}`}
              >
                <span className="label">{h}</span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={r.model} className="arena-row">
              <td className="py-3 pr-3">
                <span
                  className={`font-mono text-sm font-bold ${
                    i === 0 ? "text-[#FFB020]" : "text-[#8A97AB]"
                  }`}
                >
                  {i === 0 ? "◆" : i + 1}
                </span>
              </td>
              <td className="py-3 pr-4">
                <div className="text-[14.5px] font-semibold text-[#E6EDF7]">
                  {r.model}
                </div>
                <div className="font-mono text-[10.5px] uppercase tracking-wider text-[#8A97AB]">
                  {r.provider} · {r.n} tasks
                </div>
              </td>
              <td className="py-3 pl-2 text-right">
                <div className="flex items-center justify-end gap-2">
                  <div className="h-1.5 w-24 overflow-hidden rounded-full bg-[#1A2231]">
                    <div
                      className="h-full rounded-full"
                      style={{
                        width: `${r.acc}%`,
                        background: cellColor(r.acc),
                      }}
                    />
                  </div>
                  <b className="w-14 font-mono text-sm text-[#E6EDF7]">
                    {r.acc.toFixed(1)}%
                  </b>
                </div>
              </td>
              <td className="py-3 text-right font-mono text-sm text-[#E6EDF7]">
                {Number.isNaN(r.spatialAcc) ? "—" : `${r.spatialAcc.toFixed(1)}%`}
              </td>
              <td className="py-3 text-right font-mono text-sm text-[#E6EDF7]">
                {Number.isNaN(r.numPrec) ? "—" : `${r.numPrec.toFixed(1)}%`}
              </td>
              <td className="py-3 text-right font-mono text-sm text-[#E6EDF7]">
                {Number.isNaN(r.meanIou) ? "—" : r.meanIou.toFixed(3)}
              </td>
              <td className="py-3 text-right">
                <div className="flex items-center justify-end gap-2">
                  <div className="h-1.5 w-16 overflow-hidden rounded-full bg-[#1A2231]">
                    <div
                      className="h-full rounded-full bg-[#5B8CFF]"
                      style={{
                        width: `${((r.meanLat || 0) / maxLat) * 100}%`,
                      }}
                    />
                  </div>
                  <b className="w-16 font-mono text-sm text-[#E6EDF7]">
                    {Number.isNaN(r.meanLat) ? "—" : `${r.meanLat.toFixed(0)}ms`}
                  </b>
                </div>
              </td>
              <td className="py-3 text-right font-mono text-sm text-[#8A97AB]">
                {r.tokens.toLocaleString()}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
