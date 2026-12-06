"use client";

import {
  createContext,
  useContext,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import { DOMAINS, LEVELS } from "@/lib/types";

interface Filters {
  levels: number[];
  domains: string[];
}

const Ctx = createContext<Filters>({ levels: [0, 1, 2, 3], domains: ["charts", "spatial", "ui", "ocr"] });

export function useArenaFilters() {
  return useContext(Ctx);
}

/** Filter chips + provider for the Model Arena leaderboard. */
export function ArenaFilters({ children }: { children: ReactNode }) {
  const [levels, setLevels] = useState<number[]>([0, 1, 2, 3]);
  const [domains, setDomains] = useState<string[]>([
    "charts",
    "spatial",
    "ui",
    "ocr",
  ]);

  const value = useMemo(() => ({ levels, domains }), [levels, domains]);

  function toggle<T>(arr: T[], v: T, set: (x: T[]) => void) {
    set(arr.includes(v) ? arr.filter((x) => x !== v) : [...arr, v]);
  }

  const empty = levels.length === 0 || domains.length === 0;

  return (
    <Ctx.Provider value={value}>
      <div className="mb-5 flex flex-col gap-3 rounded-xl border border-[#1E2836] bg-[#0D131C] p-4 sm:flex-row sm:items-center sm:gap-8">
        <div className="flex flex-wrap items-center gap-2">
          <span className="label mr-1">Difficulty tier / perturbation</span>
          {LEVELS.map((l) => (
            <button
              key={l.key}
              onClick={() => toggle(levels, l.key, setLevels)}
              className={`chip ${levels.includes(l.key) ? "chip-on" : ""}`}
            >
              L{l.key} · {l.name}
            </button>
          ))}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span className="label mr-1">Domain</span>
          {DOMAINS.map((d) => (
            <button
              key={d.key}
              onClick={() => toggle(domains, d.key, setDomains)}
              className={`chip ${domains.includes(d.key) ? "chip-on" : ""}`}
            >
              {d.title}
            </button>
          ))}
        </div>
        {(empty || (levels.length === 4 && domains.length === 4)) && (
          <span className="ml-auto font-mono text-[11px] text-[#5B6678]">
            {empty ? "select at least one filter" : "showing full suite"}
          </span>
        )}
      </div>

      {empty ? (
        <div className="panel p-10 text-center font-mono text-[13px] text-[#8A97AB]">
          No records match the current filters — re-enable at least one stress
          level and one domain.
        </div>
      ) : (
        children
      )}
    </Ctx.Provider>
  );
}
