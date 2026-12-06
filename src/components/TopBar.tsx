"use client";

import { useEffect, useRef, useState } from "react";

const LINKS = [
  ["#factory", "01 Factory"],
  ["#stress", "02 Stress"],
  ["#ground", "03 Testing"],
  ["#matrix", "04 Matrix"],
  ["#arena", "05 Arena"],
  ["#export", "06 Export"],
] as const;

export function TopBar() {
  const [scrolled, setScrolled] = useState(false);
  const [progress, setProgress] = useState<number | null>(null);
  const timer = useRef<ReturnType<typeof setInterval> | null>(null);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 24);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  function runBenchmark() {
    if (progress !== null) return;
    setProgress(0);
    let p = 0;
    timer.current = setInterval(() => {
      p += Math.random() * 18 + 7;
      if (p >= 100) {
        setProgress(null);
        if (timer.current) clearInterval(timer.current);
        document
          .getElementById("matrix")
          ?.scrollIntoView({ behavior: "smooth", block: "start" });
      } else {
        setProgress(p);
      }
    }, 160);
  }

  return (
    <header
      className={`fixed inset-x-0 top-0 z-50 border-b transition-colors duration-300 ${
        scrolled
          ? "border-[#1E2836] bg-[#0A0E14]/92 backdrop-blur-md"
          : "border-transparent"
      }`}
    >
      <div className="mx-auto flex h-14 max-w-[1400px] items-center gap-4 px-5 sm:px-8">
        <a href="#top" className="flex items-center gap-2.5">
          <Logo />
          <span className="font-mono text-[13px] font-bold tracking-tight text-[#E6EDF7]">
            OmniStress<span className="text-[#FFB020]">-VLM</span>
          </span>
        </a>

        <nav className="ml-auto hidden items-center gap-5 lg:flex">
          {LINKS.map(([href, label]) => (
            <a key={href} href={href} className="rail-link">
              {label}
            </a>
          ))}
        </nav>

        <button
          onClick={runBenchmark}
          className="relative ml-auto overflow-hidden rounded-lg border border-[#FFB020] bg-[#FFB020] px-4 py-2 font-mono text-[11.5px] font-bold uppercase tracking-[0.08em] text-[#0A0E14] transition hover:brightness-110 lg:ml-0"
        >
          {progress === null ? (
            "▶ Run Live Benchmark"
          ) : (
            <span className="tabular-nums">
              evaluating… {Math.min(99, Math.round(progress))}%
            </span>
          )}
          {progress !== null && (
            <span
              className="absolute inset-y-0 left-0 bg-[#0A0E14]/25"
              style={{ width: `${progress}%` }}
            />
          )}
        </button>
      </div>
    </header>
  );
}

export function Logo() {
  return (
    <svg width="26" height="26" viewBox="0 0 32 32" aria-hidden="true">
      <rect x="1" y="1" width="30" height="30" rx="7" fill="#0D131C" stroke="#2A3648" />
      <path d="M9 21.5 L16 8.5 L23 21.5 Z" fill="none" stroke="#FFB020" strokeWidth="2.1" strokeLinejoin="round" />
      <circle cx="16" cy="17.4" r="3.4" fill="none" stroke="#2BD98A" strokeWidth="2.1" />
      <rect x="20.5" y="6.5" width="5" height="5" fill="#FF5C7A" opacity="0.9" />
    </svg>
  );
}
