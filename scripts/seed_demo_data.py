#!/usr/bin/env python3
"""
OmniStress-VLM — seed the offline demo cache
=============================================

Pre-generates **25 verified benchmark tasks** and caches model responses for
**GPT-4o** and **Claude 3.5 Sonnet** so the dashboard can be explored
instantly — no API credits, no internet connection.

What it does
------------
1. Builds the dashboard's default suite (all 4 domains × 4 stress levels,
   deterministic seed) and takes a stratified slice of **25 tasks** that
   covers every domain and every stress level.
2. Runs :func:`generators.validate.validate_suite` over them — seeding is
   *aborted* if any ground truth fails verification (we never cache a task
   we can't prove).
3. Evaluates all 25 × 2 model combinations through the real
   :class:`BenchmarkRunner` and writes the results into
   ``evaluator/demo_cache.json``.

Modes
-----
* **default (offline)** — responses come from the deterministic simulated
  VLM profiles (no keys, no network, zero credits). Records are tagged
  ``source="mock"``.
* ``--live`` — actually calls the APIs for any keys present in ``.env``;
  missing keys fall back to the mock automatically. Records tagged
  ``source="live"`` or ``"cache"``.

Usage::

    python scripts/seed_demo_data.py              # offline pre-bake
    python scripts/seed_demo_data.py --live       # use real API keys
    python scripts/seed_demo_data.py --quiet      # docker build friendly
    python scripts/seed_demo_data.py --count 25 --seed 20260101
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

# allow running as `python scripts/seed_demo_data.py` from the repo root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from generators import DOMAINS, generate_for_domain  # noqa: E402
from generators.validate import validate_suite  # noqa: E402

#: models whose responses get pre-baked (the spec's two headline models)
SEED_MODELS = ["gpt-4o", "claude-3.5-sonnet"]

DEFAULT_COUNT = 25
DEFAULT_SEED = 20260101


def build_seed_tasks(count: int, seed: int):
    """Deterministic, stratified slice of the dashboard's default suite.

    Guarantees coverage of **all four domains** and **all four stress
    levels** within the first ``count`` tasks by round-robining
    (domain × level) cells before taking more.
    """
    from evaluator.runner import _build_samples

    # full default suite: 4 domains × 2 tasks × 4 levels = 32 candidates
    suite = _build_samples(list(DOMAINS.keys()), 2, [0, 1, 2, 3], seed)

    # stratify: one task per (domain, level) cell first → 16, then fill
    cells: Dict[tuple, List[Any]] = {}
    for s in suite:
        cells.setdefault((s.domain, s.stress_level), []).append(s)

    ordered: List[Any] = []
    # pass 1: round-robin over cells (guarantees domain+level coverage)
    while any(cells.values()):
        for key in sorted(cells.keys()):
            bucket = cells[key]
            if bucket:
                ordered.append(bucket.pop(0))
    # pass 2: anything left
    for bucket in cells.values():
        ordered.extend(bucket)

    return ordered[:count]


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Pre-generate verified tasks + cached model responses "
                    "for offline demo mode.")
    ap.add_argument("--count", type=int, default=DEFAULT_COUNT,
                    help=f"number of tasks to seed (default {DEFAULT_COUNT})")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED,
                    help="suite seed (must match the dashboard default)")
    ap.add_argument("--live", action="store_true",
                    help="call real APIs for keys present in .env instead of "
                         "the deterministic offline responses")
    ap.add_argument("--models", nargs="+", default=SEED_MODELS,
                    help=f"models to cache (default {SEED_MODELS})")
    ap.add_argument("--quiet", action="store_true",
                    help="minimal output (used by the Docker build)")
    ap.add_argument("--force", action="store_true",
                    help="re-evaluate even if a cache entry already exists")
    args = ap.parse_args(argv)

    def log(msg: str = "") -> None:
        if not args.quiet:
            print(msg)

    # ---- load .env for --live mode (no external deps) ----------------------
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                os.environ.setdefault(k.strip(), v.strip().strip('"')
                                       .strip("'"))

    # ---- 1 · build + verify the tasks --------------------------------------
    log(f"==> building {args.count} stratified tasks (seed={args.seed})")
    tasks = build_seed_tasks(args.count, args.seed)
    if not tasks:
        print("ERROR: no tasks generated", file=sys.stderr)
        return 1

    log("==> validating ground truth (11 checks per sample)…")
    report = validate_suite(tasks, check_determinism=False,
                            stress_levels=(0, 3))
    if not report["ok"]:
        print(f"ERROR: {len(report['failures'])} task(s) failed ground-truth "
              "validation — refusing to seed:", file=sys.stderr)
        for f in report["failures"][:5]:
            print(f"    {f['task_id']}: {f['errors']}", file=sys.stderr)
        return 2
    log(f"    ✓ {report['passed']}/{report['n_samples']} verified · "
        f"{report['n_boxes']} boxes · {report['elapsed_ms']:.0f} ms")

    dist_domains = Counter(t.domain for t in tasks)
    dist_levels = Counter(t.stress_level for t in tasks)
    log(f"    domains: {dict(dist_domains)}")
    log(f"    levels:  {dict(sorted(dist_levels.items()))}")

    # ---- 2 · evaluate through the real runner → writes the cache -----------
    from evaluator.runner import BenchmarkRunner, RunnerConfig

    cfg = RunnerConfig(demo=not args.live)   # live falls back per-key
    if args.force:
        # drop existing entries for these tasks so they get re-evaluated
        from utils.cache import DemoCache
        cache = DemoCache(cfg.cache_path)
        for t in tasks:
            for m in args.models:
                cache._data.pop(
                    __import__("evaluator.runner",
                              fromlist=["DemoCache"]).DemoCache.make_key(
                        m, t.generator, t.stress_level, t.question), None)
        cache._dirty = True
        cache.save()

    mode = "LIVE" if args.live else "OFFLINE (deterministic mock)"
    log(f"==> evaluating {len(tasks)} tasks × {len(args.models)} models "
        f"[{', '.join(args.models)}] — mode: {mode}")

    t0 = time.perf_counter()
    runner = BenchmarkRunner(cfg)
    summary = asyncio.run(runner.run(tasks, args.models))
    elapsed = time.perf_counter() - t0

    # ---- 3 · report ---------------------------------------------------------
    sources = Counter(r.source for r in summary.records)
    passed = sum(1 for r in summary.records if r.passed)
    log()
    log(f"==> seed complete in {elapsed:.1f}s")
    log(f"    records:   {len(summary.records)} "
        f"({passed} passed / {len(summary.records) - passed} failed)")
    log(f"    sources:   {dict(sources)}")
    log(f"    cache:     {cfg.cache_path} "
        f"({os.path.getsize(cfg.cache_path) // 1024} KB)")

    # ---- 4 · machine-readable manifest -------------------------------------
    manifest = {
        "benchmark": "OmniStress-VLM",
        "seeded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "live" if args.live else "offline",
        "suite_seed": args.seed,
        "n_tasks": len(tasks),
        "models": args.models,
        "ground_truth_verified": {
            "passed": report["passed"],
            "total": report["n_samples"],
            "boxes": report["n_boxes"],
            "checks_per_sample": len(report["checks_run"]),
        },
        "distribution": {
            "domains": dict(dist_domains),
            "stress_levels": {str(k): v for k, v in sorted(dist_levels.items())},
        },
        "records": len(summary.records),
        "sources": dict(sources),
        "task_ids": [t.task_id for t in tasks],
        "wall_time_s": round(elapsed, 2),
    }
    manifest_path = ROOT / "scripts" / "seed_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    log(f"    manifest:  {manifest_path.relative_to(ROOT)}")
    log()
    log("==> the dashboard is now instantly explorable offline:")
    log("      streamlit run app.py")

    # quiet mode still exits correctly for Docker builds
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
