"""Tune warm-start replanning on tuning days, never on test days (task 3.6, D27).

    python scripts/tune_replan.py --config configs/boston.json --days 20

Each setting runs the full day in the harness on tuning days 5000+ and is
compared, day by day, with urgency+capacity+transfer (what replanning starts
from). Prints mean paired difference (negative = replanning better) with a
95% confidence interval. Writes results/tuning_replan_<config>.csv.
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path

from surgiflow.agents.baselines import capacity_aware_policy
from surgiflow.agents.replan import PlanOrderPolicy, ReplanningAllocator
from surgiflow.agents.transfers import transfer_if_faster
from surgiflow.evaluation.harness import load_config, run_day
from surgiflow.evaluation.methods import METHODS, Method, Setup

ROOT = Path(__file__).resolve().parents[1]
TUNE_SEED0 = 5000
SETTINGS = {
    "iters=20 futures=4  lam=0":  dict(iters=20, futures=4, lam=0.0),
    "iters=20 futures=12 lam=0":  dict(iters=20, futures=12, lam=0.0),
    "iters=20 futures=12 lam=5":  dict(iters=20, futures=12, lam=5.0),
    "iters=20 futures=12 lam=20": dict(iters=20, futures=12, lam=20.0),
}


def method(name, opts):
    def build(cfg):
        pol = PlanOrderPolicy()
        return Setup(pol, ReplanningAllocator(cfg, pol, **opts), transfer=transfer_if_faster)
    return Method(name, build)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/boston.json"))
    ap.add_argument("--days", type=int, default=20)
    args = ap.parse_args()
    cfg = load_config(args.config)
    seeds = range(TUNE_SEED0, TUNE_SEED0 + args.days)
    ref = {s: run_day(METHODS["urgency+capacity+transfer"], args.config, s)["total"] for s in seeds}

    out = ROOT / "results" / f"tuning_replan_{cfg['_name']}.csv"
    out.parent.mkdir(exist_ok=True)
    summary = []
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["setting", "seed", "total", "reference", "diff"])
        w.writeheader()
        for name, opts in SETTINGS.items():
            diffs = []
            for s in seeds:
                total = run_day(method(name, opts), args.config, s)["total"]
                diffs.append(total - ref[s])
                w.writerow({"setting": name, "seed": s, "total": round(total, 2),
                            "reference": round(ref[s], 2), "diff": round(diffs[-1], 2)})
                f.flush()
            m = statistics.fmean(diffs)
            ci = 1.96 * statistics.stdev(diffs) / math.sqrt(len(diffs))
            summary.append((name, m, ci, sum(d < 0 for d in diffs), sum(d > 0 for d in diffs)))
            print(f"{name:30} diff {m:+7.1f} [{m - ci:+.1f}, {m + ci:+.1f}]  "
                  f"better {summary[-1][3]}/{len(diffs)}, worse {summary[-1][4]}", flush=True)
    print(f"\nreference urgency+capacity+transfer mean {statistics.fmean(ref.values()):.1f}; "
          f"rows -> {out}")


if __name__ == "__main__":
    main()
