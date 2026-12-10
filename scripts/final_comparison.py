''' 
Full controlled comparison, every method on the same test days

Runs every registered method that can run on each network (baselines,
transfers, SA, GA once registered, lookahead, linear RL, tabular RL), on test
days. 

same patients, durations, bed needs and emergencies are used
'''

from __future__ import annotations

import argparse
import csv
import os
from datetime import datetime
from pathlib import Path

from compare_methods import paired          # same paired-difference code as 4.7
from surgiflow.evaluation.harness import evaluate, load_config, save, summarize
from surgiflow.evaluation.methods import METHODS, available

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = "urgency+capacity+transfer"     # best practical heuristic (D21, D25)
SLOW = {"lookahead+urgency+transfer", "replan+capacity+transfer"}


def group(name):
    if name.startswith(("tab-", "rl-")):
        return "rl"
    if name.startswith(("sa", "ga", "lookahead", "replan")):
        return "search"
    return "baseline"


def run_network(config, seeds, workers, skip_slow, out):
    cfg = load_config(config)
    names = [m for m in sorted(METHODS) if available(METHODS[m], cfg)
             and not (skip_slow and m in SLOW)]
    skipped = sorted(set(METHODS) - set(names))
    group_of = {n: group(n) for n in names}
    print(f"\n=== {cfg['_name']}: {len(names)} methods, {len(seeds)} days ===")
    if skipped:
        print(f"(not run: {', '.join(skipped)})")

    rows = evaluate([METHODS[n] for n in names], seeds, config, workers=workers)
    summary = summarize(rows)
    for s in summary:
        s["network"], s["group"] = cfg["_name"], group_of[s["method"]]
    pairs = paired(rows, REFERENCE, group_of)

    print(f"{'method':<36}{'group':<10}{'mean':>9}{'±95%':>8}"
          f"{'diff vs ref':>13}{'95% CI':>22}{'W/L/T':>14}")
    by_pair = {p["method"]: p for p in pairs}
    for s in sorted(summary, key=lambda s: s["mean"]):
        p = by_pair.get(s["method"])
        if p is None:
            extra = f"{'(reference)':>13}"
        else:
            ci = f"[{p['ci_low']:+.1f}, {p['ci_high']:+.1f}]"
            star = " *" if p["significant"] else ""
            extra = (f"{p['mean_diff']:>+13.1f}{ci:>22}"
                     f"{p['wins']:>5}/{p['losses']}/{p['ties']}{star}")
        print(f"{s['method']:<36}{s['group']:<10}{s['mean']:>9.1f}{s['ci95']:>8.1f}{extra}")
    print("* = 95% CI excludes 0")

    folder = save(rows, summary, pairs, out, meta={
        "task": "5.1", "config": str(config), "seeds": [seeds[0], seeds[-1]],
        "reference": REFERENCE, "methods": group_of, "not_run": skipped})
    target = folder.with_name(folder.name.replace("eval_", f"5.1_{cfg['_name']}_"))
    folder.rename(target)
    (target / "comparison.csv").rename(target / "paired.csv")
    print(f"Saved to {target}")

    for s in summary:
        p = by_pair.get(s["method"], {})
        s.update({k: p.get(k, "") for k in
                  ("mean_diff", "ci_low", "ci_high", "wins", "losses", "ties", "significant")})
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["boston", "base"],
                    help="config names in configs/ (without .json)")
    ap.add_argument("--seeds", type=int, default=200, help="test days 0..N-1 (D22)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--skip-slow", action="store_true", help="leave out the lookahead")
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    seeds = list(range(args.seeds))
    combined = []
    for name in args.configs:
        combined += run_network(ROOT / "configs" / f"{name}.json", seeds,
                                args.workers, args.skip_slow, args.out)

    path = Path(args.out) / datetime.now().strftime("5.1_%Y%m%d_%H%M%S_summary.csv")
    cols = ["network", "group", "method", "days", "mean", "ci95", "mean_diff", "ci_low",
            "ci_high", "wins", "losses", "ties", "significant", "per_patient", "wait",
            "delay", "overtime", "disruption", "imbalance", "transfers", "unserved"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(combined)
    print(f"\nCombined table for the report: {path}")


if __name__ == "__main__":
    main()