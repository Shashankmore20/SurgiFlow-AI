"""Tune SA and GA on tuning days, never on test days (task 3.6, D26).

    python scripts/tune_search.py --config configs/base.json --days 12
    python scripts/tune_search.py --config configs/boston.json --days 6

For each tuning day (seeds 5000+) and each setting, search for a plan on K
practice days, then score it on 40 FRESH practice days it never saw (its own
random stream). The score is the out-of-sample improvement over the default
plan: what the plan is really worth, not how well it fits its practice days.
In-sample improvement is reported too, to show overfitting.

Writes results/tuning_search_<config>.csv and prints a summary.
"""
from __future__ import annotations

import argparse
import csv
import random
import statistics
import time
from pathlib import Path

from surgiflow.agents.baselines import capacity_aware_policy, urgency_first_policy
from surgiflow.agents.ga import evolve
from surgiflow.agents.plan import Plan
from surgiflow.agents.plan_cost import PlanCost
from surgiflow.agents.sa import anneal
from surgiflow.evaluation.harness import load_config
from surgiflow.sim.generator import generate

ROOT = Path(__file__).resolve().parents[1]
TUNE_SEED0 = 5000
HOLDOUT_OFFSET = 77_000      # fresh practice days for scoring: never used for searching

SETTINGS = {
    # name: (algorithm, options); SA's 1000 iterations ~ 200 evaluations (D26)
    "sa  iters=1000 k=8":            ("sa", dict(iters=1000, k=8)),
    "sa  iters=1000 k=16":           ("sa", dict(iters=1000, k=16)),
    "sa  iters=5000 k=8":            ("sa", dict(iters=5000, k=8)),
    "ga  200 pop=10 moves=1 k=8":    ("ga", dict(evaluations=200, population=10, mutation_moves=1, k=8)),
    "ga  200 pop=10 moves=2 k=8":    ("ga", dict(evaluations=200, population=10, mutation_moves=2, k=8)),
    "ga  200 pop=20 moves=1 k=8":    ("ga", dict(evaluations=200, population=20, mutation_moves=1, k=8)),
    "ga  200 pop=20 moves=2 k=8":    ("ga", dict(evaluations=200, population=20, mutation_moves=2, k=8)),
    "ga  200 pop=20 moves=2 k=16":   ("ga", dict(evaluations=200, population=20, mutation_moves=2, k=16)),
    "ga 1000 pop=20 moves=2 k=8":    ("ga", dict(evaluations=1000, population=20, mutation_moves=2, k=8)),
}


def run_setting(algo, opts, electives, cfg, seed):
    start = Plan.from_electives(electives, cfg)
    k = opts["k"]
    cost = PlanCost(electives, cfg, seed, urgency_first_policy, capacity_aware_policy, k=k)
    rng = random.Random(seed * 1000 + (8 if algo == "sa" else 9))
    t = time.time()
    if algo == "sa":
        best, best_c = anneal(start, cost, rng, iters=opts["iters"])
    else:
        r = evolve(start, cost, rng, evaluations=opts["evaluations"],
                   population=opts["population"], mutation_moves=opts["mutation_moves"])
        best, best_c = r.best, r.best_cost
    secs = time.time() - t
    return start, best, cost(start) - best_c, secs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/base.json"))
    ap.add_argument("--days", type=int, default=12)
    ap.add_argument("--holdout", type=int, default=40, help="fresh practice days for scoring")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = ROOT / "results" / f"tuning_search_{cfg['_name']}.csv"
    out.parent.mkdir(exist_ok=True)
    rows = []
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["setting", "seed", "in_sample", "out_of_sample", "seconds"])
        w.writeheader()
        for seed in range(TUNE_SEED0, TUNE_SEED0 + args.days):
            electives = generate(cfg, seed).electives
            holdout = PlanCost(electives, cfg, seed + HOLDOUT_OFFSET, urgency_first_policy,
                               capacity_aware_policy, k=args.holdout)
            for name, (algo, opts) in SETTINGS.items():
                start, best, in_sample, secs = run_setting(algo, opts, electives, cfg, seed)
                row = {"setting": name, "seed": seed, "in_sample": round(in_sample, 2),
                       "out_of_sample": round(holdout(start) - holdout(best), 2),
                       "seconds": round(secs, 2)}
                rows.append(row)
                w.writerow(row)
                f.flush()
            print(f"day {seed} done", flush=True)

    print(f"\n{cfg['_name']}: improvement over the default plan, mean over {args.days} tuning days")
    print(f"{'setting':30}{'in-sample':>11}{'fresh days':>12}{'±95%':>8}{'s/day':>7}")
    for name in SETTINGS:
        r = [x for x in rows if x["setting"] == name]
        oos = [x["out_of_sample"] for x in r]
        ci = 1.96 * statistics.stdev(oos) / len(oos) ** 0.5 if len(oos) > 1 else 0.0
        print(f"{name:30}{statistics.fmean(x['in_sample'] for x in r):11.1f}"
              f"{statistics.fmean(oos):12.1f}{ci:8.1f}{statistics.fmean(x['seconds'] for x in r):7.1f}")
    print(f"\nper-day rows -> {out}")


if __name__ == "__main__":
    main()
