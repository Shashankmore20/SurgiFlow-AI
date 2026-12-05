"""Test EVERY trained run of every tabular agent on the harness test days (D25).

    python scripts/eval_tabular_runs.py                       # boston, 200 test days
    python scripts/eval_tabular_runs.py --seeds 50 --workers 4

evaluate.py shows one model per agent (run 0). This script answers the
question one model can't: is a difference real, or did one run get lucky?

For each agent (view x algorithm x transfers on/off) it plays every saved run
on the same test days as the matching heuristics, through the same harness
code (run_day), and reports:
  - per run: mean paired difference vs capacity-aware (negative = agent
    better) with a 95% CI over days, and the share of the nearest ->
    capacity-aware gap closed
  - per agent: the mean over runs with a 95% CI over runs (t distribution),
    how many runs are better on average, and how many have a CI below 0
  - transfers per day, to check whether agents use transfers differently

Every run found in models/ is reported, never only the good ones.
Writes results/tabular_runs_<config>.csv (one row per run).
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import statistics
from functools import partial
from pathlib import Path

from surgiflow.agents.tabular_train import model_path
from surgiflow.evaluation.harness import evaluate, load_config
from surgiflow.evaluation.methods import METHODS, Method, _build_tabular

ROOT = Path(__file__).resolve().parents[1]
AGENTS = [(view, algo) for view in ("nearest", "ranked") for algo in ("q", "sarsa")]
# two-sided 95% t quantiles by degrees of freedom (n - 1); 1.96 for large n
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
       8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145}


def mean_ci(xs):
    """Mean and the half-width of its 95% confidence interval."""
    m = statistics.fmean(xs)
    if len(xs) < 2:
        return m, float("nan")
    t = T95.get(len(xs) - 1, 1.96)
    return m, t * statistics.stdev(xs) / math.sqrt(len(xs))


def runs_found(cfg, view, algo, transfers):
    runs, r = [], 0
    while model_path(cfg, view, algo, run=r, transfers=transfers).exists():
        runs.append(r)
        r += 1
    return runs


def agent_name(view, algo, transfers):
    return f"tab-{view}-{algo}" + ("+transfer" if transfers else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/boston.json"))
    ap.add_argument("--seeds", type=int, default=200, help="test days 0..N-1")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    seeds = list(range(args.seeds))

    # 1. every method to play: the heuristics, then every run of every agent
    methods, plan = [], []          # plan: (agent, run, method name, transfers)
    for transfers in (False, True):
        suffix = "+transfer" if transfers else ""
        methods += [METHODS["urgency+nearest" + suffix], METHODS["urgency+capacity" + suffix]]
        for view, algo in AGENTS:
            for run in runs_found(cfg, view, algo, transfers):
                name = f"{agent_name(view, algo, transfers)}-run{run}"
                build = partial(_build_tabular, view=view, algo=algo, transfers=transfers, run=run)
                methods.append(Method(name, build))
                plan.append((agent_name(view, algo, transfers), run, name, transfers))
    if not plan:
        raise SystemExit("no trained tabular models found; run scripts/train_tabular.py first")

    print(f"playing {len(methods)} methods x {len(seeds)} test days ...")
    rows = evaluate(methods, seeds, args.config, workers=args.workers)
    cost = {}                       # cost[method][seed]
    moved = {}                      # transfers per day, per method
    for r in rows:
        cost.setdefault(r["method"], {})[r["seed"]] = r["total"]
        moved.setdefault(r["method"], []).append(r["transfers"])

    # 2. per run: paired difference vs capacity-aware, gap closed
    out = []
    for agent, run, name, transfers in plan:
        suffix = "+transfer" if transfers else ""
        cap, near = cost["urgency+capacity" + suffix], cost["urgency+nearest" + suffix]
        diffs = [cost[name][s] - cap[s] for s in seeds]
        d, h = mean_ci(diffs)
        gap = statistics.fmean(near[s] - cap[s] for s in seeds)
        out.append({
            "agent": agent, "run": run, "transfers": transfers,
            "mean_cost": statistics.fmean(cost[name].values()),
            "diff_vs_capacity": d, "ci_low": d - h, "ci_high": d + h,
            "gap_closed": statistics.fmean(near[s] - cost[name][s] for s in seeds) / gap,
            "better_days": sum(x < -1e-9 for x in diffs), "worse_days": sum(x > 1e-9 for x in diffs),
            "transfers_per_day": statistics.fmean(moved[name]),
        })

    # 3. print: heuristics, then one block per agent
    print(f"\nTest days 0-{seeds[-1]} on {cfg['_name']}. diff = agent - capacity-aware "
          f"on the same day (negative = agent better), 95% CI over days.")
    for transfers in (False, True):
        suffix = "+transfer" if transfers else ""
        print(f"\n===== transfers {'ON' if transfers else 'OFF'} =====")
        for h in ("urgency+nearest", "urgency+capacity"):
            print(f"{h + suffix:<28} mean cost {statistics.fmean(cost[h + suffix].values()):7.1f}"
                  f"   transfers/day {statistics.fmean(moved[h + suffix]):.2f}")
        for view, algo in AGENTS:
            agent = agent_name(view, algo, transfers)
            mine = [o for o in out if o["agent"] == agent]
            if not mine:
                continue
            print(f"\n{agent}")
            for o in mine:
                star = "  *" if o["ci_high"] < 0 else ("  (worse)" if o["ci_low"] > 0 else "")
                print(f"  run {o['run']:2d}  cost {o['mean_cost']:7.1f}  diff {o['diff_vs_capacity']:+7.1f} "
                      f"[{o['ci_low']:+7.1f}, {o['ci_high']:+7.1f}]  gap closed {o['gap_closed']:6.1%}  "
                      f"transfers/day {o['transfers_per_day']:.2f}{star}")
            m, h = mean_ci([o["diff_vs_capacity"] for o in mine])
            g = statistics.fmean(o["gap_closed"] for o in mine)
            print(f"  ALL {len(mine)} runs: diff {m:+.1f} [{m - h:+.1f}, {m + h:+.1f}] (CI over runs), "
                  f"gap closed {g:.1%}, better on average in "
                  f"{sum(o['diff_vs_capacity'] < 0 for o in mine)}/{len(mine)} runs, "
                  f"CI below 0 in {sum(o['ci_high'] < 0 for o in mine)}/{len(mine)}")

    Path(args.out).mkdir(parents=True, exist_ok=True)
    path = Path(args.out) / f"tabular_runs_{cfg['_name']}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"\nper-run table -> {path}")


if __name__ == "__main__":
    main()