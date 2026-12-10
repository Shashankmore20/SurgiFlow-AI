"""SA vs GA convergence on the same budget (task 3.9, D26).

    python scripts/convergence.py --config configs/base.json --days 12

On tuning days (5000+), run SA and GA with the same budget of cost
evaluations, record the best improvement over the default plan after every
evaluation (averaged over days), and score each final plan on 40 fresh
practice days. Saves a CSV and a PNG figure to results/figures/.
"""
from __future__ import annotations

import argparse
import csv
import random
import statistics
from pathlib import Path

from surgiflow.agents.baselines import capacity_aware_policy, urgency_first_policy
from surgiflow.agents.ga import evolve
from surgiflow.agents.plan import Plan
from surgiflow.agents.plan_cost import PlanCost
from surgiflow.agents.sa import anneal
from surgiflow.evaluation.harness import load_config
from surgiflow.sim.generator import generate

ROOT = Path(__file__).resolve().parents[1]
TUNE_SEED0, HOLDOUT_OFFSET = 5000, 77_000
BUDGET = 200                      # SA's 1000 iterations ~ 200 cost evaluations (D26)
SERIES = {"SA": "#257de0", "GA": "#f47230"}      # categorical slots 1, 2 (light)


def curve(history, start_cost, budget):
    """Improvement over the start plan after 0..budget evaluations (step function)."""
    out, j, best = [], 0, start_cost
    for e in range(budget + 1):
        while j < len(history) and history[j][0] <= e:
            best = history[j][1]
            j += 1
        out.append(start_cost - best)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/base.json"))
    ap.add_argument("--days", type=int, default=12)
    args = ap.parse_args()
    cfg = load_config(args.config)

    curves = {name: [] for name in SERIES}
    fresh = {name: [] for name in SERIES}
    for seed in range(TUNE_SEED0, TUNE_SEED0 + args.days):
        el = generate(cfg, seed).electives
        start = Plan.from_electives(el, cfg)
        cost = PlanCost(el, cfg, seed, urgency_first_policy, capacity_aware_policy, k=8)
        holdout = PlanCost(el, cfg, seed + HOLDOUT_OFFSET, urgency_first_policy,
                           capacity_aware_policy, k=40)
        c0, h0 = cost(start), holdout(start)

        hist = []
        sa_best, _ = anneal(start, cost, random.Random(seed * 1000 + 8), iters=1000, history=hist)
        curves["SA"].append(curve(hist, c0, BUDGET))
        fresh["SA"].append(h0 - holdout(sa_best))

        ga = evolve(start, cost, random.Random(seed * 1000 + 9), evaluations=BUDGET)
        curves["GA"].append(curve(ga.history, c0, BUDGET))
        fresh["GA"].append(h0 - holdout(ga.best))
        print(f"day {seed} done", flush=True)

    mean = {n: [statistics.fmean(c[e] for c in curves[n]) for e in range(BUDGET + 1)]
            for n in SERIES}
    fresh_mean = {n: statistics.fmean(fresh[n]) for n in SERIES}

    out = ROOT / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    name = cfg["_name"]
    with open(out / f"sa_ga_convergence_{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["evaluations", "sa_practice_days", "ga_practice_days"])
        for e in range(BUDGET + 1):
            w.writerow([e, round(mean["SA"][e], 2), round(mean["GA"][e], 2)])
        w.writerow([])
        w.writerow(["fresh_days_final", round(fresh_mean["SA"], 2), round(fresh_mean["GA"], 2)])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=200)
    xs = list(range(BUDGET + 1))
    for n, color in SERIES.items():
        ax.plot(xs, mean[n], color=color, lw=2, label=f"{n}, practice days")
        ax.plot([BUDGET], [fresh_mean[n]], "o", ms=7, color=color, mec="white", mew=1.5)
        ax.annotate(f"{n} on fresh days: {fresh_mean[n]:.0f}", (BUDGET, fresh_mean[n]),
                    xytext=(-6, 8 if n == "GA" else -14), textcoords="offset points",
                    ha="right", fontsize=7.5, color="#333333")
    ax.set_xlabel("cost evaluations (each = 8 simulated practice days)", fontsize=8)
    ax.set_ylabel("cost saved vs default plan", fontsize=8)
    ax.set_title(f"SA vs GA on the elective plan ({name}, {args.days} tuning days)",
                 fontsize=9, loc="left")
    ax.text(0, -0.30, "Lines: gain on the days searched on. Dots: the final plans on 40 fresh days.",
            transform=ax.transAxes, fontsize=7, color="#666666")
    ax.tick_params(labelsize=7.5, colors="#444444")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_xlim(0, BUDGET + 2)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / f"sa_ga_convergence_{name}.png", bbox_inches="tight")
    print(f"\nfresh-day gain: SA {fresh_mean['SA']:.1f}, GA {fresh_mean['GA']:.1f}; "
          f"practice-day gain at {BUDGET}: SA {mean['SA'][-1]:.1f}, GA {mean['GA'][-1]:.1f}")
    print(f"-> {out / f'sa_ga_convergence_{name}.png'}")


if __name__ == "__main__":
    main()
