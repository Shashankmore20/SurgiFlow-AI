"""Train the tabular allocation agents (tasks 4.5/4.6, D22, D25).

    python scripts/train_tabular.py --config configs/boston.json --view nearest --algo q
    python scripts/train_tabular.py --config configs/boston.json --view ranked --algo sarsa --margin 10 --runs 3
    python scripts/train_tabular.py --view nearest --algo q --transfers      # with transfers on

  --view nearest   Agent A: learns from scratch (action 0 = nearest hospital)
  --view ranked    Agent B: on top of the capacity-aware estimate (action 0 = that rule)

For every run: trains, saves the final agent to models/, and writes the learning
curve to results/tabular_curve_<view>_<algo>_<config>_run<k>.csv. With matplotlib
installed it also draws all runs' curves in one PNG, with the baseline as a line.
Test days (0-199) are never used here: run scripts/evaluate.py afterwards.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from surgiflow.agents.tabular import QLearningAgent, SarsaAgent
from surgiflow.agents.tabular_train import baseline_cost, model_path, train
from surgiflow.evaluation.harness import load_config

ROOT = Path(__file__).resolve().parents[1]
AGENTS = {"q": QLearningAgent, "sarsa": SarsaAgent}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/boston.json"))
    ap.add_argument("--view", choices=["nearest", "ranked"], default="nearest")
    ap.add_argument("--algo", choices=list(AGENTS), default="q")
    ap.add_argument("--reward", choices=["own", "system"], default="own")
    ap.add_argument("--transfers", action="store_true",
                    help="train and score with transfer_if_faster on (default off, D22)")
    ap.add_argument("--days", type=int, default=3000, help="training days per run")
    ap.add_argument("--runs", type=int, default=3, help="independent runs (different days and exploration)")
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--margin", type=float, default=0.0, help="Agent B uses 10 (D22)")
    ap.add_argument("--eps-start", type=float, default=0.3)
    ap.add_argument("--eps-end", type=float, default=0.02)
    ap.add_argument("--check-every", type=int, default=250)
    ap.add_argument("--tune-days", type=int, default=100)
    args = ap.parse_args()

    cfg = load_config(args.config)
    name = f"{args.view}_{args.algo}{'_transfer' if args.transfers else ''}_{cfg['_name']}"
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    base = baseline_cost(cfg, args.view, args.tune_days, args.transfers)
    print(f"baseline ({'nearest' if args.view == 'nearest' else 'capacity-aware'}"
          f"{' + transfers' if args.transfers else ''}) tuning cost {base:.1f}")

    curves = []
    for run in range(args.runs):
        print(f"\n--- run {run} ---")
        t0 = time.time()
        agent = AGENTS[args.algo](gamma=args.gamma, margin=args.margin, seed=1 + run)
        curve = train(agent, cfg, args.view, args.days, run=run, reward=args.reward,
                      transfers=args.transfers, check_every=args.check_every, tune_days=args.tune_days,
                      eps_start=args.eps_start, eps_end=args.eps_end)
        out = model_path(cfg, args.view, args.algo, run, args.transfers)
        out.parent.mkdir(exist_ok=True)
        agent.save(out, view=args.view, config=cfg["_name"], days=args.days, run=run,
                   reward=args.reward, transfers=args.transfers, tuning_cost=curve[-1]["tuning_cost"], baseline_cost=base)
        with open(results / f"tabular_curve_{name}_run{run}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(curve[0]))
            w.writeheader()
            w.writerows(curve)
        curves.append(curve)
        print(f"run {run}: final tuning cost {curve[-1]['tuning_cost']:.1f} "
              f"(baseline {base:.1f}) -> {out.name}  ({time.time() - t0:.0f}s)")

    finals = [c[-1]["tuning_cost"] for c in curves]
    print(f"\nall runs: final tuning cost {sum(finals) / len(finals):.1f} "
          f"(runs {', '.join(f'{x:.1f}' for x in finals)}), baseline {base:.1f}")
    plot(curves, base, args, results / f"tabular_curve_{name}.png")


def plot(curves, base, args, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: no plot")
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for run, c in enumerate(curves):
        ax.plot([r["day"] for r in c], [r["tuning_cost"] for r in c], marker="o", ms=3,
                label=f"run {run}")
    label = "nearest hospital" if args.view == "nearest" else "capacity-aware"
    if args.transfers:
        label += " + transfers"
    ax.axhline(base, color="grey", ls="--", label=f"{label} (action 0)")
    ax.set_xlabel("training days")
    ax.set_ylabel("mean cost per tuning day (lower is better)")
    ax.set_title(f"Tabular {'Q-learning' if args.algo == 'q' else 'SARSA'}, {args.view} view"
                 f"{', transfers on' if args.transfers else ''}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"plot -> {path}")


if __name__ == "__main__":
    main()