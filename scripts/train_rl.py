"""Train the learned allocation policy (4.5/4.6, D23).

    python scripts/train_rl.py --config configs/boston.json --algo q --alpha 0.002   # reproduces models/alloc_linear_q_boston.json
    python scripts/train_rl.py --config configs/base.json --algo sarsa --episodes 600

Seeds are kept apart so we never tune on the days we report (D23):
  training days   100000 + i     the agent learns on these
  tuning days     5000-5099      picks the best weights during training (100 days:
                                 fewer makes the pick mostly luck, a winner's curse)
  test days       0-49           only scripts/evaluate.py, after training

Starts from the capacity-aware rule (warm start), so episode 0 equals that
baseline. Saves the best weights (on tuning days) to models/ after every check,
so a long run can be stopped at any time. Learning curve -> results/rl_curve_*.csv.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import time
from pathlib import Path

from surgiflow.agents.baselines import urgency_first_policy
from surgiflow.agents.rl.linear_q import LinearQAllocator
from surgiflow.agents.transfers import transfer_if_faster
from surgiflow.evaluation.days import load_day
from surgiflow.evaluation.harness import load_config
from surgiflow.evaluation.methods import rl_model_path
from surgiflow.evaluation.objective import objective
from surgiflow.sim.core import Network, Simulator

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SEED0, TUNE_SEED0 = 100_000, 5000


def run(cfg, config_path, seed, agent):
    sim = Simulator(Network.from_config(config_path), policy=urgency_first_policy,
                    allocate=agent, transfer=transfer_if_faster)
    agent.start_day(sim)
    load_day(sim, cfg, seed)
    sim.run(until=cfg["horizon_min"])
    agent.end_day()
    return objective(sim.log, cfg, sim.unserved())[0]


def score(cfg, config_path, weights, algo, n_tune):
    greedy = LinearQAllocator(cfg, weights=weights, algo=algo)        # no learning, no exploring
    return statistics.fmean(run(cfg, config_path, s, greedy)
                            for s in range(TUNE_SEED0, TUNE_SEED0 + n_tune))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/base.json"))
    ap.add_argument("--algo", choices=["q", "sarsa"], default="q")
    ap.add_argument("--episodes", type=int, default=1500)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--eps-start", type=float, default=0.2)
    ap.add_argument("--eps-end", type=float, default=0.02)
    ap.add_argument("--warmup", type=int, default=50,
                    help="episodes that learn only the situation weights first")
    ap.add_argument("--check-every", type=int, default=100)
    ap.add_argument("--tune-days", type=int, default=100)
    ap.add_argument("--run", type=int, default=0,
                    help="independent run number: changes exploration and training days")
    ap.add_argument("--out", help="where to save (default models/alloc_linear_<algo>_<config>.json)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    agent = LinearQAllocator(cfg, algo=args.algo, alpha=args.alpha, learn=True, seed=1 + args.run)
    train0 = TRAIN_SEED0 + 10_000 * args.run          # each run trains on different days
    out = Path(args.out) if args.out else rl_model_path(cfg, args.algo)
    curve_path = ROOT / "results" / f"rl_curve_{args.algo}_{cfg['_name']}_run{args.run}.csv"
    curve_path.parent.mkdir(exist_ok=True)

    best = score(cfg, args.config, agent.w, args.algo, args.tune_days)
    print(f"episode    0  tuning-day cost {best:8.1f}  (warm start = capacity-aware rule)")
    agent.save(out, config=cfg["_name"], episodes=0, tuning_cost=best)
    curve = [{"episode": 0, "train_cost": None, "tuning_cost": best}]
    recent, t0 = [], time.time()

    for ep in range(1, args.episodes + 1):
        frac = min(1.0, ep / max(1, args.episodes * 0.8))
        agent.epsilon = args.eps_start + frac * (args.eps_end - args.eps_start)
        agent.freeze_action = ep <= args.warmup
        recent.append(run(cfg, args.config, train0 + ep, agent))
        if ep % args.check_every == 0:
            tune = score(cfg, args.config, agent.w, args.algo, args.tune_days)
            curve.append({"episode": ep, "train_cost": statistics.fmean(recent), "tuning_cost": tune})
            mark = ""
            if tune < best:
                best, mark = tune, "  <- best, saved"
                agent.save(out, config=cfg["_name"], episodes=ep, tuning_cost=best)
            print(f"episode {ep:4d}  training-day cost {statistics.fmean(recent):8.1f}  "
                  f"tuning-day cost {tune:8.1f}{mark}  ({time.time() - t0:.0f}s)", flush=True)
            recent = []

    with open(curve_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["episode", "train_cost", "tuning_cost"])
        w.writeheader()
        w.writerows(curve)
    print(f"\nbest tuning-day cost {best:.1f} -> {out}; curve -> {curve_path}")


if __name__ == "__main__":
    main()
