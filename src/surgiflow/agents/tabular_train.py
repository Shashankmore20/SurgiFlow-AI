"""Training loop for the tabular allocation agents (task 4.5, D25).

One training day:
  1. play the day with the agent choosing hospitals (exploring with epsilon)
  2. compute each decision's reward from the day's log (rl_env.rewards)
  3. update the Q-table, decision by decision (agent.learn_day)

Every `check_every` days the agent is frozen (epsilon 0) and scored on the
tuning days: that is the learning curve. We keep the FINAL agent, not the best
checkpoint: picking the best of many noisy checkpoints on the tuning days would
overstate it (the winner's curse D23 found).

Seeds (shared with D23):
  training  100000 + 10000 * run + day    each run learns on different days
  tuning    5000-5099                     learning curve, hyperparameters
  test      0-199                         only scripts/evaluate.py, after training

Scheduling is urgency-first. Transfers are off by default (D22: the main
result measures allocation alone); transfers=True turns on transfer_if_faster
(D21) for the "with transfers" experiment.
"""
from __future__ import annotations

import statistics
from pathlib import Path
from typing import Callable, List, Optional

from surgiflow.agents.baselines import urgency_first_policy
from surgiflow.agents.rl_env import GreedyAgent, RLAllocator, rewards, transitions
from surgiflow.agents.transfers import transfer_if_faster
from surgiflow.evaluation.days import load_day
from surgiflow.evaluation.objective import objective
from surgiflow.sim.core import Network, Simulator

TRAIN_SEED0, TUNE_SEED0 = 100_000, 5000
MODELS = Path(__file__).resolve().parents[3] / "models"


def train_seed(run: int, day: int) -> int:
    """Training day `day` of independent run `run`: never a tuning or test day."""
    return TRAIN_SEED0 + 10_000 * run + day


def model_path(cfg, view: str, algo: str, run: int = 0, transfers: bool = False) -> Path:
    """models/alloc_tabular_<view>_<algo>[_transfer]_<config>_run<k>.json"""
    tag = "_transfer" if transfers else ""
    return MODELS / f"alloc_tabular_{view}_{algo}{tag}_{cfg.get('_name', 'base')}_run{run}.json"


def play_day(cfg, seed: int, allocate, transfers: bool = False):
    """One full day: fresh network, fresh patients, urgency-first; transfers
    (transfer_if_faster, D21) only if asked for."""
    sim = Simulator(Network.from_dict(cfg), policy=urgency_first_policy, allocate=allocate,
                    transfer=transfer_if_faster if transfers else None)
    load_day(sim, cfg, seed)
    sim.run(until=cfg["horizon_min"])
    return sim


def day_cost(sim, cfg) -> float:
    """The project objective (D8) for a finished day: what the harness reports."""
    return objective(sim.log, cfg, sim.unserved())[0]


def epsilon_at(day: int, days: int, start: float = 0.3, end: float = 0.02) -> float:
    """Exploration rate for training day `day` (0-based): falls in a straight
    line from `start` on the first day to `end` on the last."""
    if days <= 1:
        return end
    return start + (end - start) * day / (days - 1)


def train_day(agent, cfg, seed: int, view: str, reward: str = "own", transfers: bool = False):
    """Play one training day, then learn from it. Returns (day cost, decisions, mean |TD error|)."""
    alloc = RLAllocator(agent, view)
    sim = play_day(cfg, seed, alloc, transfers)
    trs = transitions(alloc.steps, rewards(alloc.steps, sim, cfg, reward))
    errors = [abs(agent.update(t)) for t in trs]
    return day_cost(sim, cfg), len(trs), (statistics.fmean(errors) if errors else 0.0)


def evaluate(agent, cfg, seeds, view: str, transfers: bool = False) -> float:
    """Mean day cost of the agent acting greedily (no exploring, no learning)."""
    eps, agent.epsilon = getattr(agent, "epsilon", 0.0), 0.0
    try:
        return statistics.fmean(day_cost(play_day(cfg, s, RLAllocator(agent, view), transfers), cfg)
                                for s in seeds)
    finally:
        agent.epsilon = eps


def tuning_seeds(n: int = 100) -> range:
    return range(TUNE_SEED0, TUNE_SEED0 + n)


def train(agent, cfg, view: str, days: int, run: int = 0, reward: str = "own",
          transfers: bool = False, check_every: int = 250, tune_days: int = 100,
          eps_start: float = 0.3, eps_end: float = 0.02,
          log: Optional[Callable[[str], None]] = print) -> List[dict]:
    """Train `agent` for `days` days and return the learning curve.

    Curve rows: day, epsilon, train_cost (mean over the last block of training
    days, while exploring), td_error (mean |TD error| over that block),
    tuning_cost (greedy agent on the tuning days), states (distinct states seen).
    Day 0 is the untrained agent, which acts like the view's baseline.
    """
    tune = tuning_seeds(tune_days)
    curve = [{"day": 0, "epsilon": eps_start, "train_cost": None, "td_error": None,
              "tuning_cost": evaluate(agent, cfg, tune, view, transfers), "states": 0}]
    if log:
        log(f"day {0:5d}  tuning cost {curve[0]['tuning_cost']:8.1f}  (untrained = baseline)")
    costs, errs = [], []
    for day in range(days):
        agent.epsilon = epsilon_at(day, days, eps_start, eps_end)
        cost, _, err = train_day(agent, cfg, train_seed(run, day), view, reward, transfers)
        costs.append(cost)
        errs.append(err)
        if (day + 1) % check_every == 0 or day + 1 == days:
            row = {"day": day + 1, "epsilon": agent.epsilon,
                   "train_cost": statistics.fmean(costs), "td_error": statistics.fmean(errs),
                   "tuning_cost": evaluate(agent, cfg, tune, view, transfers),
                   "states": len({s for s, _ in agent.visits})}
            curve.append(row)
            if log:
                log(f"day {row['day']:5d}  eps {row['epsilon']:.3f}  training cost {row['train_cost']:8.1f}"
                    f"  |TD| {row['td_error']:6.1f}  tuning cost {row['tuning_cost']:8.1f}"
                    f"  states {row['states']}")
            costs, errs = [], []
    agent.epsilon = 0.0
    return curve


def baseline_cost(cfg, view: str, tune_days: int = 100, transfers: bool = False) -> float:
    """Tuning-day cost of the view's baseline (action 0 always): the line to beat."""
    return evaluate(GreedyAgent(), cfg, tuning_seeds(tune_days), view, transfers)