"""The methods the harness can compare.

A method is a name plus a `build(cfg)` function that returns a fresh Setup
for ONE day. Fresh matters: SA keeps a plan and RL keeps a Q-table, and a
day must never inherit state from the previous one. (A trained RL agent is
loaded inside build(), read-only.)

Setup:
  policy      scheduling policy(hospital, clock) -> Surgery | None
  allocate    allocation policy(patient, network, clock) -> hospital id
  before_run  optional hook(sim, cfg, seed) after the day is loaded and before
              it runs, e.g. SA/GA replacing the elective plan (3.x)

To add a method (2.8, SA, GA, RL): write a top-level build function and add it
to METHODS. It must be top-level (no lambdas) so the parallel runner can send
it to other processes.
"""
from __future__ import annotations
from functools import partial
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from surgiflow.agents.baselines import capacity_aware_policy, urgency_first_policy
from surgiflow.sim.core import Simulator, fifo_policy, nearest_capable_policy

from surgiflow.agents.sa import sa_before_run
from surgiflow.agents.transfers import transfer_if_faster
from surgiflow.agents.rl.linear_q import LinearQAllocator
from surgiflow.agents.rollout import RolloutAllocator


@dataclass
class Setup:
    policy: Callable
    allocate: Callable
    before_run: Optional[Callable] = None
    transfer: Optional[Callable] = None      # 2.11: None = never transfer

    def simulator(self, network):
        """The one place a Simulator is built from a Setup (harness, demo, scripts).
        Policies that need to see the whole simulation (e.g. the lookahead)
        get it through attach(sim)."""
        sim = Simulator(network, policy=self.policy, allocate=self.allocate,
                        transfer=self.transfer)
        for p in (self.policy, self.allocate, self.transfer):
            if hasattr(p, "attach"):
                p.attach(sim)
        return sim


@dataclass(frozen=True)
class Method:
    name: str
    build: Callable


# ---- baselines (2.7 scheduling x 2.8 allocation) --------------------------
def build_fifo_nearest(cfg):
    return Setup(fifo_policy, nearest_capable_policy)


def build_urgency_nearest(cfg):
    return Setup(urgency_first_policy, nearest_capable_policy)


# ---- 2.8 capacity-aware allocation ----------------------------------------
def build_fifo_capacity(cfg):
    return Setup(fifo_policy, capacity_aware_policy)


def build_urgency_capacity(cfg):
    return Setup(urgency_first_policy, capacity_aware_policy)


# ---- 3.3 simulated annealing on the elective plan -------------------------
def build_sa_urgency_capacity(cfg):
    return Setup(urgency_first_policy, capacity_aware_policy, before_run=sa_before_run)


def build_sa_fast(cfg):
    """Small budget for tests and quick checks."""
    return Setup(urgency_first_policy, capacity_aware_policy,
                 before_run=partial(sa_before_run, iters=40, k=2))

# ---- 2.11 inter-hospital transfers -----------------------------------------
def build_urgency_capacity_transfer(cfg):
    return Setup(urgency_first_policy, capacity_aware_policy, transfer=transfer_if_faster)


def build_urgency_nearest_transfer(cfg):
    """Naive allocation repaired by transfers: shows what transfers alone can recover."""
    return Setup(urgency_first_policy, nearest_capable_policy, transfer=transfer_if_faster)


# ---- 4.x learned allocation, linear (D23) -------------------------------------------
MODELS = Path(__file__).resolve().parents[3] / "models"


def rl_model_path(cfg, algo):
    return MODELS / f"alloc_linear_{algo}_{cfg.get('_name', 'base')}.json"


def _build_rl(cfg, algo):
    path = rl_model_path(cfg, algo)
    if not path.exists():
        raise FileNotFoundError(f"no trained model {path.name}; run: python scripts/train_rl.py "
                                f"--config configs/{cfg.get('_name', 'base')}.json --algo {algo}")
    alloc = LinearQAllocator(cfg, weights=LinearQAllocator.load_weights(path), algo=algo)
    return Setup(urgency_first_policy, alloc, transfer=transfer_if_faster)


def build_rl_q(cfg):
    return _build_rl(cfg, "q")


def build_rl_sarsa(cfg):
    return _build_rl(cfg, "sarsa")


# ---- 3.7 lookahead allocation (D24) ----------------------------------------
def build_rollout(cfg):
    # 12 sampled futures: 4 was too noisy to beat capacity-aware reliably (D24)
    return Setup(urgency_first_policy, RolloutAllocator(cfg, futures=12), transfer=transfer_if_faster)


def available(method, cfg):
    """False if the method can't be built for this config (e.g. no trained model)."""
    try:
        method.build(cfg)
        return True
    except FileNotFoundError:
        return False


METHODS = {m.name: m for m in [
    Method("fifo+nearest", build_fifo_nearest),
    Method("urgency+nearest", build_urgency_nearest),
    Method("fifo+capacity", build_fifo_capacity),
    Method("urgency+capacity", build_urgency_capacity),
    Method("sa+urgency+capacity", build_sa_urgency_capacity),
    Method("urgency+nearest+transfer", build_urgency_nearest_transfer),
    Method("urgency+capacity+transfer", build_urgency_capacity_transfer),
    Method("lookahead+urgency+transfer", build_rollout),
    Method("rl-q+urgency+transfer", build_rl_q),
    Method("rl-sarsa+urgency+transfer", build_rl_sarsa),
]}
