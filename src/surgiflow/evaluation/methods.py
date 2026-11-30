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
from typing import Callable, Optional

from surgiflow.agents.baselines import capacity_aware_policy, urgency_first_policy
from surgiflow.sim.core import Simulator, fifo_policy, nearest_capable_policy

from surgiflow.agents.sa import sa_before_run
from surgiflow.agents.transfers import transfer_if_faster


@dataclass
class Setup:
    policy: Callable
    allocate: Callable
    before_run: Optional[Callable] = None
    transfer: Optional[Callable] = None      # 2.11: None = never transfer

    def simulator(self, network):
        """The one place a Simulator is built from a Setup (harness, demo, scripts)."""
        return Simulator(network, policy=self.policy, allocate=self.allocate,
                         transfer=self.transfer)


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


METHODS = {m.name: m for m in [
    Method("fifo+nearest", build_fifo_nearest),
    Method("urgency+nearest", build_urgency_nearest),
    Method("fifo+capacity", build_fifo_capacity),
    Method("urgency+capacity", build_urgency_capacity),
    Method("sa+urgency+capacity", build_sa_urgency_capacity),
    Method("urgency+nearest+transfer", build_urgency_nearest_transfer),
    Method("urgency+capacity+transfer", build_urgency_capacity_transfer),
]}
