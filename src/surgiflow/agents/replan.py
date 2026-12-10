"""Warm-start replanning on disruption (task 3.5, D27).

When an emergency is sent to a hospital during regular hours, that hospital's
electives that haven't started yet are re-sequenced with a short simulated
annealing run that starts from the current sequence (warm start).

What a replan may change: only the ORDER in which waiting electives are taken
into free rooms. Patients still arrive at their booked time, and disruption is
still measured against the morning plan (planned_start), so the replanner
can't improve its numbers by moving the goalposts.

How a candidate order is scored: copy the simulation as it is now, send the
new emergency to its hospital, give the copy the candidate order, and play the
rest of the day with the base rules on a few sampled futures (same no-peeking
rules as the lookahead, D24: real future calls, cancellations and durations
are replaced by samples). All candidates in one replan face the same sampled
futures (common random numbers).

With no replanning, PlanOrderPolicy behaves exactly like urgency_first_policy,
so any difference comes from the replans (tested).
"""
from __future__ import annotations

import math
import random
import zlib

from surgiflow.agents.baselines import capacity_aware_policy
from surgiflow.agents.rl.accrued import accrued_cost
from surgiflow.agents.rollout import fork, resample_future, send

ELECTIVE_RANK = 99
UNRANKED = 1_000_000          # electives without a replanned position go after ranked ones


class PlanOrderPolicy:
    """Scheduling policy: emergencies by urgency (exactly like urgency-first);
    then electives in the order of the latest replan for their hospital, or
    by arrival if their hospital was never replanned."""

    def __init__(self):
        self.rank = {}                       # elective id -> position after a replan

    def key(self, s):
        if s.emergency:
            return (s.urgency if s.urgency is not None else ELECTIVE_RANK, s.arrival, s.id)
        return (ELECTIVE_RANK, self.rank.get(s.id, UNRANKED + s.arrival), s.id)

    def __call__(self, hospital, clock):
        if not hospital.waiting:
            return None
        return min(hospital.waiting, key=self.key)


def _not_started_electives(sim, hid):
    """Electives of this hospital that haven't started: waiting, or not arrived yet."""
    h = sim.network.hospitals[hid]
    out = [s for s in h.waiting if not s.emergency]
    out += [s for _, _, kind, s in sim._events
            if kind == "ARRIVAL" and not s.emergency and s.hospital == hid
            and s.id not in sim._cancelled]
    return list({s.id: s for s in out}.values())


class ReplanningAllocator:
    """Allocation as the base rule (capacity-aware), plus a replan of the
    receiving hospital's electives whenever an emergency is sent there during
    regular hours."""

    def __init__(self, cfg, policy: PlanOrderPolicy, base=capacity_aware_policy,
                 iters=20, futures=4, lam=0.0, seed=0):
        self.cfg, self.policy, self.base = cfg, policy, base
        self.iters, self.futures, self.lam, self.seed = iters, futures, lam, seed
        self.sim = None
        self.replans = 0
        self.changed = 0

    def attach(self, sim):
        self.sim = sim

    def __call__(self, patient, network, clock):
        hid = self.base(patient, network, clock)
        if self.sim is not None and clock < self.cfg["regular_hours_min"]:
            self._replan(patient, hid, clock)
        return hid

    # ------------------------------------------------------------------ replan
    def _replan(self, patient, hid, clock):
        cases = _not_started_electives(self.sim, hid)
        if len({s.duration for s in cases}) < 2:
            return                               # nothing to gain from reordering
        start = tuple(s.id for s in sorted(cases, key=self.policy.key))
        duration = {s.id: s.duration for s in cases}
        seeds = [zlib.crc32(f"{self.seed}|replan|{patient.id}|{clock}|{j}".encode())
                 for j in range(self.futures)]

        def cost(order):
            total = 0.0
            for seed in seeds:
                twin, p = fork(self.sim, patient)
                twin.allocate = self.base
                resample_future(twin, clock, random.Random(seed), self.cfg)
                send(twin, p, hid, clock)
                twin.policy.rank.update({i: k for k, i in enumerate(order)})
                twin.run(until=self.cfg["horizon_min"])
                total += accrued_cost(twin, self.cfg, self.cfg["horizon_min"], final=True)
            moved = sum(abs(k - start.index(i)) for k, i in enumerate(order))
            return total / len(seeds) + self.lam * moved

        rng = random.Random(zlib.crc32(f"{self.seed}|sa|{patient.id}|{clock}".encode()))
        best = anneal_order(start, duration, cost, rng, self.iters)
        self.replans += 1
        self.changed += best != start
        self.policy.rank.update({i: k for k, i in enumerate(best)})


def neighbour(order, duration, rng):
    """Swap two cases of different length, or move one case to another position."""
    n = len(order)
    if n < 2:
        return None
    o = list(order)
    i, j = rng.sample(range(n), 2)
    if rng.random() < 0.5:
        if duration[o[i]] == duration[o[j]]:
            return None
        o[i], o[j] = o[j], o[i]
    else:
        o.insert(j, o.pop(i))
    t = tuple(o)
    return None if t == order else t


def anneal_order(start, duration, cost, rng, iters, t_end_frac=0.01):
    """Short SA on one hospital's sequence, warm-started from the current one.
    Returns the best order seen; never worse than `start` on the sampled futures."""
    cur, cur_c = start, cost(start)
    best, best_c = cur, cur_c
    t = max(1.0, 0.01 * cur_c)                   # ~1% of the rest-of-day cost
    alpha = t_end_frac ** (1 / max(iters, 1))
    for _ in range(iters):
        cand = neighbour(cur, duration, rng)
        if cand is not None:
            c = cost(cand)
            if c <= cur_c or rng.random() < math.exp((cur_c - c) / t):
                cur, cur_c = cand, c
                if c < best_c:
                    best, best_c = cand, c
        t *= alpha
    return best
