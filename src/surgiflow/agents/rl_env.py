"""The RL allocation problem as an MDP (tasks 4.1 and 4.2, D22).

The agent makes one decision per emergency call: which hospital the patient
goes to. Scheduling stays urgency-first and transfers stay off, so any change
in cost comes from allocation alone.

  episode  one simulated day
  step     one emergency call
  actions  0, 1, 2 = the 1st, 2nd, 3rd capable hospital, ranked by the
           estimated call-to-surgery time of the capacity-aware baseline
           (D15). Action 0 is exactly capacity_aware_policy.
  state    (urgency, best-wait bucket, gap-to-2nd bucket, gap-to-3rd bucket)
           and, with features="scarcity", + free rooms at the best candidate
  reward   minus emergency cost (urgency-weighted wait + minutes past max_wait,
           with the objective's weights). Two ways to hand it out:
             "own"     each step gets the cost of its own patient
             "system"  each step gets the cost all waiting emergencies add
                       until the next call
           Over a day, both add up to the objective's emergency wait + delay cost.

Rewards are only known once the day is over (a patient's wait ends when their
surgery starts), so a day is played with RLAllocator recording (state, action)
at every call, and the rewards are computed afterwards from sim.log. The
simulator is unchanged.

The agent only reads what a dispatcher could see (D9): planned durations,
rooms, queues, ambulances on the way. Never actual_duration.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, NamedTuple, Optional, Tuple

from surgiflow.agents.baselines import _estimated_start

K = 3                          # candidates the agent chooses from (actions 0..K-1)
WAIT_EDGES = (20, 60)          # best estimated call-to-surgery: <=20 / 20-60 / >60 min
GAP_EDGES = (5, 15)            # gap to the best: <=5 / 5-15 / >15 min
NO_CANDIDATE = len(GAP_EDGES) + 1   # gap bucket when there is no 2nd/3rd hospital
FEATURES = ("base", "scarcity")
REWARDS = ("own", "system")


# ---------- candidates and state (4.2) ----------

class Candidate(NamedTuple):
    hospital: int      # hospital id
    wait: float        # estimated minutes from now until surgery starts (incl. travel)
    travel: float      # ambulance minutes
    free: int          # rooms free right now and not already claimed by a queue


def candidates(patient, network, clock, k: int = K) -> List[Candidate]:
    """The k best capable hospitals, ranked exactly like capacity_aware_policy:
    estimated wait, then travel, then id. So candidate 0 is its choice."""
    out = []
    for h in network.hospitals:
        if patient.procedure not in h.capabilities:
            continue
        travel = network.travel_time(patient.zone, h.id)
        wait = _estimated_start(h, clock + travel, clock) - clock
        idle = sum(r.current is None for r in h.rooms)
        free = max(0, idle - len(h.waiting) - len(h.inbound))
        out.append(Candidate(h.id, wait, travel, free))
    if not out:
        raise ValueError(f"no hospital can handle '{patient.procedure}'")
    out.sort(key=lambda c: (c.wait, c.travel, c.hospital))
    return out[:k]


def bucket(x: float, edges) -> int:
    """0 if x <= edges[0], 1 if x <= edges[1], ... len(edges) if above all."""
    for i, edge in enumerate(edges):
        if x <= edge:
            return i
    return len(edges)


def encode_state(patient, cands: List[Candidate], features: str = "base") -> Tuple[int, ...]:
    """Squeeze one call into a few small integers (the row of the Q-table)."""
    if features not in FEATURES:
        raise ValueError(f"features must be one of {FEATURES}")
    best = cands[0].wait
    gaps = [bucket(c.wait - best, GAP_EDGES) for c in cands[1:3]]
    gaps += [NO_CANDIDATE] * (2 - len(gaps))       # fewer than 3 capable hospitals
    state = (patient.urgency, bucket(best, WAIT_EDGES), *gaps)
    if features == "scarcity":
        state += (min(cands[0].free, 2),)           # 0 / 1 / 2+ free rooms at the best
    return state


# ---------- playing a day (recording) ----------

@dataclass(frozen=True)
class Step:
    time: float                  # minute of the call
    surgery: str                 # patient id
    state: Tuple[int, ...]
    action: int
    allowed: Tuple[int, ...]     # actions that were possible (fewer if few capable hospitals)
    hospital: int                # where the patient was sent


class RLAllocator:
    """An allocation policy (allocate(patient, network, clock) -> hospital id)
    that asks `agent.choose(state, allowed)` and records every step.

    Use a fresh RLAllocator for every day (Setup is built fresh per day).
    """

    def __init__(self, agent, k: int = K, features: str = "base"):
        self.agent, self.k, self.features = agent, k, features
        self.steps: List[Step] = []

    def __call__(self, patient, network, clock):
        cands = candidates(patient, network, clock, self.k)
        state = encode_state(patient, cands, self.features)
        allowed = tuple(range(len(cands)))
        action = self.agent.choose(state, allowed)
        if action not in allowed:
            raise ValueError(f"agent chose {action}, allowed {allowed}")
        self.steps.append(Step(clock, patient.id, state, action, allowed, cands[action].hospital))
        return cands[action].hospital


class GreedyAgent:
    """Always action 0: reproduces capacity_aware_policy. Used in tests and as
    a sanity check for the environment."""

    def choose(self, state, allowed):
        return 0


# ---------- rewards (computed after the day) ----------

def _emergency_spans(sim, cfg):
    """For every emergency of the day: (call, end, wait weight, deadline, delay weight).
    end = surgery start, or the horizon if never operated on (D10)."""
    obj = cfg["objective"]
    w_wait, w_delay = obj["weights"]["wait"], obj["weights"]["delay"]
    max_wait = {u["level"]: u["max_wait_min"] for u in cfg["emergencies"]["urgency_levels"]}
    horizon = cfg.get("horizon_min", 1440)
    spans = {}
    for r in sim.log:
        if r["kind"] == "emergency":
            u = r["urgency"]
            spans[r["surgery"]] = (r["call_time"], r["start"],
                                   w_wait * obj["urgency_wait_multiplier"][str(u)],
                                   r["call_time"] + max_wait[u], w_delay)
    for s in sim.unserved():
        if s.emergency:
            u = s.urgency
            spans[s.id] = (s.call_time, horizon,
                           w_wait * obj["urgency_wait_multiplier"][str(u)],
                           s.call_time + max_wait[u], w_delay)
    return spans


def _cost_between(span, a, b):
    """Cost one emergency adds between minutes a and b: weighted waiting
    minutes in [a, b), plus delay-weighted minutes past its deadline."""
    call, end, w, deadline, w_delay = span
    waiting = max(0.0, min(b, end) - max(a, call))
    late = max(0.0, min(b, end) - max(a, deadline))
    return w * waiting + w_delay * late


def own_rewards(steps: List[Step], sim, cfg) -> List[float]:
    """Each step's reward = minus the full cost of its own patient."""
    spans = _emergency_spans(sim, cfg)
    return [-_cost_between(spans[st.surgery], float("-inf"), float("inf")) for st in steps]


def system_rewards(steps: List[Step], sim, cfg) -> List[float]:
    """Each step's reward = minus the cost every emergency adds from this call
    until the next one (the last step runs to the end of the day)."""
    spans = _emergency_spans(sim, cfg).values()
    horizon = cfg.get("horizon_min", 1440)
    bounds = [st.time for st in steps] + [max(horizon, steps[-1].time) if steps else horizon]
    return [-sum(_cost_between(sp, bounds[i], bounds[i + 1]) for sp in spans)
            for i in range(len(steps))]


def rewards(steps, sim, cfg, kind: str = "own") -> List[float]:
    if kind == "own":
        return own_rewards(steps, sim, cfg)
    if kind == "system":
        return system_rewards(steps, sim, cfg)
    raise ValueError(f"reward kind must be one of {REWARDS}")


def emergency_cost(sim, cfg) -> float:
    """The objective's emergency wait + delay cost for the whole day."""
    return sum(_cost_between(sp, float("-inf"), float("inf"))
               for sp in _emergency_spans(sim, cfg).values())


# ---------- transitions for the learning updates (4.3, 4.4) ----------

class Transition(NamedTuple):
    state: Tuple[int, ...]
    action: int
    reward: float
    next_state: Optional[Tuple[int, ...]]   # None at the end of the day
    next_allowed: Tuple[int, ...]           # () at the end of the day
    next_action: Optional[int]              # what was actually done next (SARSA)


def transitions(steps: List[Step], rews: List[float]) -> List[Transition]:
    """Pair each step with what came next. The last step of a day is terminal."""
    out = []
    for i, (st, r) in enumerate(zip(steps, rews)):
        if i + 1 < len(steps):
            nx = steps[i + 1]
            out.append(Transition(st.state, st.action, r, nx.state, nx.allowed, nx.action))
        else:
            out.append(Transition(st.state, st.action, r, None, (), None))
    return out