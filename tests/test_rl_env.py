"""Tests for the RL allocation environment in surgiflow.agents.rl_env (tasks 4.1, 4.2).

What must hold:
  - candidate 0 is exactly the matching baseline's choice (capacity-aware for the
    "ranked" view, nearest for the "nearest" view), so an "always action 0" agent
    reproduces that baseline day for day
  - states are small tuples of integers with the documented buckets
  - rewards add up to the objective's emergency wait + delay cost, for both
    reward kinds ("own" and "system")
  - transitions pair each step with the next one; the last step is terminal
  - the environment never changes the network (D9)
"""
import copy
import json
from pathlib import Path

import pytest

from surgiflow.agents.baselines import capacity_aware_policy, urgency_first_policy
from surgiflow.agents.rl_env import (BUSY, FREE, GAP_EDGES, NO_CANDIDATE, QUEUE, WAIT_EDGES,
                                     Candidate, GreedyAgent, RLAllocator, bucket, candidates,
                                     emergency_cost, encode_state, load_level, rewards,
                                     transitions)
from surgiflow.evaluation.objective import objective
from surgiflow.sim.core import Hospital, Network, Simulator, Surgery, nearest_capable_policy
from surgiflow.sim.generator import generate, load_instance

ROOT = Path(__file__).parent.parent
BOSTON = ROOT / "configs" / "boston.json"
BASE = ROOT / "configs" / "base.json"


# ---------- helpers ----------

def load(path):
    return json.loads(Path(path).read_text())


def play_day(path, seed, allocate):
    """One full day with urgency-first scheduling and the given allocator."""
    cfg = load(path)
    sim = Simulator(Network.from_config(path), policy=urgency_first_policy, allocate=allocate)
    load_instance(sim, generate(cfg, seed))
    sim.run(until=cfg["horizon_min"])
    return sim, cfg


def call(urgency=2, procedure="general", zone=0):
    return Surgery("NEW", duration=90, urgency=urgency, emergency=True,
                   procedure=procedure, zone=zone)


def cand(wait=0, hospital=0, load=FREE):
    return Candidate(hospital, wait, 0, load)


class FixedAgent:
    """Always picks the same action if allowed, otherwise 0."""
    def __init__(self, action):
        self.action = action

    def choose(self, state, allowed):
        return self.action if self.action in allowed else 0


# ---------- state (4.2) ----------

def test_bucket_edges():
    """<= first edge -> 0, <= second -> 1, above all -> 2."""
    assert [bucket(x, WAIT_EDGES) for x in (0, 20, 21, 60, 61)] == [0, 0, 1, 1, 2]
    assert [bucket(x, GAP_EDGES) for x in (0, 5, 6, 15, 16)] == [0, 0, 1, 1, 2]


def test_ranked_state_example():
    """Urgent call, estimates 14 / 16 / 29 / 40 min: best <=20 (0), gaps
    2 (0), 15 (1), 26 (2) -> (2, 0, 0, 1, 2)."""
    cands = [cand(14), cand(16), cand(29), cand(40)]
    assert encode_state(call(urgency=2), cands, "ranked") == (2, 0, 0, 1, 2)


def test_nearest_state_example():
    """Critical call; the 4 nearest have a free room, busy, a queue, a free room."""
    cands = [cand(load=FREE), cand(load=BUSY), cand(load=QUEUE), cand(load=FREE)]
    assert encode_state(call(urgency=1), cands, "nearest") == (1, FREE, BUSY, QUEUE, FREE)


def test_missing_candidates_get_their_own_value():
    """Fewer than 4 capable hospitals: the empty slots never look like a real option."""
    assert encode_state(call(), [cand(10)], "ranked") == (2, 0, NO_CANDIDATE, NO_CANDIDATE, NO_CANDIDATE)
    assert encode_state(call(), [cand(load=BUSY), cand(load=FREE)], "nearest") == \
        (2, BUSY, FREE, NO_CANDIDATE, NO_CANDIDATE)


def test_load_level():
    """FREE only if an idle room is left after everyone waiting or inbound takes one."""
    h = Hospital(0, 2, capabilities=["general"])
    assert load_level(h) == FREE                               # 2 idle rooms
    h.inbound = [Surgery("A", 60)]
    assert load_level(h) == FREE                               # 2 idle, 1 coming
    h.inbound.append(Surgery("B", 60))
    assert load_level(h) == QUEUE                              # both idle rooms claimed
    h.inbound = []
    for r in h.rooms:
        r.current = Surgery("X", 60)
    assert load_level(h) == BUSY                               # all busy, nobody queued
    h.waiting = [Surgery("C", 60)]
    assert load_level(h) == QUEUE


def test_unknown_view_raises():
    with pytest.raises(ValueError):
        encode_state(call(), [cand(10)], "everything")
    with pytest.raises(ValueError):
        RLAllocator(GreedyAgent(), view="everything")


def test_boston_states_stay_in_the_small_table():
    """Boston: every call has at least 4 capable hospitals, so states never need
    NO_CANDIDATE and stay within 3 x 3 x 3^3 = 243 (ranked) and 3 x 3^4 = 243 (nearest)."""
    for view in ("ranked", "nearest"):
        alloc = RLAllocator(GreedyAgent(), view)
        for seed in range(3):
            play_day(BOSTON, seed, alloc)
        seen = {st.state for st in alloc.steps}
        assert all(s[0] in (1, 2, 3) and all(0 <= x <= 2 for x in s[1:]) for s in seen)
        assert len(seen) <= 243


# ---------- actions ----------

def test_candidate_zero_is_the_matching_baseline():
    """Ranked candidate 0 = capacity-aware choice; nearest candidate 0 = nearest
    choice, on every Boston call."""
    def check(patient, network, clock):
        ranked = candidates(patient, network, clock, "ranked")[0].hospital
        nearest = candidates(patient, network, clock, "nearest")[0].hospital
        assert ranked == capacity_aware_policy(patient, network, clock)
        assert nearest == nearest_capable_policy(patient, network, clock)
        return ranked
    play_day(BOSTON, 0, check)


def test_greedy_agent_reproduces_its_baseline_day():
    """Always action 0 gives the identical day to the view's baseline: the
    starting line each agent is compared with."""
    for path in (BOSTON, BASE):
        for view, baseline in (("ranked", capacity_aware_policy), ("nearest", nearest_capable_policy)):
            ref, _ = play_day(path, 1, baseline)
            rl, _ = play_day(path, 1, RLAllocator(GreedyAgent(), view))
            assert rl.log == ref.log


def test_other_actions_send_patients_elsewhere():
    """Action 1 really picks the second candidate, so the day changes."""
    for view in ("ranked", "nearest"):
        greedy, _ = play_day(BOSTON, 1, RLAllocator(GreedyAgent(), view))
        second, _ = play_day(BOSTON, 1, RLAllocator(FixedAgent(1), view))
        assert greedy.log != second.log


def test_illegal_action_raises():
    class Bad:
        def choose(self, state, allowed):
            return 9
    with pytest.raises(ValueError):
        play_day(BASE, 1, RLAllocator(Bad()))


def test_environment_does_not_modify_the_network():
    """Building candidates and the state only reads the network (D9)."""
    net = Network.from_config(BOSTON)
    net.hospitals[0].rooms[0].current = Surgery("busy", duration=120)
    net.hospitals[0].rooms[0].current.start_time = 0
    before = copy.deepcopy(net.hospitals)
    for view in ("ranked", "nearest"):
        encode_state(call(), candidates(call(), net, 30, view), view)
    assert net.hospitals == before


# ---------- rewards ----------

def test_both_reward_kinds_add_up_to_the_objective_emergency_cost():
    """Summed over a day, 'own' and 'system' rewards are both minus the
    objective's emergency cost (wait weight x wait + delay weight x delay)."""
    for path, seed, view in [(BOSTON, 0, "ranked"), (BOSTON, 3, "nearest"), (BASE, 1, "ranked")]:
        alloc = RLAllocator(FixedAgent(1), view)   # not greedy, so queues form
        sim, cfg = play_day(path, seed, alloc)
        _, parts = objective(sim.log, cfg, sim.unserved())
        w = cfg["objective"]["weights"]
        target = w["wait"] * parts["wait"] + w["delay"] * parts["delay"]
        assert emergency_cost(sim, cfg) == pytest.approx(target)
        for kind in ("own", "system"):
            assert sum(rewards(alloc.steps, sim, cfg, kind)) == pytest.approx(-target)


def test_own_reward_worked_example():
    """Critical patient (x4, max wait 60) called at 300, surgery at 385:
    4 x 85 + 10 x 25 = 590, so reward -590. One room, busy until 385."""
    h = Hospital(0, 1, capabilities=["general"])
    sim = Simulator(Network([h], ["Z"], [[0]]), policy=urgency_first_policy,
                    allocate=RLAllocator(GreedyAgent()))
    sim.add_surgery(Surgery("BLOCK", duration=385), arrival_time=0)
    sim.add_emergency(Surgery("CRIT", duration=60, urgency=1), call_time=300, zone=0)
    sim.run(until=1440)
    cfg = load(BOSTON)
    assert rewards(sim.allocate.steps, sim, cfg, "own") == [-590]


def test_unknown_reward_kind_raises():
    alloc = RLAllocator(GreedyAgent())
    sim, cfg = play_day(BASE, 1, alloc)
    with pytest.raises(ValueError):
        rewards(alloc.steps, sim, cfg, "bonus")


# ---------- transitions ----------

def test_transitions_chain_steps_and_end_the_day():
    alloc = RLAllocator(GreedyAgent())
    sim, cfg = play_day(BOSTON, 2, alloc)
    rews = rewards(alloc.steps, sim, cfg, "own")
    trs = transitions(alloc.steps, rews)
    assert len(trs) == len(alloc.steps) == len(rews)
    for t, st, nxt in zip(trs, alloc.steps, alloc.steps[1:]):
        assert (t.state, t.action, t.next_state, t.next_action) == \
               (st.state, st.action, nxt.state, nxt.action)
    last = trs[-1]
    assert last.next_state is None and last.next_allowed == () and last.next_action is None