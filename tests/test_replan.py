"""Tests for warm-start replanning on disruption (3.5, D27)."""
import json
import random
from pathlib import Path

from surgiflow.agents.baselines import capacity_aware_policy
from surgiflow.agents.replan import (PlanOrderPolicy, ReplanningAllocator, anneal_order,
                                     neighbour)
from surgiflow.agents.transfers import transfer_if_faster
from surgiflow.evaluation.harness import load_config, run_day
from surgiflow.evaluation.methods import METHODS, Method, Setup
from surgiflow.sim.core import Network, Surgery
from surgiflow.sim.generator import generate, load_instance

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "configs" / "base.json"
BOSTON = ROOT / "configs" / "boston.json"


def build_off(cfg):
    return Setup(PlanOrderPolicy(), capacity_aware_policy, transfer=transfer_if_faster)


def build_small(cfg):
    pol = PlanOrderPolicy()
    return Setup(pol, ReplanningAllocator(cfg, pol, iters=4, futures=2), transfer=transfer_if_faster)


def test_without_replans_it_is_exactly_urgency_capacity_transfer():
    for path in (BASE, BOSTON):
        for seed in (0, 1):
            assert (run_day(Method("urgency+capacity+transfer", build_off), path, seed)
                    == run_day(METHODS["urgency+capacity+transfer"], path, seed))


def test_replanning_never_moves_booked_times():
    cfg = load_config(BOSTON)
    setup = build_small(cfg)
    sim = setup.simulator(Network.from_config(BOSTON))
    booked = {s.id: s.planned_start for s in generate(cfg, 3).electives}
    load_instance(sim, generate(cfg, 3))
    sim.run(until=cfg["horizon_min"])
    assert setup.allocate.replans > 0
    for r in sim.log:
        if r["kind"] == "elective":
            assert r["planned_start"] == booked[r["surgery"]]
            assert r["arrival"] == booked[r["surgery"]]       # still came at the booked time


def test_replanning_leaves_the_real_simulation_alone():
    cfg = load_config(BOSTON)
    setup = build_small(cfg)
    sim = setup.simulator(Network.from_config(BOSTON))
    load_instance(sim, generate(cfg, 0))
    sim.run(until=cfg["horizon_min"])
    assert sim.allocate is setup.allocate
    assert all(not r["surgery"].startswith("future-") for r in sim.log)


def morning(hidden_variant):
    """Same visible situation at minute 100; hidden durations and future calls differ."""
    cfg = load_config(BOSTON)
    pol = PlanOrderPolicy()
    al = ReplanningAllocator(cfg, pol, base=lambda p, n, c: 0, iters=6, futures=2)
    sim = Setup(pol, al, transfer=transfer_if_faster).simulator(Network.from_config(BOSTON))
    for i in range(8):                                    # a mixed queue at hospital 0
        planned = 90 if i % 2 else 180
        actual = planned + (60 if hidden_variant else 20)   # nobody finishes by minute 100
        sim.add_surgery(Surgery(f"S{i}", planned, actual_duration=actual, planned_start=0,
                                procedure="general" if i % 2 else "cardiac"), 0, hospital=0)
    sim.add_emergency(Surgery("X", 90, urgency=1, procedure="general"), call_time=100, zone=0)
    if hidden_variant:
        for j in range(10):
            sim.add_emergency(Surgery(f"Y{j}", 120, urgency=1, procedure="trauma"),
                              call_time=130 + j, zone=0)
    sim.run(until=100)
    return dict(pol.rank)


def test_replan_ignores_the_hidden_future():
    a, b = morning(0), morning(1)
    assert a                                          # a replan really happened
    assert a == b


def test_same_day_same_result():
    m = Method("replan-small", build_small)
    assert run_day(m, BASE, 2) == run_day(m, BASE, 2)


def test_moves_keep_the_same_cases_and_search_never_gets_worse():
    duration = {"a": 90, "b": 180, "c": 90, "d": 180}
    start = ("a", "b", "c", "d")
    rng = random.Random(0)
    for _ in range(100):
        n = neighbour(start, duration, rng)
        assert n is None or sorted(n) == sorted(start)

    def cost(order):                                  # toy: total start time (SPT is best)
        t, total = 0, 0
        for i in order:
            total += t
            t += duration[i]
        return total

    best = anneal_order(start, duration, cost, random.Random(1), iters=60)
    assert cost(best) <= cost(start)
    assert cost(best) == cost(("a", "c", "b", "d"))   # shortest first
