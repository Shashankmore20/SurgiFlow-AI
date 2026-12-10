"""Tests for the genetic algorithm on the elective plan (3.4, D26)."""
import json
import random
from pathlib import Path

from surgiflow.agents.baselines import capacity_aware_policy, urgency_first_policy
from surgiflow.agents.ga import crossover, evolve, mutate
from surgiflow.agents.plan import Plan
from surgiflow.agents.plan_cost import PlanCost
from surgiflow.agents.sa import anneal
from surgiflow.evaluation.harness import evaluate, run_day
from surgiflow.evaluation.methods import METHODS, Method, build_ga_fast
from surgiflow.sim.generator import generate

PATH = Path(__file__).resolve().parents[1] / "configs" / "base.json"
CFG = json.loads(PATH.read_text())
TOY = Plan(rooms=((("a", "b", "c"),),), duration={"a": 60, "b": 90, "c": 30}, limit=600)


def c_starts_at(plan):
    return plan.starts()["c"][2]


def real_plan(seed=1):
    el = generate(CFG, seed).electives
    return el, Plan.from_electives(el, CFG)


def test_finds_the_toy_optimum():
    r = evolve(TOY, c_starts_at, random.Random(0), evaluations=50, population=6)
    assert r.best_cost == 0 and r.best.starts()["c"] == (0, 0, 0)


def test_crossover_and_mutation_always_give_valid_plans():
    _, start = real_plan()
    rng = random.Random(0)
    a, b = mutate(start, rng, 5), mutate(start, rng, 5)
    for _ in range(200):
        child = mutate(crossover(a, b, rng), rng, 2)
        assert child.is_valid()
        # electives never change hospital
        for h, rooms in enumerate(child.rooms):
            assert {i for r in rooms for i in r} == {i for r in start.rooms[h] for i in r}


def test_never_worse_than_the_start_and_respects_the_budget():
    el, start = real_plan()
    cost = PlanCost(el, CFG, 1, urgency_first_policy, capacity_aware_policy, k=2)
    r = evolve(start, cost, random.Random(0), evaluations=30, population=6)
    assert r.best_cost <= cost(start) and r.best.is_valid()
    assert r.evaluations <= 30 + 6                   # may finish the generation it started
    assert [c for _, c in r.history] == sorted([c for _, c in r.history], reverse=True)


def test_same_seed_same_plan():
    el, start = real_plan()
    cost = PlanCost(el, CFG, 1, urgency_first_policy, capacity_aware_policy, k=2)
    a = evolve(start, cost, random.Random(3), evaluations=20, population=6)
    b = evolve(start, cost, random.Random(3), evaluations=20, population=6)
    assert a.best.rooms == b.best.rooms and a.best_cost == b.best_cost


def test_sa_history_matches_its_result():
    hist = []
    best, cost = anneal(TOY, c_starts_at, random.Random(0), iters=100, history=hist)
    assert hist[-1][1] == cost and hist[0][0] >= 1
    assert [e for e, _ in hist] == sorted(e for e, _ in hist)


def test_ga_method_runs_in_the_harness_and_is_repeatable():
    m = Method("ga-fast", build_ga_fast)
    assert run_day(m, PATH, 2) == run_day(m, PATH, 2)
    assert "ga+urgency+capacity" in METHODS
