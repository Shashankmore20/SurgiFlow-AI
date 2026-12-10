"""Genetic algorithm for the static elective plan (task 3.4, D26).

Same chromosome, cost and moves as SA (D17, D18, D19), so the two are compared
on equal terms:
  chromosome  a Plan: per hospital and room, the ordered list of elective ids
  fitness     PlanCost: mean objective over K sampled days (lower is better)
  mutation    Plan.neighbour (the same three moves SA uses)
  crossover   per hospital: the child takes each hospital's whole room
              layout from one parent or the other. Electives never change
              hospital, so the child is always valid. When both parents put
              exactly the same cases in a room, that room's ORDER can also be
              mixed (order crossover), which is where most freedom is (D17).

Budget: counted in cost evaluations (each one simulates K days). Identical
plans are evaluated once (cached), so the budget buys distinct plans. SA and GA
get the same budget for comparisons (D26).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

from surgiflow.agents.plan import Plan
from surgiflow.agents.plan_cost import PlanCost
from surgiflow.sim.generator import generate

GA_STREAM = 9          # seed*1000 + 9: GA's own randomness (SA +8, scenarios +7, generator +1..+3)


@dataclass
class GAResult:
    best: Plan
    best_cost: float
    evaluations: int
    history: List[Tuple[int, float]] = field(default_factory=list)   # (evaluations, best so far)


class _CachedCost:
    """Evaluates each distinct plan once and counts real evaluations."""

    def __init__(self, cost_fn: Callable[[Plan], float]):
        self.cost_fn, self.cache, self.evaluations = cost_fn, {}, 0

    def __call__(self, plan: Plan) -> float:
        key = plan.rooms
        if key not in self.cache:
            self.cache[key] = self.cost_fn(plan)
            self.evaluations += 1
        return self.cache[key]


def _order_crossover(a: Tuple[str, ...], b: Tuple[str, ...], rng) -> Tuple[str, ...]:
    """OX1 on two orderings of the same cases: keep a slice of `a`, fill the rest
    in `b`'s order."""
    n = len(a)
    if n < 3:
        return a if rng.random() < 0.5 else b
    i, j = sorted(rng.sample(range(n), 2))
    middle = a[i:j + 1]
    rest = [x for x in b if x not in middle]
    return tuple(rest[:i]) + middle + tuple(rest[i:])


def crossover(a: Plan, b: Plan, rng) -> Plan:
    """Child plan: each hospital from one parent; rooms with the same cases in
    both parents also get their order mixed."""
    hospitals = []
    for ha, hb in zip(a.rooms, b.rooms):
        take = ha if rng.random() < 0.5 else hb
        other = hb if take is ha else ha
        rooms = []
        for ra, rb in zip(take, other):
            if ra != rb and sorted(ra) == sorted(rb) and rng.random() < 0.5:
                rooms.append(_order_crossover(ra, rb, rng))
            else:
                rooms.append(ra)
        hospitals.append(tuple(rooms))
    return Plan(tuple(hospitals), a.duration, a.limit)


def mutate(plan: Plan, rng, moves: int) -> Plan:
    """Apply up to `moves` random neighbour moves (invalid moves are skipped)."""
    for _ in range(moves):
        cand = plan.neighbour(rng)
        if cand is not None:
            plan = cand
    return plan


def evolve(start: Plan, cost_fn, rng, evaluations: int = 1000, population: int = 20,
           elite: int = 2, tournament: int = 3, p_crossover: float = 0.8,
           mutation_moves: int = 2, history: Optional[list] = None) -> GAResult:
    """Run the GA until `evaluations` distinct plans have been scored.

    The first population is the start plan plus mutants of it (warm start, like
    SA starting from the default plan). Never returns worse than the start plan.
    """
    cost = _CachedCost(cost_fn)
    pop = [start] + [mutate(start, rng, rng.randint(1, 5)) for _ in range(population - 1)]
    scored = sorted(((cost(p), i, p) for i, p in enumerate(pop)), key=lambda x: x[:2])
    best_c, _, best = scored[0]
    hist = [(cost.evaluations, best_c)]

    def pick():
        group = rng.sample(scored, min(tournament, len(scored)))
        return min(group, key=lambda x: x[:2])[2]

    stall = 0
    while cost.evaluations < evaluations and stall < 50:
        before = cost.evaluations
        children = [p for _, _, p in scored[:elite]]
        while len(children) < population:
            a, b = pick(), pick()
            child = crossover(a, b, rng) if rng.random() < p_crossover else a
            children.append(mutate(child, rng, mutation_moves))
        scored = sorted(((cost(p), i, p) for i, p in enumerate(children)), key=lambda x: x[:2])
        if scored[0][0] < best_c:
            best_c, _, best = scored[0]
        hist.append((cost.evaluations, best_c))
        stall = stall + 1 if cost.evaluations == before else 0   # nothing new to try

    if history is not None:
        history.extend(hist)
    return GAResult(best, best_c, cost.evaluations, hist)


def ga_before_run(sim, cfg, seed, evaluations=1000, population=20, k=8,
                  mutation_moves=2, p_crossover=0.8):
    """Setup.before_run hook (D14): plan the day with the GA, then apply the plan.
    Same inputs as SA's hook: planned fields of the generated electives only."""
    electives = generate(cfg, seed).electives
    start = Plan.from_electives(electives, cfg)
    cost = PlanCost(electives, cfg, seed, sim.policy, sim.allocate, k=k)
    result = evolve(start, cost, random.Random(seed * 1000 + GA_STREAM),
                    evaluations=evaluations, population=population,
                    mutation_moves=mutation_moves, p_crossover=p_crossover)
    sim.apply_plan(result.best.starts())
