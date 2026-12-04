"""Tests for learned allocation (part 4, D23)."""
import json
from pathlib import Path

from surgiflow.agents.baselines import capacity_aware_policy, urgency_first_policy
from surgiflow.agents.rl.accrued import accrued_cost
from surgiflow.agents.rl.features import N, NAMES
from surgiflow.agents.rl.linear_q import LinearQAllocator
from surgiflow.agents.transfers import transfer_if_faster
from surgiflow.evaluation.days import load_day
from surgiflow.evaluation.harness import load_config
from surgiflow.evaluation.objective import objective
from surgiflow.sim.core import Network, Simulator

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = [ROOT / "configs" / "base.json", ROOT / "configs" / "boston.json"]


def day(path, seed, allocate, until=None):
    cfg = load_config(path)
    sim = Simulator(Network.from_config(path), policy=urgency_first_policy,
                    allocate=allocate, transfer=transfer_if_faster)
    load_day(sim, cfg, seed)
    sim.run(until=cfg["horizon_min"] if until is None else until)
    return sim, cfg


def test_rewards_add_up_to_the_days_objective():
    # cost accrued by the end of the day == objective without the day-level imbalance term
    for path in CONFIGS:
        for seed in range(3):
            sim, cfg = day(path, seed, capacity_aware_policy)
            total, parts = objective(sim.log, cfg, sim.unserved())
            expected = total - cfg["objective"]["weights"]["imbalance"] * parts["imbalance"]
            assert abs(accrued_cost(sim, cfg, cfg["horizon_min"], final=True) - expected) < 1e-6


def test_accrued_cost_never_decreases_during_the_day():
    sim, cfg = day(CONFIGS[1], 0, capacity_aware_policy, until=0)
    last = 0.0
    for t in range(0, cfg["horizon_min"], 60):
        sim.run(until=t)
        now = accrued_cost(sim, cfg, t)
        assert now >= last - 1e-9
        last = now


def test_warm_start_makes_the_same_choices_as_capacity_aware():
    for path in CONFIGS:
        cfg = load_config(path)
        for seed in range(3):
            a, _ = day(path, seed, capacity_aware_policy)
            b, _ = day(path, seed, LinearQAllocator(cfg))
            assert a.log == b.log


def test_learning_changes_weights_and_never_leaves_capable_hospitals():
    path = CONFIGS[1]
    cfg = load_config(path)
    agent = LinearQAllocator(cfg, learn=True, epsilon=0.3, alpha=0.05)
    before = list(agent.w)
    for seed in range(3):
        sim = Simulator(Network.from_config(path), policy=urgency_first_policy,
                        allocate=agent, transfer=transfer_if_faster)
        agent.start_day(sim)
        load_day(sim, cfg, 100_000 + seed)
        sim.run(until=cfg["horizon_min"])        # an incapable choice would raise here
        agent.end_day()
    assert agent.w != before


def test_frozen_warmup_only_learns_situation_weights():
    path = CONFIGS[0]
    cfg = load_config(path)
    agent = LinearQAllocator(cfg, learn=True, alpha=0.05, freeze_action=True)
    before = list(agent.w)
    sim = Simulator(Network.from_config(path), policy=urgency_first_policy, allocate=agent)
    agent.start_day(sim)
    load_day(sim, cfg, 100_000)
    sim.run(until=cfg["horizon_min"])
    agent.end_day()
    assert agent.w[:10] == before[:10] and agent.w[10:] != before[10:]


def test_save_and_load(tmp_path):
    cfg = load_config(CONFIGS[0])
    agent = LinearQAllocator(cfg)
    agent.w[3] = 1.5
    agent.save(tmp_path / "m.json", config="base")
    assert LinearQAllocator.load_weights(tmp_path / "m.json")[3] == 1.5
    data = json.loads((tmp_path / "m.json").read_text())
    data["features"] = NAMES[:-1]
    (tmp_path / "bad.json").write_text(json.dumps(data))
    try:
        LinearQAllocator.load_weights(tmp_path / "bad.json")
        assert False, "should reject a model trained on different features"
    except ValueError:
        pass
    assert len(NAMES) == N
