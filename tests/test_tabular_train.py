"""Tests for the tabular training loop in surgiflow.agents.tabular_train (task 4.5).

What must hold:
  - training, tuning and test days never overlap (no learning on reported days)
  - epsilon falls in a straight line from start to end
  - an untrained agent scores exactly like its baseline in the harness
  - one training day updates the table once per decision
  - training is reproducible: same seeds, same learning curve
  - a saved agent loads back with its notes
"""
import json
from pathlib import Path

import pytest

import surgiflow.agents.tabular_train as tt
from surgiflow.agents.rl_env import GreedyAgent, RLAllocator, Transition
from surgiflow.agents.tabular import QLearningAgent, SarsaAgent
from surgiflow.agents.tabular_train import (TRAIN_SEED0, TUNE_SEED0, baseline_cost, day_cost,
                                            epsilon_at, model_path, play_day, train, train_day,
                                            train_seed, tuning_seeds)
from surgiflow.evaluation.harness import load_config, run_day
from surgiflow.evaluation.methods import METHODS

ROOT = Path(__file__).parent.parent
BOSTON = ROOT / "configs" / "boston.json"
BASE = ROOT / "configs" / "base.json"
TEST_SEEDS = range(0, 200)


# ---------- seeds ----------

def test_training_tuning_and_test_days_never_overlap():
    """Every training day of runs 0-9 (up to 10000 days each) is outside the
    tuning days 5000-5099 and the test days 0-199, and runs use different days."""
    train = {train_seed(run, day) for run in range(10) for day in (0, 9999)}
    assert min(train) >= TRAIN_SEED0
    assert not train & set(tuning_seeds(100)) and not train & set(TEST_SEEDS)
    assert train_seed(0, 9999) < train_seed(1, 0)
    assert not set(tuning_seeds(100)) & set(TEST_SEEDS)


def test_training_only_touches_training_and_tuning_days(monkeypatch):
    """Record every day the loop plays: learning only on training days,
    scoring only on tuning days, never a test day."""
    played = []
    real = tt.play_day
    def spy(cfg, seed, allocate, transfers=False):
        played.append(seed)
        return real(cfg, seed, allocate, transfers)
    monkeypatch.setattr(tt, "play_day", spy)
    train(QLearningAgent(), load_config(BASE), "nearest", days=6, check_every=3, tune_days=2, log=None)
    assert all(s >= TRAIN_SEED0 or s in tuning_seeds(2) for s in played)
    assert not set(played) & set(TEST_SEEDS)


# ---------- exploration schedule ----------

def test_epsilon_falls_in_a_straight_line():
    assert epsilon_at(0, 101, 0.3, 0.02) == 0.3
    assert epsilon_at(100, 101, 0.3, 0.02) == pytest.approx(0.02)
    assert epsilon_at(50, 101, 0.3, 0.02) == pytest.approx(0.16)      # halfway
    assert epsilon_at(0, 1) == 0.02                                    # one day: just the end value


# ---------- playing and scoring ----------

def test_untrained_agent_scores_exactly_like_the_harness_baseline():
    """play_day + day_cost with action 0 always must give the harness's own
    number for the matching baseline, with transfers off and on, so curves and
    harness tables agree."""
    cfg = load_config(BOSTON)
    for view, method in (("ranked", "urgency+capacity"), ("nearest", "urgency+nearest")):
        for transfers, suffix in ((False, ""), (True, "+transfer")):
            mine = day_cost(play_day(cfg, 7, RLAllocator(GreedyAgent(), view), transfers), cfg)
            assert mine == pytest.approx(run_day(METHODS[method + suffix], BOSTON, 7)["total"])


def test_transfers_really_change_the_day():
    """Turning transfers on must make a difference (nearest allocation leaves
    patients that transfers move), so the option is not silently ignored."""
    cfg = load_config(BOSTON)
    off = play_day(cfg, 7, RLAllocator(GreedyAgent(), "nearest"))
    on = play_day(cfg, 7, RLAllocator(GreedyAgent(), "nearest"), transfers=True)
    assert any(r["transfers"] for r in on.log) and not any(r["transfers"] for r in off.log)


def test_baseline_cost_is_the_untrained_agent():
    cfg = load_config(BASE)
    assert baseline_cost(cfg, "ranked", tune_days=3) == \
        tt.evaluate(QLearningAgent(), cfg, tuning_seeds(3), "ranked")


# ---------- learning ----------

def test_one_training_day_updates_once_per_decision():
    agent = QLearningAgent(epsilon=0.3, seed=1)
    cost, n, err = train_day(agent, load_config(BOSTON), train_seed(0, 0), "nearest")
    assert n > 10 and cost > 0 and err > 0
    assert sum(agent.visits.values()) == n


def test_training_is_reproducible_and_ends_greedy():
    """Same algorithm, seed and days -> the same curve, number for number."""
    cfg = load_config(BASE)
    curves = []
    for _ in range(2):
        agent = SarsaAgent(seed=4)
        curves.append(train(agent, cfg, "ranked", days=8, check_every=4, tune_days=2, log=None))
        assert agent.epsilon == 0.0
    assert curves[0] == curves[1]
    assert [r["day"] for r in curves[0]] == [0, 4, 8]
    assert curves[0][0]["tuning_cost"] == baseline_cost(cfg, "ranked", tune_days=2)


# ---------- saving ----------

def test_model_path_and_saved_notes(tmp_path):
    cfg = load_config(BOSTON)
    assert model_path(cfg, "nearest", "q", 2).name == "alloc_tabular_nearest_q_boston_run2.json"
    assert model_path(cfg, "ranked", "sarsa", 0, transfers=True).name == \
        "alloc_tabular_ranked_sarsa_transfer_boston_run0.json"
    agent = QLearningAgent(margin=10)
    agent.update(Transition((1, 0, 0, 0, 0), 0, -5.0, None, (), None))
    path = tmp_path / "m.json"
    agent.save(path, view="ranked", config="boston", days=3000)
    assert json.loads(path.read_text())["meta"] == {"view": "ranked", "config": "boston", "days": 3000}
    assert dict(QLearningAgent.load(path).Q) == dict(agent.Q)