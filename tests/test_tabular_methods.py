"""Task 4.6: the trained tabular agents as harness methods."""
import pytest

from surgiflow.agents.tabular import QLearningAgent, SarsaAgent
from surgiflow.agents.tabular_train import day_cost, model_path, play_day
from surgiflow.agents.rl_env import RLAllocator
from surgiflow.evaluation.harness import load_config, run_day
from surgiflow.evaluation.methods import METHODS, available

BOSTON = "configs/boston.json"
NAMES = {("nearest", "q"): "tab-nearest-q+urgency", ("nearest", "sarsa"): "tab-nearest-sarsa+urgency",
         ("ranked", "q"): "tab-ranked-q+urgency", ("ranked", "sarsa"): "tab-ranked-sarsa+urgency"}
AGENTS = {"q": QLearningAgent, "sarsa": SarsaAgent}


def test_registered():
    for name in NAMES.values():
        assert name in METHODS and name + "+transfer" in METHODS


def test_no_model_means_not_available(monkeypatch, tmp_path):
    """Without a trained model the method is skipped by evaluate.py, not crashed."""
    import surgiflow.evaluation.methods as methods
    monkeypatch.setattr(methods, "tabular_model_path", lambda *a, **k: tmp_path / "missing.json")
    cfg = load_config(BOSTON)
    for name in NAMES.values():
        assert not available(METHODS[name], cfg)
        assert not available(METHODS[name + "+transfer"], cfg)


@pytest.mark.parametrize("transfers", [False, True])
@pytest.mark.parametrize("view,algo", list(NAMES))
def test_harness_day_equals_training_code(view, algo, transfers):
    """The harness plays the run-0 model exactly as the training code evaluates it."""
    cfg = load_config(BOSTON)
    path = model_path(cfg, view, algo, transfers=transfers)
    if not path.exists():
        pytest.skip(f"{path.name} not trained")
    agent = AGENTS[algo].load(path)
    mine = day_cost(play_day(cfg, 7, RLAllocator(agent, view), transfers), cfg)
    name = NAMES[(view, algo)] + ("+transfer" if transfers else "")
    assert run_day(METHODS[name], BOSTON, 7)["total"] == pytest.approx(mine)


def test_build_is_fresh_and_greedy():
    cfg = load_config(BOSTON)
    if not model_path(cfg, "nearest", "q").exists():
        pytest.skip("not trained")
    a, b = METHODS["tab-nearest-q+urgency"].build(cfg), METHODS["tab-nearest-q+urgency"].build(cfg)
    assert a.allocate is not b.allocate and a.allocate.agent is not b.allocate.agent
    assert a.allocate.agent.epsilon == 0.0 and a.transfer is None
    t = METHODS["tab-nearest-q+urgency+transfer"]
    if model_path(cfg, "nearest", "q", transfers=True).exists():
        assert t.build(cfg).transfer is not None


# ---- scripts/eval_tabular_runs.py ------------------------------------------
import sys                                                   # noqa: E402
from pathlib import Path                                     # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import eval_tabular_runs  # noqa: E402


def test_mean_ci_uses_t_for_few_runs():
    m, h = eval_tabular_runs.mean_ci([1.0, 2.0, 3.0])
    assert m == 2.0 and h == pytest.approx(4.303 * 1.0 / 3 ** 0.5)


def test_runs_found_stops_at_first_gap(monkeypatch, tmp_path):
    for r in (0, 1, 3):                                      # run 2 missing
        (tmp_path / f"m{r}.json").write_text("{}")
    monkeypatch.setattr(eval_tabular_runs, "model_path",
                        lambda cfg, v, a, run, transfers: tmp_path / f"m{run}.json")
    assert eval_tabular_runs.runs_found({}, "nearest", "q", False) == [0, 1]


def test_build_any_run():
    """_build_tabular(run=r) loads that run's table, not run 0's."""
    from surgiflow.evaluation.methods import _build_tabular
    cfg = load_config(BOSTON)
    if not model_path(cfg, "nearest", "q", run=1).exists():
        pytest.skip("run 1 not trained")
    q0 = _build_tabular(cfg, "nearest", "q").allocate.agent.Q
    q1 = _build_tabular(cfg, "nearest", "q", run=1).allocate.agent.Q
    assert q0 != q1