"""Tests for the tabular RL agents in surgiflow.agents.tabular (tasks 4.3, 4.4).

What must hold:
  - the Q-learning and SARSA updates give exactly the hand-computed numbers
  - they differ only in the target: max over next actions vs the next action taken
  - acting: epsilon-greedy within the allowed actions; never an untried action
    when acting greedily (fall back to action 0, the baseline); the margin keeps
    action 0 unless another is clearly better
  - a tiny problem with a known answer is learned
  - a saved agent loads back identical
"""
from surgiflow.agents.rl_env import Transition
from surgiflow.agents.tabular import QLearningAgent, SarsaAgent

S, S2 = (1, 0, 0, 0, 0), (2, 1, 0, 0, 0)     # two example states


# ---------- helpers ----------

def agent_with(cls, table, **kw):
    """An agent whose Q-table already holds {(state, action): value}, each visited once."""
    a = cls(**kw)
    for key, q in table.items():
        a.Q[key], a.visits[key] = q, 1
    return a


def tr(reward, next_state=S2, next_allowed=(0, 1), next_action=1, state=S, action=1):
    return Transition(state, action, reward, next_state, next_allowed, next_action)


# ---------- the update rule ----------

def test_q_learning_update_by_hand():
    """Q[S2,0] = -4, Q[S2,1] = -6. Reward -10, gamma 0.5, alpha 0.5.
    target = -10 + 0.5 * max(-4, -6) = -12;  Q[S,1] = 0 + 0.5 * (-12 - 0) = -6."""
    a = agent_with(QLearningAgent, {(S2, 0): -4, (S2, 1): -6}, gamma=0.5, alpha=0.5)
    error = a.update(tr(-10))
    assert error == -12
    assert a.Q[(S, 1)] == -6


def test_sarsa_update_by_hand_uses_the_action_actually_taken():
    """Same transition, but the agent actually took action 1 next (Q = -6):
    target = -10 + 0.5 * (-6) = -13;  Q[S,1] = 0.5 * -13 = -6.5.
    This is the one difference from Q-learning (-6 above, which used the best, -4)."""
    a = agent_with(SarsaAgent, {(S2, 0): -4, (S2, 1): -6}, gamma=0.5, alpha=0.5)
    assert a.update(tr(-10, next_action=1)) == -13
    assert a.Q[(S, 1)] == -6.5


def test_end_of_day_target_is_just_the_reward():
    """The last call of a day has no next state: target = reward, for both agents."""
    for cls in (QLearningAgent, SarsaAgent):
        a = cls(alpha=1.0)
        a.update(tr(-7, next_state=None, next_allowed=(), next_action=None))
        assert a.Q[(S, 1)] == -7


def test_default_learning_rate_is_the_running_average():
    """alpha=None means alpha = 1/visits, so Q is the average of the targets seen:
    rewards -10 then -20 at the end of a day -> Q = -15."""
    a = QLearningAgent(alpha=None)
    for r in (-10, -20):
        a.update(tr(r, next_state=None, next_allowed=(), next_action=None))
    assert a.Q[(S, 1)] == -15
    assert a.visits[(S, 1)] == 2


def test_q_learning_ignores_untried_next_actions():
    """An untried next action has Q = 0 only because nothing is known; it must
    not count as 'the best next action' (that would be wildly optimistic)."""
    a = agent_with(QLearningAgent, {(S2, 0): -4}, gamma=1.0, alpha=1.0)   # action 1 never tried
    a.update(tr(-10, next_allowed=(0, 1)))
    assert a.Q[(S, 1)] == -14            # -10 + 1.0 * -4, not -10 + 0


# ---------- acting ----------

def test_greedy_picks_the_highest_q():
    a = agent_with(QLearningAgent, {(S, 0): -50, (S, 1): -30, (S, 2): -40}, epsilon=0)
    assert a.choose(S, (0, 1, 2)) == 1


def test_untried_state_falls_back_to_the_baseline():
    """Never seen this state: take action 0 (the baseline), not a random guess."""
    assert QLearningAgent(epsilon=0).choose(S, (0, 1, 2, 3)) == 0


def test_untried_actions_are_never_chosen_greedily():
    """Action 2 was never tried (Q would read 0, 'better' than -30). Greedy must
    only choose among actions it has evidence for."""
    a = agent_with(QLearningAgent, {(S, 0): -50, (S, 1): -30}, epsilon=0)
    assert a.choose(S, (0, 1, 2)) == 1


def test_margin_keeps_the_baseline_unless_clearly_better():
    """Action 1 is better by 5. With margin 10 that is not enough: keep action 0.
    With margin 0 any improvement counts."""
    table = {(S, 0): -50, (S, 1): -45}
    assert agent_with(QLearningAgent, table, epsilon=0, margin=10).choose(S, (0, 1)) == 0
    assert agent_with(QLearningAgent, table, epsilon=0, margin=0).choose(S, (0, 1)) == 1


def test_ties_go_to_the_lower_action():
    a = agent_with(QLearningAgent, {(S, 0): -40, (S, 1): -40}, epsilon=0)
    assert a.choose(S, (0, 1)) == 0


def test_exploration_stays_inside_allowed_and_is_reproducible():
    """epsilon=1 means always random, but only among the allowed actions, and the
    same seed gives the same sequence."""
    picks = [QLearningAgent(epsilon=1.0, seed=3) for _ in range(2)]
    seqs = [[p.choose(S, (0, 2)) for _ in range(50)] for p in picks]
    assert seqs[0] == seqs[1]
    assert set(seqs[0]) == {0, 2}


# ---------- learning a known answer ----------

def test_learns_the_better_action_on_a_tiny_problem():
    """One state, two actions, one step per 'day': action 1 costs 1, action 0
    costs 5. After a few hundred epsilon-greedy days both agents prefer action 1."""
    for cls in (QLearningAgent, SarsaAgent):
        a = cls(epsilon=0.2, seed=1)
        for _ in range(300):
            act = a.choose(S, (0, 1))
            a.learn_day([Transition(S, act, -1.0 if act == 1 else -5.0, None, (), None)])
        a.epsilon = 0
        assert a.choose(S, (0, 1)) == 1
        assert round(a.Q[(S, 0)], 6) == -5 and round(a.Q[(S, 1)], 6) == -1


# ---------- saving ----------

def test_save_and_load_round_trip(tmp_path):
    a = agent_with(SarsaAgent, {(S, 0): -50.5, (S2, 3): -7.25}, gamma=0.7, margin=10)
    a.visits[(S, 0)] = 42
    path = tmp_path / "agent.json"
    a.save(path)
    b = SarsaAgent.load(path)
    assert dict(b.Q) == dict(a.Q) and dict(b.visits) == dict(a.visits)
    assert (b.gamma, b.alpha, b.margin, b.epsilon) == (0.7, None, 10, 0.0)