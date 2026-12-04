"""Tabular RL agents (tasks 4.3 Q-learning, 4.4 SARSA).

Both keep a Q-table: Q[(state, action)] = expected sum of future rewards after
taking `action` in `state` and then acting well. They pick actions the same way
(epsilon-greedy) and differ only in the target of the update:

  Q-learning  target = r + gamma * max over a' of Q[s', a']      (off-policy)
  SARSA       target = r + gamma * Q[s', a_next actually taken]  (on-policy)

  Q[s, a] <- Q[s, a] + alpha * (target - Q[s, a])

Rewards are negative costs, so Q-values are negative; higher is better.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from typing import Dict, Iterable, Optional, Tuple

State = Tuple[int, ...]


class TabularAgent:
    """Q-table, epsilon-greedy choice, update, save/load. Subclasses set the target."""

    name = "tabular"

    def __init__(self, gamma: float = 0.5, alpha: Optional[float] = None,
                 epsilon: float = 0.1, seed: int = 0, margin: float = 0.0):
        self.gamma = gamma
        self.alpha = alpha            # None = 1 / visits of (state, action)
        self.epsilon = epsilon
        self.margin = margin          # deviate from action 0 only if better by more than this
        self.rng = random.Random(seed)
        self.Q: Dict[Tuple[State, int], float] = defaultdict(float)
        self.visits: Dict[Tuple[State, int], int] = defaultdict(int)

    # ---------- acting ----------

    def greedy(self, state: State, allowed: Iterable[int]) -> int:
        """Best known action. Only actions tried at least once count; if none
        has been tried in this state, fall back to action 0 (the baseline)."""
        tried = [a for a in allowed if self.visits.get((state, a), 0) > 0]
        if not tried:
            return 0
        best = max(tried, key=lambda a: (self.Q[(state, a)], -a))   # ties -> lower action
        if best != 0 and 0 in tried and self.Q[(state, best)] <= self.Q[(state, 0)] + self.margin:
            return 0                  # not clearly better than the baseline: keep it
        return best

    def choose(self, state: State, allowed) -> int:
        """Epsilon-greedy: with probability epsilon a random allowed action
        (explore), otherwise the greedy one (exploit)."""
        allowed = tuple(allowed)
        if self.epsilon > 0 and self.rng.random() < self.epsilon:
            return self.rng.choice(allowed)
        return self.greedy(state, allowed)

    # ---------- learning ----------

    def value(self, state: Optional[State], allowed) -> float:
        """Value of being in `state`: the best tried action's Q (0 if terminal or nothing tried)."""
        if state is None:
            return 0.0
        tried = [a for a in allowed if self.visits.get((state, a), 0) > 0]
        return max((self.Q[(state, a)] for a in tried), default=0.0)

    def target(self, t) -> float:
        raise NotImplementedError

    def update(self, t) -> float:
        """One learning step from a Transition. Returns the TD error."""
        key = (t.state, t.action)
        self.visits[key] += 1
        alpha = self.alpha if self.alpha is not None else 1.0 / self.visits[key]
        error = self.target(t) - self.Q[key]
        self.Q[key] += alpha * error
        return error

    def learn_day(self, trs) -> None:
        for t in trs:
            self.update(t)

    # ---------- saving ----------

    def to_dict(self) -> dict:
        return {"name": self.name, "gamma": self.gamma, "alpha": self.alpha, "margin": self.margin,
                "table": [[list(s), a, self.Q[(s, a)], n] for (s, a), n in self.visits.items()]}

    def save(self, path, **meta) -> None:
        """Write the table and settings as JSON; `meta` adds notes (view, config, days...)."""
        with open(path, "w") as f:
            json.dump({**self.to_dict(), "meta": meta}, f)

    @classmethod
    def load(cls, path, epsilon: float = 0.0):
        with open(path) as f:
            d = json.load(f)
        agent = cls(gamma=d["gamma"], alpha=d["alpha"], epsilon=epsilon, margin=d.get("margin", 0.0))
        for s, a, q, n in d["table"]:
            agent.Q[(tuple(s), a)] = q
            agent.visits[(tuple(s), a)] = n
        return agent


class QLearningAgent(TabularAgent):
    """Q-learning (4.3): learns the value of acting greedily, whatever it actually did next."""
    name = "q_learning"

    def target(self, t) -> float:
        return t.reward + self.gamma * self.value(t.next_state, t.next_allowed)


class SarsaAgent(TabularAgent):
    """SARSA (4.4): learns the value of what it actually does next, exploration included."""
    name = "sarsa"

    def target(self, t) -> float:
        if t.next_state is None:
            return t.reward
        return t.reward + self.gamma * self.Q.get((t.next_state, t.next_action), 0.0)