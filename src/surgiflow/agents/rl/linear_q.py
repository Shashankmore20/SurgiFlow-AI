"""Approximate (linear) Q-learning and SARSA for allocation (4.3/4.4, D23).

Q(s, a) = w . phi(s, a). It plugs into the simulator as an allocation policy:
allocate(patient, network, clock) -> hospital id. Implemented from scratch.

Decisions happen at uneven times (each emergency call), so learning is
semi-Markov: the reward between two calls is minus the cost that built up in
between (accrued.py), and the day is one undiscounted episode ending at the
horizon. Summed over a day the rewards equal minus the day's objective.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from surgiflow.agents.rl.accrued import accrued_cost
from surgiflow.agents.rl.features import ACTION_FEATURES, N, NAMES, features, warm_start_weights

TD_CLIP = 500.0           # cost units; keeps one wild day from wrecking the weights
TIE_BREAK_TRAVEL = -0.01  # equal estimates: prefer the nearer hospital (like capacity-aware)


class LinearQAllocator:
    def __init__(self, cfg, weights=None, algo="q", alpha=0.05, epsilon=0.0,
                 learn=False, seed=0, freeze_action=False):
        assert algo in ("q", "sarsa")
        self.cfg = cfg
        self.w = list(weights) if weights is not None else warm_start_weights()
        self.algo, self.alpha, self.epsilon, self.learn = algo, alpha, epsilon, learn
        self.freeze_action = freeze_action      # learn only the situation weights (warm-up)
        self.rng = random.Random(seed)
        self.sim = None
        self._prev = None                       # (phi of last choice, cost when it was made)

    # ---------------------------------------------------------------- policy
    def q(self, phi):
        return sum(wi * fi for wi, fi in zip(self.w, phi))

    def __call__(self, patient, network, clock):
        options = [h for h in network.hospitals if patient.procedure in h.capabilities]
        if not options:
            raise ValueError(f"no hospital can handle '{patient.procedure}'")
        phis = {h.id: features(patient, h, network, clock, self.cfg) for h in options}
        qs = {hid: self.q(phi) + TIE_BREAK_TRAVEL * phi[2] for hid, phi in phis.items()}
        if self.epsilon and self.rng.random() < self.epsilon:
            choice = self.rng.choice(sorted(qs))
        else:
            choice = max(sorted(qs), key=lambda hid: qs[hid])

        if self.learn:
            now = accrued_cost(self.sim, self.cfg, clock)
            if self._prev is not None:
                phi_prev, cost_prev = self._prev
                nxt = max(qs.values()) if self.algo == "q" else qs[choice]
                self._update(phi_prev, -(now - cost_prev) + nxt)
            self._prev = (phis[choice], now)
        return choice

    # -------------------------------------------------------------- learning
    def start_day(self, sim):
        self.sim, self._prev = sim, None

    def end_day(self):
        """Terminal update at the end of the day (no future after the horizon)."""
        if self.learn and self._prev is not None:
            phi_prev, cost_prev = self._prev
            end = accrued_cost(self.sim, self.cfg, self.cfg["horizon_min"], final=True)
            self._update(phi_prev, -(end - cost_prev))
        self._prev = None

    def _update(self, phi, target):
        td = max(-TD_CLIP, min(TD_CLIP, target - self.q(phi)))
        norm = 1.0 + sum(f * f for f in phi)            # normalized step: scale-free
        for i, f in enumerate(phi):
            if self.freeze_action and i < ACTION_FEATURES:
                continue
            self.w[i] += self.alpha * td * f / norm

    # ------------------------------------------------------------ save/load
    def save(self, path, **meta):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"algo": self.algo, "features": NAMES,
                                          "weights": self.w, **meta}, indent=2))

    @staticmethod
    def load_weights(path):
        data = json.loads(Path(path).read_text())
        if data["features"] != NAMES:
            raise ValueError(f"{path} was trained with different features; retrain it")
        return data["weights"]
