"""Tests for the lookahead allocator (3.7, D24): fair (no peeking) and repeatable."""
from pathlib import Path

from surgiflow.agents.baselines import urgency_first_policy
from surgiflow.agents.rollout import RolloutAllocator
from surgiflow.agents.transfers import transfer_if_faster
from surgiflow.evaluation.days import load_day
from surgiflow.evaluation.harness import load_config, run_day
from surgiflow.evaluation.methods import METHODS, Setup
from surgiflow.sim.core import Network, Surgery

BOSTON = Path(__file__).resolve().parent.parent / "configs" / "boston.json"


class Spy(RolloutAllocator):
    """Records every decision the lookahead makes."""
    def __init__(self, cfg, **kw):
        super().__init__(cfg, **kw)
        self.choices = []

    def __call__(self, patient, network, clock):
        c = super().__call__(patient, network, clock)
        self.choices.append((patient.id, c))
        return c


def busy_morning(hidden_variant):
    """Same visible situation at minute 120; the hidden future differs by variant:
    real durations of waiting cases, and whether more real calls come later."""
    cfg = load_config(BOSTON)
    spy = Spy(cfg, futures=3)
    setup = Setup(urgency_first_policy, spy, transfer=transfer_if_faster)
    sim = setup.simulator(Network.from_config(BOSTON))
    for i in range(12):                                   # a queue builds at two hospitals
        s = Surgery(f"S{i}", 120, actual_duration=200 if hidden_variant == 0 else 400,  # nobody finishes by 120
                    planned_start=0)
        sim.add_surgery(s, 0, hospital=i % 2)
    sim.add_emergency(Surgery("X", 90, urgency=1, procedure="general"), call_time=120, zone=1)
    if hidden_variant == 1:                               # real future the dispatcher can't know
        for j in range(15):
            sim.add_emergency(Surgery(f"Y{j}", 120, urgency=1, procedure="general"),
                              call_time=150 + j, zone=1)
    sim.run(until=120)
    return spy.choices[0]


def test_decision_ignores_the_hidden_future():
    # real durations and real future calls differ completely; the choice must not
    assert busy_morning(0) == busy_morning(1)


def test_lookahead_does_not_change_the_real_simulation():
    cfg = load_config(BOSTON)
    spy = Spy(cfg, futures=2)
    sim = Setup(urgency_first_policy, spy, transfer=transfer_if_faster).simulator(
        Network.from_config(BOSTON))
    load_day(sim, cfg, 0)
    sim.run(until=cfg["horizon_min"])
    assert sim.allocate is spy                            # restored after every copy
    assert all(not s.id.startswith("future-") for h in sim.network.hospitals
               for s in h.waiting + h.inbound)
    assert all(not r["surgery"].startswith("future-") for r in sim.log)


def test_same_day_same_decisions():
    m = METHODS["lookahead+urgency+transfer"]
    assert run_day(m, BOSTON, 3) == run_day(m, BOSTON, 3)
