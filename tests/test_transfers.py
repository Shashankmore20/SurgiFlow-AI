"""Tests for inter-hospital transfers (2.11, D21)."""
import pytest

from surgiflow.agents.transfers import transfer_if_faster
from surgiflow.evaluation.objective import objective_components
from surgiflow.sim.core import Hospital, Network, Simulator, Surgery
from surgiflow.viz.timeline import Timeline

CFG = {"horizon_min": 1440, "regular_hours_min": 600,
       "hospitals": [{"id": 0, "n_or": 1}, {"id": 1, "n_or": 1}],
       "emergencies": {"urgency_levels": [{"level": 1, "max_wait_min": 60},
                                          {"level": 2, "max_wait_min": 240},
                                          {"level": 3, "max_wait_min": 1440}]},
       "objective": {"urgency_wait_multiplier": {"1": 4, "2": 2, "3": 1},
                     "weights": {"transfers": 15}}}


def two_hospitals(caps1=("general",)):
    hs = [Hospital(0, 1, capabilities=["general", "trauma"]),
          Hospital(1, 1, capabilities=list(caps1))]
    return Network(hs, ["Z0"], [[5, 30]], [[0, 10], [10, 0]])


def busy_with_waiting_emergency(transfer=None, procedure="general"):
    """Hospital 0's only room is busy for 300 min; an emergency waits behind it."""
    sim = Simulator(two_hospitals(), transfer=transfer)
    sim.add_surgery(Surgery("long", 300), 0, hospital=0)
    e = Surgery("E", 60, urgency=1, procedure=procedure)
    sim.add_emergency(e, call_time=0, zone=0)        # nearest = hospital 0, arrives at 5
    return sim, e


def move_everyone_to_1(hospital, network, clock):
    return [(s, 1) for s in hospital.waiting if hospital.id == 0 and s.transfers == 0]


def test_no_transfer_policy_means_no_transfers():
    sim, e = busy_with_waiting_emergency()
    sim.run()
    assert sim.transfers == [] and e.transfers == 0
    assert {r["surgery"]: r["hospital"] for r in sim.log}["E"] == 0


def test_transfer_moves_patient_after_transfer_time():
    sim, e = busy_with_waiting_emergency(transfer=move_everyone_to_1)
    sim.run(until=6)                                  # arrived at 5, moved at 5
    assert e in sim.network.hospitals[1].inbound and e.transfers == 1
    sim.run()
    row = {r["surgery"]: r for r in sim.log}["E"]
    assert row["hospital"] == 1 and row["arrival"] == 15 and row["start"] == 15
    assert row["call_time"] == 0 and row["transfers"] == 1     # wait counts from the call
    assert sim.transfers[0] == {"surgery": "E", "from": 0, "to": 1, "time": 5, "arrive": 15,
                                "waiting_since": 5, "urgency": 1, "emergency": True}


def test_cannot_transfer_to_a_hospital_that_cannot_operate():
    sim, _ = busy_with_waiting_emergency(transfer=move_everyone_to_1, procedure="trauma")
    with pytest.raises(ValueError):
        sim.run()


def test_cannot_transfer_twice_or_to_same_place():
    def ping_pong(hospital, network, clock):
        return [(s, 1 - hospital.id) for s in hospital.waiting]

    sim, _ = busy_with_waiting_emergency(transfer=ping_pong)
    sim.add_surgery(Surgery("long1", 300), 0, hospital=1)     # keep hospital 1 busy too
    with pytest.raises(ValueError):
        sim.run()

    sim, _ = busy_with_waiting_emergency(transfer=lambda h, n, c: [(s, h.id) for s in h.waiting])
    with pytest.raises(ValueError):
        sim.run()


def test_cancel_during_transfer_drops_patient():
    sim, e = busy_with_waiting_emergency(transfer=move_everyone_to_1)
    sim.cancel_surgery(e, time=8)                     # on the way to hospital 1
    sim.run()
    assert "E" not in {r["surgery"] for r in sim.log}
    assert sim.unserved() == [] and sim.network.hospitals[1].inbound == []


def test_patient_still_in_transfer_counts_as_unserved_with_its_transfer():
    sim, e = busy_with_waiting_emergency(transfer=move_everyone_to_1)
    sim.run(until=10)
    parts = objective_components(sim.log, CFG, sim.unserved())
    assert parts["unserved"] == 1 and parts["transfers"] == 1


def test_baseline_moves_emergency_when_clearly_faster():
    sim, e = busy_with_waiting_emergency(transfer=transfer_if_faster)
    sim.run()
    row = {r["surgery"]: r for r in sim.log}["E"]
    assert row["hospital"] == 1 and row["start"] == 15          # vs 300 if it stayed


def test_baseline_keeps_patient_when_gain_is_small():
    sim = Simulator(two_hospitals(), transfer=transfer_if_faster)
    sim.add_surgery(Surgery("short", 20), 0, hospital=0)        # frees at 20
    sim.add_emergency(Surgery("E", 60, urgency=1, procedure="general"), call_time=0, zone=0)
    sim.run()
    assert sim.transfers == []                                  # 20 here vs 15 there: < margin


def test_baseline_never_moves_electives_or_to_incapable_hospitals():
    sim = Simulator(two_hospitals(), transfer=transfer_if_faster)
    sim.add_surgery(Surgery("long", 300), 0, hospital=0)
    sim.add_surgery(Surgery("elective", 60), 1, hospital=0)
    sim.add_emergency(Surgery("T", 60, urgency=1, procedure="trauma"), call_time=0, zone=0)
    sim.run()
    assert sim.transfers == []


def test_baseline_does_not_overfill_one_destination():
    sim = Simulator(two_hospitals(), transfer=transfer_if_faster)
    sim.add_surgery(Surgery("long", 200), 0, hospital=0)        # hospital 0 free at 200
    for i in range(6):
        sim.add_emergency(Surgery(f"E{i}", 60, urgency=1, procedure="general"), call_time=0, zone=0)
    sim.run()
    # It counts the patients it already sent to hospital 1 (one room), so it stops
    # once moving saves less than the margin. E0-E2 move (start 15/75/135); E3 stays
    # (200 here vs 195 there: not worth it); E4 is behind E3, so 260 here vs 195
    # there: moves; E5 stays (260 vs 255).
    assert [t["surgery"] for t in sim.transfers] == ["E0", "E1", "E2", "E4"]
    starts = {r["surgery"]: (r["hospital"], r["start"]) for r in sim.log}
    assert starts["E3"] == (0, 200) and starts["E5"] == (0, 260)


def test_timeline_draws_the_transfer_trip():
    sim, e = busy_with_waiting_emergency(transfer=move_everyone_to_1)
    sim.run()
    tl = Timeline(sim, [e], CFG)
    st = tl.state_at(10)                              # halfway between 5 and 15
    (frm, to, frac, urgency), = st["transfers"]
    assert (frm, to, urgency) == (0, 1, 1) and abs(frac - 0.5) < 1e-9
    assert st["ambulances"] == []                     # the call trip ended at 5
    assert tl.state_at(3)["ambulances"][0][1] == 0    # ambulance went to hospital 0 first
