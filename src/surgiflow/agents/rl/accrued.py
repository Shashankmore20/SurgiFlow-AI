"""Cost accrued so far, at any minute of a running simulation (D23).

The reward between two decisions is minus the cost that built up in between:
r = -(C(t_next) - C(t_now)). Summed over the whole day these rewards add up
to minus the day's objective (except the small imbalance term, which only
exists for the day as a whole), so the agent is trained on exactly what the
harness scores.

Uses the REAL outcome so far (it is the reward, not something the agent sees
when choosing), so reading actual end times here is fine.
"""
from __future__ import annotations


def accrued_cost(sim, cfg, t, final=False):
    """Cost built up by minute t. With final=True (end of day) it also adds the
    flat penalty for patients never operated on, as the objective does."""
    obj = cfg["objective"]
    w = obj["weights"]
    mult = obj["urgency_wait_multiplier"]
    max_wait = {u["level"]: u["max_wait_min"] for u in cfg["emergencies"]["urgency_levels"]}
    regular = cfg["regular_hours_min"]

    wait = delay = disruption = overtime = 0.0

    def add(emergency, urgency, call_time, planned_start, start):
        nonlocal wait, delay, disruption
        if emergency:
            if call_time is None or call_time > t:
                return
            waited = min(start, t) - call_time
            wait += mult[str(urgency)] * waited
            delay += max(0.0, waited - max_wait[urgency])
        elif planned_start is not None and planned_start < t:
            disruption += max(0.0, min(start, t) - planned_start)

    # patients already in surgery or done: the log row has everything
    room_overtime = {}
    for r in sim.log:
        add(r["emergency"], r["urgency"], r["call_time"], r["planned_start"], r["start"])
        if r["start"] < regular:                       # overtime only for the regular day
            freed = r["room_release"] if r["room_release"] is not None else max(r["end"], t)
            key = (r["hospital"], r["room"])
            room_overtime[key] = max(room_overtime.get(key, 0.0), max(0.0, min(freed, t) - regular))
    overtime = sum(room_overtime.values())

    # patients still waiting or on their way: no start yet
    for h in sim.network.hospitals:
        for s in h.waiting + h.inbound:
            add(s.emergency, s.urgency, s.call_time, s.planned_start, float("inf"))

    transfers = sum(1 for tr in sim.transfers if tr["time"] <= t)
    unserved = len(sim.unserved()) if final else 0
    return (w.get("unserved", 0) * unserved + w.get("wait", 0) * wait + w.get("delay", 0) * delay
            + w.get("disruption", 0) * disruption + w.get("overtime", 0) * overtime
            + w.get("transfers", 0) * transfers)
