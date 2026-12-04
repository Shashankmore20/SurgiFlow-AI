"""Features for the allocation decision: phi(state, hospital) (D23).

Q(s, a) = w . phi(s, a) estimates minus the cost still to come today if this
patient goes to hospital a. Everything here is what a dispatcher could see at
the moment of the call: planned durations (never actual_duration), rooms,
queues, ambulances already on the way, beds, the clock.

Features 0-9 depend on the hospital and drive the choice; the rest describe
the situation (same for every hospital) and help estimate how expensive the
rest of the day will be.
"""
from __future__ import annotations

from surgiflow.agents.baselines import _estimated_start

ELECTIVE = 99
NAMES = [
    # --- depend on the candidate hospital ---
    "est_wait_weighted",     # capacity-aware estimate of call-to-surgery, x urgency weight (/60)
    "urgent_wait_weighted",  # same, counting only patients at least as urgent (/60)
    "travel",                # ambulance minutes (/60)
    "queue_per_room",        # waiting + inbound per room
    "free_room_share",       # rooms free right now
    "bed_pressure",          # needs a bed x share of beds in use
    "trauma_for_nontrauma",  # trauma centre used for a non-trauma case x its queue per room
    "late_risk",             # est call-to-surgery beyond this patient's safe limit (/60)
    "is_trauma_centre",
    "community",             # general-only hospital
    # --- describe the situation ---
    "bias",
    "time_left",             # share of the day still to come
    "network_queue",         # all waiting + inbound per room in the network
    "urgency_critical",
    "urgency_urgent",
]
N = len(NAMES)
ACTION_FEATURES = 10


def _urgency_aware_start(h, patient, arrive, clock):
    """Like the capacity-aware estimate, but only patients at least as urgent go
    first (urgency-first scheduling lets this patient jump the rest)."""
    free = [max(clock, r.current.start_time + r.current.duration) if r.current is not None
            else clock for r in h.rooms]
    mine = patient.urgency if patient.urgency is not None else ELECTIVE
    for s in h.waiting + h.inbound:
        if (s.urgency if s.urgency is not None else ELECTIVE) <= mine:
            i = free.index(min(free))
            free[i] += s.duration
    return max(arrive, min(free))


def features(patient, h, network, clock, cfg):
    obj = cfg["objective"]
    mult = obj["urgency_wait_multiplier"][str(patient.urgency)]
    limits = {u["level"]: u["max_wait_min"] for u in cfg["emergencies"]["urgency_levels"]}
    travel = network.travel_time(patient.zone, h.id)
    arrive = clock + travel
    est = _estimated_start(h, arrive, clock) - clock
    est_urgent = _urgency_aware_start(h, patient, arrive, clock) - clock
    rooms = max(len(h.rooms), 1)
    queue = (len(h.waiting) + len(h.inbound)) / rooms
    free_rooms = sum(r.current is None for r in h.rooms) / rooms
    beds_used = h.beds_in_use / h.recovery_beds if h.recovery_beds else 1.0
    trauma = "trauma" in h.capabilities
    all_rooms = sum(len(x.rooms) for x in network.hospitals) or 1
    net_queue = sum(len(x.waiting) + len(x.inbound) for x in network.hospitals) / all_rooms
    return [
        mult * est / 60, mult * est_urgent / 60, travel / 60, queue, free_rooms,
        (1.0 if patient.needs_bed else 0.0) * beds_used,
        (1.0 if trauma and patient.procedure != "trauma" else 0.0) * queue,
        max(0.0, est_urgent - limits[patient.urgency]) / 60,
        1.0 if trauma else 0.0, 1.0 if h.capabilities == ["general"] else 0.0,
        1.0, max(0.0, 1 - clock / cfg["horizon_min"]), net_queue,
        1.0 if patient.urgency == 1 else 0.0, 1.0 if patient.urgency == 2 else 0.0,
    ]


def warm_start_weights():
    """Weights that make the greedy choice identical to the capacity-aware rule:
    Q = -60 x (urgency weight x estimated call-to-surgery minutes / 60)."""
    w = [0.0] * N
    w[0] = -60.0
    return w
