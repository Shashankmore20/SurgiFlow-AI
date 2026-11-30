"""Transfer baseline (2.11, D21): move a waiting emergency to another hospital
when it would clearly start surgery sooner there, even after the transfer trip.

A rule, not a learning method, like the other baselines. It uses only what a
coordinator could see: planned durations (never actual_duration), who is in
each room, who is waiting and who is already on the way.
"""
from __future__ import annotations

from collections import defaultdict

MARGIN_MIN = 30          # only move if it saves at least this much; moving has a cost
ELECTIVE_RANK = 99


def _rank(s, waiting):
    """Urgency-first queue order (what urgency_first_policy does). Patients still
    on the way (inbound) haven't arrived, so they go after waiting patients of
    the same urgency (their `arrival` isn't stamped yet)."""
    return (s.urgency if s.urgency is not None else ELECTIVE_RANK,
            0 if s in waiting else 1, s.arrival, s.id)


def _room_free_times(hospital, clock):
    return [max(clock, r.current.start_time + r.current.duration) if r.current is not None
            else clock for r in hospital.rooms]


def _start_after(free, ahead, arrive):
    """Earliest start for someone arriving at `arrive` behind `ahead` (planned
    durations), each taking the earliest free room."""
    free = list(free)
    for d in ahead:
        i = free.index(min(free))
        free[i] += d
    return max(arrive, min(free))


def transfer_if_faster(hospital, network, clock, margin=MARGIN_MIN):
    """For each waiting emergency (never transferred before), estimate when it
    starts here vs at every capable hospital (transfer time + that queue), and
    move it if somewhere is at least `margin` minutes sooner. Electives stay put."""
    if any(r.current is None for r in hospital.rooms):
        return []                                       # a room is free here
    rank = {p.id: _rank(p, hospital.waiting) for p in hospital.waiting + hospital.inbound}
    queue = sorted(hospital.waiting + hospital.inbound, key=lambda p: rank[p.id])
    here_free = _room_free_times(hospital, clock)
    sent = defaultdict(list)                            # load we add to each destination now
    moved, moves = set(), []
    for s in queue:
        if s not in hospital.waiting or not s.emergency or s.transfers > 0:
            continue
        ahead = [p.duration for p in queue if rank[p.id] < rank[s.id] and p.id not in moved]
        here = _start_after(here_free, ahead, clock)
        best = None
        for d in network.hospitals:
            if d.id == hospital.id or s.procedure not in d.capabilities:
                continue
            arrive = clock + network.transfer_time(hospital.id, d.id)
            there = _start_after(_room_free_times(d, clock),
                                 [p.duration for p in d.waiting + d.inbound] + sent[d.id], arrive)
            if there + margin < here and (best is None or there < best[0]):
                best = (there, d.id)
        if best is not None:
            moves.append((s, best[1]))
            sent[best[1]].append(s.duration)
            moved.add(s.id)
    return moves
