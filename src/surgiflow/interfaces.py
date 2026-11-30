"""Shared interfaces (task 1.5): the contracts every module codes against.

Pipeline:
    generator (2.6)  config + seed  ->  Instance          all randomness lives here
    simulator (2.x)  Instance + policies  ->  log         deterministic, no random numbers
    objective (1.6)  log + config  ->  (cost, components)

Rules:
  * Policies may read `duration` (planned), never `actual_duration` (true, hidden).
  * Policies read the network/hospitals but never modify them.
  * Emergencies: `call_time` = when the call came in; `arrival` = when the patient
    reaches the hospital (set by the simulator). Wait is measured from `call_time`.
  * Electives: `arrival` = `planned_start` (available at its booked time).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Protocol

from surgiflow.sim.core import Hospital, Network, Surgery


@dataclass
class Instance:
    """One simulated day, fully determined by (config, seed).

    The generator builds it; the simulator only reads it. Running every method
    on the same Instance is what makes comparisons fair.
    """
    seed: int
    config: dict
    electives: List[Surgery] = field(default_factory=list)   # hospital, planned_room/start set
    emergencies: List[Surgery] = field(default_factory=list) # zone, call_time set; hospital chosen by the allocation policy
    cancellations: List[tuple[str, int]] = field(default_factory=list)  # (surgery id, cancel minute), all before planned_start


class Generator(Protocol):
    """2.6: same config + seed must always give an identical Instance."""
    def __call__(self, config: dict, seed: int) -> Instance: ...


class SchedulingPolicy(Protocol):
    """Called when a room is free and someone is waiting at `hospital`.

    Return one of hospital.waiting to start now, or None to keep the room free.
    Examples: FIFO (core.fifo_policy), urgency-first (2.7), SA/GA (3.x), RL (4.x).
    """
    def __call__(self, hospital: Hospital, clock: float) -> Optional[Surgery]: ...


class AllocationPolicy(Protocol):
    """Called when an emergency call comes in. Return the hospital id to send it to.

    Must return a hospital whose capabilities include patient.procedure.
    Examples: nearest capable hospital, capacity-aware heuristic (2.8), RL (4.x).
    """
    def __call__(self, patient: Surgery, network: Network, clock: float) -> int: ...


class TransferPolicy(Protocol):
    """2.11: called after every event for each hospital with patients waiting.

    Return a list of (surgery, destination hospital id) for patients in
    hospital.waiting to move, or [] to move nobody. Destinations must be able to
    do the procedure; each patient can be moved at most max_transfers times.
    Example: transfer_if_faster (agents/baselines.py).
    """
    def __call__(self, hospital: Hospital, network: Network, clock: float) -> list: ...

# Fields in every simulator log record. The objective (1.6) relies on these.
LOG_FIELDS = (
    "surgery", "hospital", "room", "kind", "emergency", "urgency", "procedure",
    "call_time", "arrival", "start", "end", "planned", "actual",
    "planned_start", "transfers", "room_release", "blocked_min",
)
