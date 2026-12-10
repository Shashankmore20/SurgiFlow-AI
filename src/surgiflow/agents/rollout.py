"""Lookahead (rollout) allocation (3.7, D24).

At each emergency call, try each promising hospital: copy the simulation as it
is right now, send the patient there, and play the rest of the day forward
with the base rules (capacity-aware allocation for later calls, the same
scheduling and transfer policies). Do this on a few sampled futures and pick
the hospital with the lowest average cost. Every candidate is scored on the
SAME sampled futures (common random numbers), so differences between them
come from the choice, not from luck.

Fairness, no peeking (D24): inside a copied future
  * real upcoming calls and cancellations are removed; future calls are
    sampled fresh from the config (same generator, different random numbers);
  * every surgery not finished yet gets a fresh duration sampled around its
    PLANNED length (for one in progress: longer than what has already passed);
  * what a dispatcher can see stays as is: who is where, queues, beds.
"""
from __future__ import annotations

import copy
import heapq
import itertools
import random
import zlib

from surgiflow.agents.baselines import _estimated_start, capacity_aware_policy
from surgiflow.agents.rl.accrued import accrued_cost
from surgiflow.sim.durations import sample_actual_duration
from surgiflow.sim.emergencies import generate_emergencies


class RolloutAllocator:
    def __init__(self, cfg, futures=4, top=3, base=capacity_aware_policy, seed=0):
        self.cfg, self.futures, self.top, self.base, self.seed = cfg, futures, top, base, seed
        self.sim = None
        self.sigma = cfg.get("duration_sigma", 0.25)

    def attach(self, sim):
        self.sim = sim

    # ----------------------------------------------------------------- policy
    def __call__(self, patient, network, clock):
        options = [h for h in network.hospitals if patient.procedure in h.capabilities]
        if not options:
            raise ValueError(f"no hospital can handle '{patient.procedure}'")
        if self.sim is None or len(options) == 1:
            return self.base(patient, network, clock)

        # only the `top` most promising hospitals by the capacity-aware estimate
        def est(h):
            travel = network.travel_time(patient.zone, h.id)
            return (_estimated_start(h, clock + travel, clock) - clock, travel, h.id)
        candidates = [h.id for h in sorted(options, key=est)[:self.top]]

        totals = {hid: 0.0 for hid in candidates}
        for j in range(self.futures):
            seed = zlib.crc32(f"{self.seed}|{patient.id}|{clock}|{j}".encode())
            for hid in candidates:
                totals[hid] += self._play_out(patient, hid, clock, seed)
        return min(candidates, key=lambda hid: (totals[hid], candidates.index(hid)))

    # ------------------------------------------------------------ one future
    def _play_out(self, patient, hid, clock, seed):
        twin, p = fork(self.sim, patient)
        twin.allocate = self.base
        rng = random.Random(seed)
        resample_future(twin, clock, rng, self.cfg)
        send(twin, p, hid, clock)
        twin.run(until=self.cfg["horizon_min"])
        return accrued_cost(twin, self.cfg, self.cfg["horizon_min"], final=True)

    def _resample_future(self, twin, clock, rng):
        resample_future(twin, clock, rng, self.cfg)


# ---- shared by the lookahead (3.7) and replanning (3.5) --------------------------
def fork(sim, *extra):
    """Deep copy of a running simulation (and of `extra` objects, consistently).
    The real simulation is not changed; its allocator is left out of the copy."""
    saved = sim.allocate
    sim.allocate = None                      # don't copy the allocator into the copy
    try:
        # Python 3.14 can't copy itertools.count (the event tie-breaker), so give
        # the real sim and the copy each a fresh counter at the same position.
        # Event order is unchanged: numbers only have to keep increasing.
        n = next(sim._tie)
        sim._tie = itertools.count(n)
        memo = {id(sim._tie): itertools.count(n)}
        twin = copy.deepcopy(sim, memo)
        copies = [copy.deepcopy(x, memo) for x in extra]
    finally:
        sim.allocate = saved
    return (twin, *copies)


def send(twin, patient, hid, clock):
    """What Simulator._on_call does once the hospital is chosen."""
    patient.hospital = hid
    twin.network.hospitals[hid].inbound.append(patient)
    twin.schedule(clock + twin.network.travel_time(patient.zone, hid), "ARRIVAL", patient)


def resample_future(twin, clock, rng, cfg):
    """Replace everything a dispatcher can't know with sampled values (D24)."""
    sigma = cfg.get("duration_sigma", 0.25)
    kept, running = [], []
    for time, tie, kind, data in twin._events:
        if kind in ("CALL", "CANCEL"):
            continue                         # real future calls / cancellations: unknown
        if kind == "END":
            running.append((tie, data))
            continue
        kept.append((time, tie, kind, data))
    # Surgeries in progress get fresh end times. Draw in a VISIBLE order (by id):
    # the heap order depends on the real (hidden) end times, so drawing in heap
    # order would tie the samples to hidden information (D27).
    for tie, room in sorted(running, key=lambda x: x[1].current.id):
        s = room.current
        elapsed = clock - s.start_time
        d = sample_actual_duration(s.duration, rng, sigma)
        for _ in range(20):                  # must run longer than it already has
            if d > elapsed:
                break
            d = sample_actual_duration(s.duration, rng, sigma)
        end = s.start_time + max(d, elapsed + 1)
        row = twin._rows[s.id]
        row["end"], row["actual"] = end, end - s.start_time
        s.actual_duration = end - s.start_time
        kept.append((end, tie, "END", room))
    twin._events = kept
    heapq.heapify(twin._events)

    # not started yet: fresh duration around the plan
    pending = [d for _, _, k, d in twin._events if k == "ARRIVAL"]
    pending += [s for h in twin.network.hospitals for s in h.waiting + h.inbound]
    for s in sorted({id(x): x for x in pending}.values(), key=lambda x: x.id):
        s.actual_duration = sample_actual_duration(s.duration, rng, sigma)

    # fresh future calls, after now
    for call_time, zone, s in generate_emergencies(cfg, rng):
        if call_time > clock:
            s.id = f"future-{s.id}"
            twin.add_emergency(s, call_time, zone)
