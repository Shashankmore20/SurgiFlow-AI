"""End-to-end audit: are the simulator's results physically valid, is the cost
computed correctly, and are the runs reproducible? Also reports the metrics the
proposal promised, per method.

    python scripts/verify.py                          # Boston, 50 test days, every method
    python scripts/verify.py --seeds 10 --fast        # quick: skips lookahead/replan/SA/GA
    python scripts/verify.py --config configs/base.json

It replays each (method, day) the same way the harness does and checks the
REAL log after the run (not the method's internal state):

  accounting    every patient is exactly one of: operated, unserved, cancelled
  timing        no surgery before the patient is there; electives never before
                their booked time; emergencies never before their call
  durations     each surgery lasts exactly its drawn actual duration
  rooms         no room holds two patients at once (incl. bed-blocked time);
                room ids exist; the hospital can do the procedure
  beds          recovery/ICU beds in use never exceed the hospital's beds
  transfers     no patient moved more than the limit
  objective     cost recomputed here from the log, independently of objective.py,
                matches the harness's cost
  repeatable    the harness's own run of day 0 gives the same cost as this replay

Exit code 0 only if every check passes. Paste the last block ("FINGERPRINT")
back to compare machines: identical numbers mean identical results.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import statistics
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from surgiflow.evaluation.days import load_day  # noqa: E402
from surgiflow.evaluation.harness import load_config, run_day  # noqa: E402
from surgiflow.evaluation.objective import objective  # noqa: E402
from surgiflow.evaluation.methods import METHODS, available  # noqa: E402
from surgiflow.sim.core import Network  # noqa: E402

SLOW = {"lookahead+urgency+transfer", "replan+capacity+transfer",
        "sa+urgency+capacity", "ga+urgency+capacity"}
EPS = 1e-6


def independent_cost(log, unserved, cfg):
    """Re-derive the objective from the log with a separate implementation
    (written from D8/D10, not copied from objective.py)."""
    o, regular, horizon = cfg["objective"], cfg["regular_hours_min"], cfg.get("horizon_min", 1440)
    mult = {int(k): v for k, v in o["urgency_wait_multiplier"].items()}
    limit = {u["level"]: u["max_wait_min"] for u in cfg["emergencies"]["urgency_levels"]}
    parts = dict.fromkeys(["wait", "delay", "overtime", "disruption", "imbalance",
                           "transfers", "unserved"], 0.0)
    last = {}
    busy = defaultdict(float)
    for r in log:
        if r["emergency"]:
            w = r["start"] - r["call_time"]
            parts["wait"] += mult[r["urgency"]] * w
            parts["delay"] += max(0.0, w - limit[r["urgency"]])
        elif r["planned_start"] is not None:
            parts["disruption"] += abs(r["start"] - r["planned_start"])
        parts["transfers"] += r["transfers"]
        if r["start"] < regular:
            k = (r["hospital"], r["room"])
            last[k] = max(last.get(k, 0.0), r["room_release"] or r["end"])
        busy[r["hospital"]] += r["end"] - r["start"]
    for s in unserved:
        parts["transfers"] += s.transfers
        if s.emergency:
            w = horizon - (s.call_time if s.call_time is not None else s.arrival)
            parts["wait"] += mult[s.urgency] * w
            parts["delay"] += max(0.0, w - limit[s.urgency])
        elif s.planned_start is not None:
            parts["disruption"] += max(0.0, horizon - s.planned_start)
    parts["unserved"] = len(unserved)
    parts["overtime"] = sum(max(0.0, t - regular) for t in last.values())
    util = [busy[h["id"]] / (h["n_or"] * regular) for h in cfg["hospitals"]]
    parts["imbalance"] = statistics.pstdev(util) if len(util) > 1 else 0.0
    return sum(o["weights"].get(k, 0) * v for k, v in parts.items())


def audit(method_name, config_path, seed):
    cfg = load_config(config_path)
    method = METHODS[method_name]
    setup = method.build(cfg)
    net = Network.from_config(config_path)
    sim = setup.simulator(net)
    patients = load_day(sim, cfg, seed)
    if setup.before_run is not None:
        setup.before_run(sim, cfg, seed)
    sim.run(until=cfg["horizon_min"])

    fails = []
    by_id = {p.id: p for p in patients}
    log, unserved = sim.log, sim.unserved()
    served = [r["surgery"] for r in log]
    unserved_ids = [s.id for s in unserved]
    cancelled = [c["surgery"] for c in sim.cancellations]

    # accounting
    allx = served + unserved_ids + cancelled
    if len(allx) != len(set(allx)):
        dup = [i for i in set(allx) if allx.count(i) > 1]
        fails.append(f"accounting: counted twice {dup[:5]}")
    if set(allx) != set(by_id):
        fails.append(f"accounting: missing {sorted(set(by_id) - set(allx))[:5]} "
                     f"extra {sorted(set(allx) - set(by_id))[:5]}")

    hospitals = {h["id"]: h for h in cfg["hospitals"]}
    rooms = defaultdict(list)
    bed_events = defaultdict(list)
    horizon = cfg["horizon_min"]
    for r in log:
        p = by_id.get(r["surgery"])
        h = hospitals[r["hospital"]]
        # timing
        if r["start"] < r["arrival"] - EPS:
            fails.append(f"timing: {r['surgery']} starts {r['start']} before arrival {r['arrival']}")
        if r["emergency"] and r["start"] < r["call_time"] - EPS:
            fails.append(f"timing: {r['surgery']} starts before its call")
        if not r["emergency"] and r["planned_start"] is not None and r["start"] < r["planned_start"] - EPS:
            fails.append(f"timing: elective {r['surgery']} starts {r['start']} before booked {r['planned_start']}")
        if r["emergency"] and p is not None:
            first_leg = net.travel_time(p.zone, r["hospital"]) if r["transfers"] == 0 else 0
            if r["start"] < r["call_time"] + first_leg - EPS:
                fails.append(f"timing: {r['surgery']} operated before the ambulance could arrive")
        # durations
        if p is not None and p.actual_duration is not None and abs((r["end"] - r["start"]) - p.actual_duration) > EPS:
            fails.append(f"durations: {r['surgery']} lasted {r['end'] - r['start']}, drawn {p.actual_duration}")
        # rooms / capability
        if not 0 <= r["room"] < h["n_or"]:
            fails.append(f"rooms: {r['surgery']} in room {r['room']} of hospital {h['id']} ({h['n_or']} rooms)")
        if r["procedure"] not in h["capabilities"]:
            fails.append(f"rooms: {r['surgery']} ({r['procedure']}) at hospital {h['id']} which can't do it")
        release = r["room_release"] if r["room_release"] is not None else max(r["end"], horizon)
        if release < r["end"] - EPS:
            fails.append(f"rooms: {r['surgery']} released before it ended")
        rooms[(r["hospital"], r["room"])].append((r["start"], release, r["surgery"]))
        # beds
        if p is not None and p.needs_bed and r["room_release"] is not None:
            bed_events[r["hospital"]].append((r["room_release"], +1))
            bed_events[r["hospital"]].append((r["room_release"] + p.bed_stay, -1))
        if r["transfers"] > sim.max_transfers:
            fails.append(f"transfers: {r['surgery']} moved {r['transfers']} times")

    for key, iv in rooms.items():
        iv.sort()
        for (s1, e1, a), (s2, e2, b) in zip(iv, iv[1:]):
            if s2 < e1 - EPS:
                fails.append(f"rooms: {a} and {b} overlap in hospital {key[0]} room {key[1]}")
    for hid, ev in bed_events.items():
        ev.sort(key=lambda x: (x[0], x[1]))   # frees before takes at the same minute
        n = peak = 0
        for _, d in ev:
            n += d
            peak = max(peak, n)
        if peak > hospitals[hid]["n_icu_beds"]:
            fails.append(f"beds: hospital {hid} used {peak} beds, has {hospitals[hid]['n_icu_beds']}")

    # objective
    total, _ = objective(log, cfg, unserved)
    mine = independent_cost(log, unserved, cfg)
    if abs(mine - total) > 1e-6 * max(1.0, abs(mine)):
        fails.append(f"objective: recomputed {mine:.3f} vs objective.py {total:.3f}")

    # proposal metrics
    regular = cfg["regular_hours_min"]
    em = [r for r in log if r["emergency"]]
    limit = {u["level"]: u["max_wait_min"] for u in cfg["emergencies"]["urgency_levels"]}
    resp = [r["start"] - r["call_time"] for r in em]
    crit = [r["start"] - r["call_time"] for r in em if r["urgency"] == 1]
    within = sum(r["start"] - r["call_time"] <= limit[r["urgency"]] for r in em)
    busy_reg = sum(max(0.0, min(r["end"], regular) - r["start"]) for r in log if r["start"] < regular)
    or_min = sum(h["n_or"] for h in cfg["hospitals"]) * regular
    el = [r for r in log if not r["emergency"] and r["planned_start"] is not None]
    metrics = {
        "resp_mean": statistics.fmean(resp) if resp else 0.0,
        "resp_crit": statistics.fmean(crit) if crit else 0.0,
        "within_limit": within / len(em) if em else 1.0,
        "or_util": busy_reg / or_min,
        "elective_shift": statistics.fmean(r["start"] - r["planned_start"] for r in el) if el else 0.0,
        "blocked_min": sum(r["blocked_min"] or 0 for r in log),
        "transfers": sum(r["transfers"] for r in log) + sum(s.transfers for s in unserved),
        "unserved": len(unserved),
    }
    return {"method": method_name, "seed": seed, "total": total, "fails": fails,
            "metrics": metrics}


def _job(args):
    return audit(*args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/boston.json"))
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--fast", action="store_true", help="skip the slow search methods")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()

    cfg = load_config(args.config)
    names = [m for m in sorted(METHODS) if available(METHODS[m], cfg)]
    if args.fast:
        names = [m for m in names if m not in SLOW]
    jobs = [(m, args.config, s) for m in names for s in range(args.seeds)]
    print(f"Auditing {len(names)} methods x {args.seeds} days on {Path(args.config).name} "
          f"({len(jobs)} runs, {args.workers} workers)...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_job, jobs, chunksize=1))

    # repeatability: day 0 of every method again
    again = {m: run_day(METHODS[m], args.config, 0)["total"] for m in names}
    first = {r["method"]: r["total"] for r in results if r["seed"] == 0}

    by_check = defaultdict(list)
    for r in results:
        for f in r["fails"]:
            by_check[f.split(":")[0]].append(f"{r['method']} day {r['seed']}: {f}")
    for m in names:
        if abs(again[m] - first[m]) > 1e-9:
            by_check["repeatable"].append(f"{m}: day 0 gave {first[m]} then {again[m]}")

    print("\nCHECKS")
    ok = True
    for c in ["accounting", "timing", "durations", "rooms", "beds", "transfers", "objective",
              "repeatable"]:
        bad = by_check.get(c, [])
        ok &= not bad
        print(f"  {'PASS' if not bad else 'FAIL'}  {c}" + (f"  ({len(bad)} problems)" if bad else ""))
        for line in bad[:5]:
            print(f"        {line}")

    print("\nPROPOSAL METRICS (mean per day)")
    head = (f"{'method':38s} {'cost':>7s} {'resp':>6s} {'crit':>6s} {'in lim':>7s} "
            f"{'OR util':>7s} {'el.shift':>8s} {'blocked':>8s} {'transf':>6s} {'unserv':>6s}")
    print(head)
    agg = defaultdict(list)
    for r in results:
        agg[r["method"]].append(r)
    for m in sorted(agg, key=lambda m: statistics.fmean(x["total"] for x in agg[m])):
        rs = agg[m]
        f = lambda k: statistics.fmean(x["metrics"][k] for x in rs)  # noqa: E731
        print(f"{m:38s} {statistics.fmean(x['total'] for x in rs):7.0f} {f('resp_mean'):6.1f} "
              f"{f('resp_crit'):6.1f} {100 * f('within_limit'):6.1f}% {100 * f('or_util'):6.1f}% "
              f"{f('elective_shift'):8.1f} {f('blocked_min'):8.0f} {f('transfers'):6.2f} "
              f"{f('unserved'):6.2f}")
    print("  resp = minutes from call to surgery (all emergencies), crit = urgency 1 only,\n"
          "  in lim = emergencies operated within their safe wait, OR util = share of regular-hours\n"
          "  room time in surgery, el.shift = minutes electives started after their booking,\n"
          "  blocked = room-minutes blocked waiting for a recovery bed.")

    print("\nFINGERPRINT (mean cost per method; compare across machines)")
    h = hashlib.sha256()
    for m in sorted(agg):
        mean = statistics.fmean(x["total"] for x in agg[m])
        h.update(f"{m}:{mean:.6f}".encode())
        print(f"  {m:38s} {mean:12.4f}")
    print(f"  python {sys.version.split()[0]}  hash {h.hexdigest()[:16]}")

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
