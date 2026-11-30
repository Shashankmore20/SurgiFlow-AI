"""What-if: the same days under two networks, broken down by neighborhood.

    python scripts/compare_configs.py configs/boston.json configs/boston_with_carney.json

For each zone: average minutes from the emergency call to the start of surgery,
and the share of emergencies that went past their safe-wait limit. Both
networks face the same patients (same seeds, same city demand).
"""
from __future__ import annotations

import argparse
import statistics
from collections import defaultdict
from pathlib import Path

from surgiflow.evaluation.days import load_day
from surgiflow.evaluation.harness import load_config
from surgiflow.evaluation.methods import METHODS
from surgiflow.evaluation.objective import objective
from surgiflow.sim.core import Network


def by_zone(config_path, method, seeds):
    cfg = load_config(config_path)
    response, late, costs = defaultdict(list), defaultdict(list), []
    for seed in seeds:
        setup = METHODS[method].build(cfg)
        sim = setup.simulator(Network.from_config(config_path))
        patients = {p.id: p for p in load_day(sim, cfg, seed)}
        if setup.before_run is not None:
            setup.before_run(sim, cfg, seed)
        sim.run(until=cfg["horizon_min"])
        costs.append(objective(sim.log, cfg, sim.unserved())[0])
        for r in sim.log:
            if r["emergency"]:
                p = patients[r["surgery"]]
                waited = r["start"] - r["call_time"]
                response[p.zone].append(waited)
                late[p.zone].append(waited > p.max_wait)
    return cfg["zones"], response, late, statistics.fmean(costs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config_a")
    ap.add_argument("config_b")
    ap.add_argument("--method", default="urgency+capacity", choices=sorted(METHODS))
    ap.add_argument("--seeds", type=int, default=100)
    args = ap.parse_args()

    seeds = range(args.seeds)
    zones, ra, la, ca = by_zone(args.config_a, args.method, seeds)
    _, rb, lb, cb = by_zone(args.config_b, args.method, seeds)
    a, b = Path(args.config_a).stem, Path(args.config_b).stem
    print(f"{args.method}, {args.seeds} days. Minutes from call to surgery start "
          f"(and % past safe-wait limit)\n")
    print(f"{'zone':32}{a:>18}{b:>26}{'change':>10}")
    for z, name in enumerate(zones):
        if not ra[z] or not rb[z]:
            continue
        ma, mb = statistics.fmean(ra[z]), statistics.fmean(rb[z])
        pa, pb = 100 * statistics.fmean(la[z]), 100 * statistics.fmean(lb[z])
        print(f"{name:32}{ma:10.1f} ({pa:4.1f}%){mb:16.1f} ({pb:4.1f}%){mb - ma:+10.1f}")
    print(f"\nmean day cost: {a} {ca:.1f}   {b} {cb:.1f}")


if __name__ == "__main__":
    main()
