#ablation, with vs without recovery/ICU bed shortages
#once with the real bed capacities (configs/boston.json) and once with changed capacities
# Patients are identical in both
#bed NEED is drawn by the generator whatever the capacity
#difference is whether a patient can be stuck in the OR waiting for a bed (D12).
#For each method it reports the paired cost difference, the minutes, ORs sat blocked, and whether the ranking of methods changes.

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from surgiflow.evaluation.days import load_day
from surgiflow.evaluation.harness import COMPONENTS, load_config, save
from surgiflow.evaluation.methods import METHODS, available
from surgiflow.evaluation.objective import objective
from surgiflow.sim.core import Network

ROOT = Path(__file__).resolve().parents[1]
UNLIMITED_BEDS = 10_000

DEFAULT_METHODS = [
    "urgency+capacity", "urgency+nearest", "fifo+capacity",
    "sa+urgency+capacity",
    "tab-ranked-q+urgency", "tab-ranked-sarsa+urgency",
    "tab-nearest-q+urgency", "tab-nearest-sarsa+urgency",
]


VARIANTS = {
    "unlimited": ("unlimited_beds", lambda n: UNLIMITED_BEDS, "unlimited recovery/ICU beds"),
    "half":      ("half_beds", lambda n: max(1, n // 2), "half the recovery/ICU beds (min 1)"),
}


def write_variant(src: Path, dst: Path, variant: str) -> Path:
    """Copy of src with every hospital's n_icu_beds changed for the variant."""
    _, change, text = VARIANTS[variant]
    cfg = json.loads(src.read_text())
    for h in cfg["hospitals"]:
        h["n_icu_beds"] = change(h["n_icu_beds"])
    cfg["_name"] = cfg.get("_name", src.stem)   # load the same trained models
    cfg["_ablation"] = f"{text} (copy of {src.name}, task 4.8)"
    dst.write_text(json.dumps(cfg, indent=2) + "\n")
    return dst


def run_day(method_name, config_path, seed, label):
    """Same as harness.run_day, plus the minutes ORs were blocked waiting for a bed."""
    method = METHODS[method_name]
    cfg = load_config(config_path)
    setup = method.build(cfg)
    sim = setup.simulator(Network.from_config(config_path))
    load_day(sim, cfg, seed)
    if setup.before_run is not None:
        setup.before_run(sim, cfg, seed)
    sim.run(until=cfg["horizon_min"])
    total, parts = objective(sim.log, cfg, sim.unserved())
    return {
        "method": method_name, "beds": label, "seed": seed, "total": total,
        **{k: parts.get(k, 0) for k in COMPONENTS},
        "blocked_min": sum(r.get("blocked_min") or 0 for r in sim.log),
        "blocked_cases": sum(1 for r in sim.log if (r.get("blocked_min") or 0) > 0),
    }


def _one(args):
    return run_day(*args)


def mean_ci(xs):
    m = statistics.fmean(xs)
    half = 1.96 * statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0
    return m, half


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/boston.json"))
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="unlimited",
                    help="what to compare the real bed capacity against")
    ap.add_argument("--seeds", type=int, default=200, help="test days 0..N-1 (D22)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    real = Path(args.config)
    other = real.with_name(f"{real.stem}_{VARIANTS[args.variant][0]}.json")
    if not other.exists():
        write_variant(real, other, args.variant)
        print(f"(wrote {other.relative_to(ROOT)})")

    cfg = load_config(real)
    methods = [m for m in args.methods if m in METHODS and available(METHODS[m], cfg)]
    skipped = sorted(set(args.methods) - set(methods))
    if skipped:
        print(f"(not run, missing or not available: {', '.join(skipped)})")

    seeds = list(range(args.seeds))
    jobs = [(m, str(p), s, label) for m in methods for s in seeds
            for p, label in ((real, "real"), (other, args.variant))]
    if args.workers <= 1:
        rows = [_one(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(_one, jobs, chunksize=max(1, len(jobs) // (args.workers * 4))))

    by = {(r["method"], r["beds"], r["seed"]): r for r in rows}
    summary = []
    for m in methods:
        short = [by[(m, "real", s)] for s in seeds]
        unl = [by[(m, args.variant, s)] for s in seeds]
        d = [a["total"] - b["total"] for a, b in zip(short, unl)]
        dm, dh = mean_ci(d)
        summary.append({
            "method": m,
            "mean_real": statistics.fmean(r["total"] for r in short),
            "mean_variant": statistics.fmean(r["total"] for r in unl),
            "diff": dm, "ci_low": dm - dh, "ci_high": dm + dh,
            "days_real_worse": sum(x > 1e-9 for x in d),
            "blocked_min_real": statistics.fmean(r["blocked_min"] for r in short),
            "blocked_min_variant": statistics.fmean(r["blocked_min"] for r in unl),
            "blocked_cases_real": statistics.fmean(r["blocked_cases"] for r in short),
            **{f"{k}_added": statistics.fmean(a[k] - b[k] for a, b in zip(short, unl))
               for k in ("wait", "delay", "overtime", "disruption", "unserved")},
        })

    rank_s = [s["method"] for s in sorted(summary, key=lambda s: s["mean_real"])]
    rank_u = [s["method"] for s in sorted(summary, key=lambda s: s["mean_variant"])]
    for s in summary:
        s["rank_real"] = rank_s.index(s["method"]) + 1
        s["rank_variant"] = rank_u.index(s["method"]) + 1

    v = args.variant
    print(f"\n{len(seeds)} days; diff = real - {v} on the same day "
          f"(positive = real beds cost more)")
    print(f"{'method':<28}{'real':>9}{v:>11}{'diff':>9}{'95% CI':>20}"
          f"{'blocked min/day':>18}{'rank':>8}")
    for s in sorted(summary, key=lambda s: s["mean_real"]):
        ci = f"[{s['ci_low']:+.1f}, {s['ci_high']:+.1f}]"
        blocked = f"{s['blocked_min_real']:.0f} -> {s['blocked_min_variant']:.0f}"
        print(f"{s['method']:<28}{s['mean_real']:>9.1f}{s['mean_variant']:>11.1f}"
              f"{s['diff']:>+9.1f}{ci:>20}{blocked:>18}"
              f"{s['rank_real']:>4} ->{s['rank_variant']}")
    print(f"\nRanking " + ("unchanged" if rank_s == rank_u else "CHANGES") +
          f" with {v} beds.")

    folder = save(rows, summary, [], args.out, meta={
        "task": "4.8", "variant": args.variant, "config": str(real),
        "variant_config": str(other), "seeds": [seeds[0], seeds[-1]],
        "methods": methods, "not_run": skipped})
    target = folder.with_name(folder.name.replace("eval_", f"4.8_{args.variant}_"))
    folder.rename(target)
    print(f"Saved to {target}")


if __name__ == "__main__":
    main()