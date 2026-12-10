#Q-learning vs SARSA vs SA/GA vs baselines, all on the SAME test days
# Every method runs on identical seeded days (same patients, same durations)
# Each one is compared to the reference day by day

from __future__ import annotations

import argparse
import math
import os
import statistics
from pathlib import Path

from surgiflow.evaluation.harness import evaluate, load_config, save, summarize
from surgiflow.evaluation.methods import METHODS, available

ROOT = Path(__file__).resolve().parents[1]

# group -> method names. Transfers off by default (D25's main result).
GROUPS = {
    "baseline": ["fifo+nearest", "urgency+nearest", "fifo+capacity", "urgency+capacity"],
    "search":   ["sa+urgency+capacity"],
    "rl":       ["tab-nearest-q+urgency", "tab-nearest-sarsa+urgency",
                 "tab-ranked-q+urgency", "tab-ranked-sarsa+urgency"],
}
GROUPS_TRANSFERS = {
    "baseline": ["urgency+nearest+transfer", "urgency+capacity+transfer"],
    "search":   ["sa+urgency+capacity", "replan+capacity+transfer"],
    "rl":       ["tab-nearest-q+urgency+transfer", "tab-nearest-sarsa+urgency+transfer",
                 "tab-ranked-q+urgency+transfer", "tab-ranked-sarsa+urgency+transfer",
                 "rl-q+urgency+transfer", "rl-sarsa+urgency+transfer"],
}


def pick_methods(groups, cfg):
    """Registered and runnable on this config; GA added if it exists."""
    groups = {g: list(names) for g, names in groups.items()}
    groups["search"] += sorted(m for m in METHODS if m.startswith("ga"))
    chosen, missing = {}, []
    for g, names in groups.items():
        for n in names:
            if n in METHODS and available(METHODS[n], cfg):
                chosen[n] = g
            else:
                missing.append(n)
    return chosen, missing


def paired(rows, reference, group_of):
    """Each method minus the reference on the same day."""
    ref = {r["seed"]: r["total"] for r in rows if r["method"] == reference}
    out = []
    for name in sorted({r["method"] for r in rows} - {reference}):
        d = [r["total"] - ref[r["seed"]] for r in rows if r["method"] == name]
        sd = statistics.stdev(d) if len(d) > 1 else 0.0
        half = 1.96 * sd / math.sqrt(len(d)) if d else 0.0
        m = statistics.fmean(d)
        out.append({
            "method": name, "group": group_of[name], "vs": reference, "days": len(d),
            "mean_diff": m, "ci_low": m - half, "ci_high": m + half,
            "wins": sum(x < -1e-9 for x in d), "losses": sum(x > 1e-9 for x in d),
            "ties": sum(abs(x) <= 1e-9 for x in d),
            "significant": (m + half < 0) or (m - half > 0),
        })
    return sorted(out, key=lambda r: r["mean_diff"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/boston.json"))
    ap.add_argument("--seeds", type=int, default=200, help="test days 0..N-1 (D22)")
    ap.add_argument("--transfers", action="store_true", help="compare the +transfer variants")
    ap.add_argument("--reference", default=None,
                    help="default: urgency+capacity (or +transfer with --transfers)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    groups = GROUPS_TRANSFERS if args.transfers else GROUPS
    reference = args.reference or ("urgency+capacity+transfer" if args.transfers
                                   else "urgency+capacity")
    group_of, missing = pick_methods(groups, cfg)
    if reference not in group_of:
        raise SystemExit(f"reference {reference} is not runnable on {args.config}")
    if missing:
        print(f"(not run, missing or not available on this config: {', '.join(missing)})\n")

    seeds = list(range(args.seeds))
    rows = evaluate([METHODS[n] for n in group_of], seeds, args.config, workers=args.workers)
    summary = summarize(rows)
    for s in summary:
        s["group"] = group_of[s["method"]]
    pairs = paired(rows, reference, group_of)

    print(f"{'method':<36}{'group':<10}{'mean':>9}{'±95%':>8}")
    for s in sorted(summary, key=lambda s: s["mean"]):
        print(f"{s['method']:<36}{s['group']:<10}{s['mean']:>9.1f}{s['ci95']:>8.1f}")
    print(f"\nPaired vs {reference} ({len(seeds)} days; negative = better):")
    print(f"{'method':<36}{'diff':>9}{'95% CI':>22}{'W/L/T':>14}")
    for p in pairs:
        ci = f"[{p['ci_low']:+.1f}, {p['ci_high']:+.1f}]"
        star = " *" if p["significant"] else ""
        print(f"{p['method']:<36}{p['mean_diff']:>+9.1f}{ci:>22}"
              f"{p['wins']:>5}/{p['losses']}/{p['ties']}{star}")
    print("* = 95% CI excludes 0")

    folder = save(rows, summary, pairs, args.out, meta={
        "task": "4.7", "config": args.config, "seeds": [seeds[0], seeds[-1]],
        "reference": reference, "transfers": args.transfers, "methods": group_of,
        "not_run": missing})
    target = folder.with_name(folder.name.replace("eval_", "4.7_"))
    folder.rename(target)
    (target / "comparison.csv").rename(target / "paired.csv")
    print(f"\nSaved to {target}")


if __name__ == "__main__":
    main()