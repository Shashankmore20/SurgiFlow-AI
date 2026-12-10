"""Final results tables and plots (task 5.2).

    # merge evaluate.py runs that used the same config and test days
    python scripts/make_results.py results/eval_A results/eval_B ...

    # or run every method itself (slow: the lookahead takes a few minutes)
    python scripts/make_results.py --run --config configs/boston.json --seeds 50

Writes, for config <cfg>:
    results/final/<cfg>_days.csv        every method on every day (merged)
    results/final/<cfg>_table.csv       mean cost and paired difference vs the reference
    results/final/<cfg>_table.md        the same table in markdown (pasted into docs/results.md)
    docs/images/<cfg>_vs_best_rule.png  paired difference with 95% CI, one dot per method
    docs/images/<cfg>_components.png    where each method gains or loses, by cost component

CIs use 1.96 x SE, like the harness. Each method is deterministic given the day, so the same (method, seed) from
two runs must agree; the script stops if they don't.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

REFERENCE = "urgency+capacity+transfer"

# name shown in tables/plots, group (rule / search / RL)
LABELS = {
    "fifo+nearest": ("FIFO + nearest", "rule"),
    "urgency+nearest": ("Urgency-first + nearest", "rule"),
    "urgency+nearest+transfer": ("Urgency-first + nearest + transfers", "rule"),
    "urgency+capacity": ("Urgency-first + capacity-aware", "rule"),
    "urgency+capacity+transfer": ("Urgency + capacity-aware + transfers (best rule)", "rule"),
    "sa+urgency+capacity": ("SA morning plan", "search"),
    "ga+urgency+capacity": ("GA morning plan", "search"),
    "replan+capacity+transfer": ("Replanning on disruption", "search"),
    "lookahead+urgency+transfer": ("Lookahead allocation", "search"),
    "tab-nearest-sarsa+urgency": ("Tabular RL, from nearest (A)", "RL"),
    "tab-ranked-sarsa+urgency+transfer": ("Tabular RL, from capacity-aware (B)", "RL"),
    "rl-q+urgency+transfer": ("Linear RL", "RL"),
}
GROUP_ORDER = ["rule", "search", "RL"]
# categorical slots 1-3 of the project palette (blue, orange, aqua)
GROUP_COLOR = {"rule": "#257de0", "search": "#f47230", "RL": "#00b894"}
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"

COMPONENTS = ["wait", "delay", "overtime", "disruption", "imbalance", "transfers", "unserved"]


def read_runs(folders):
    rows, config = {}, None
    for f in folders:
        meta = json.loads((Path(f) / "meta.json").read_text())
        cfg = Path(meta["config"]).stem
        if config not in (None, cfg):
            raise SystemExit(f"{f} used config {cfg}, others used {config}")
        config = cfg
        with open(Path(f) / "days.csv") as fh:
            for r in csv.DictReader(fh):
                if r["method"] not in LABELS:      # e.g. extra methods in a 5.1 folder
                    continue
                key = (r["method"], int(r["seed"]))
                r = {k: (v if k == "method" else float(v)) for k, v in r.items()}
                if key in rows and abs(rows[key]["total"] - r["total"]) > 1e-6:
                    raise SystemExit(f"{key} differs between runs: code changed between them?")
                rows[key] = r
    return list(rows.values()), config


def run_all(config_path, n):
    from surgiflow.evaluation.harness import evaluate, load_config
    from surgiflow.evaluation.methods import METHODS, available
    cfg = load_config(config_path)
    names = [m for m in LABELS if m in METHODS and available(METHODS[m], cfg)]
    rows = evaluate([METHODS[m] for m in names], list(range(n)), config_path,
                    workers=os.cpu_count() or 1)
    return rows, Path(config_path).stem


def weights(config):
    path = ROOT / "configs" / f"{config}.json"
    return json.loads(path.read_text())["objective"]["weights"]


def build_table(rows, reference):
    by = defaultdict(dict)
    for r in rows:
        by[r["method"]][int(r["seed"])] = r
    if reference not in by:
        raise SystemExit(f"reference {reference} is not in these runs")
    ref = by[reference]
    ref_mean = statistics.fmean(r["total"] for r in ref.values())
    out = []
    for m, days in by.items():
        seeds = sorted(set(days) & set(ref))
        diffs = [days[s]["total"] - ref[s]["total"] for s in seeds]
        mean = statistics.fmean(days[s]["total"] for s in seeds)
        d = statistics.fmean(diffs)
        half = 1.96 * statistics.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else 0.0
        label, group = LABELS.get(m, (m, "rule"))
        out.append({
            "method": m, "label": label, "group": group, "days": len(seeds), "mean": mean,
            "diff": d, "lo": d - half, "hi": d + half,
            "pct": 100 * d / ref_mean, "pct_lo": 100 * (d - half) / ref_mean,
            "pct_hi": 100 * (d + half) / ref_mean,
            "better_days": sum(x < -1e-9 for x in diffs), "worse_days": sum(x > 1e-9 for x in diffs),
        })
    out.sort(key=lambda r: (GROUP_ORDER.index(r["group"]), -r["mean"]))
    return out, ref_mean


def component_changes(rows, reference, w):
    """Mean weighted change per component vs the reference, same days."""
    by = defaultdict(dict)
    for r in rows:
        by[r["method"]][int(r["seed"])] = r
    ref = by[reference]
    out = {}
    for m, days in by.items():
        seeds = sorted(set(days) & set(ref))
        out[m] = {c: statistics.fmean(w.get(c, 0) * (days[s][c] - ref[s][c]) for s in seeds)
                  for c in COMPONENTS}
    return out


def write_table(table, ref_mean, config, out):
    out.mkdir(parents=True, exist_ok=True)
    keys = ["method", "label", "group", "days", "mean", "diff", "lo", "hi", "pct", "pct_lo",
            "pct_hi", "better_days", "worse_days"]
    with open(out / f"{config}_table.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows({k: r[k] for k in keys} for r in table)
    lines = ["| Method | Mean cost | vs best rule | 95% CI | days better / worse |",
             "|---|---:|---:|---|---:|"]
    for r in table:
        if r["method"] == REFERENCE:
            lines.append(f"| **{r['label']}** | **{r['mean']:.0f}** | — | — | — |")
        else:
            lines.append(f"| {r['label']} | {r['mean']:.0f} | {r['pct']:+.1f}% | "
                         f"[{r['pct_lo']:+.1f}, {r['pct_hi']:+.1f}] | "
                         f"{r['better_days']} / {r['worse_days']} |")
    (out / f"{config}_table.md").write_text("\n".join(lines) + "\n")
    return "\n".join(lines)


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_forest(table, config, path, n_days):
    rows = [r for r in table if r["method"] != REFERENCE and r["method"] != "fifo+nearest"]
    rows = rows[::-1]  # first row at the top
    fig, ax = plt.subplots(figsize=(7.2, 0.34 * len(rows) + 1.2), dpi=200)
    for i, r in enumerate(rows):
        c = GROUP_COLOR[r["group"]]
        ax.plot([r["pct_lo"], r["pct_hi"]], [i, i], color=c, linewidth=2, solid_capstyle="round")
        ax.scatter([r["pct"]], [i], s=46, color=c, edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(max(r["pct_hi"], r["pct"]) + 0.9, i, f"{r['pct']:+.1f}%", va="center",
                fontsize=7.5, color=TEXT)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks(range(len(rows)), [r["label"] for r in rows], fontsize=8, color=TEXT)
    ax.set_xlabel("Change in mean daily cost vs best rule (%), 95% CI; left is better",
                  fontsize=8, color=MUTED)
    style(ax)
    for g in GROUP_ORDER:
        ax.scatter([], [], color=GROUP_COLOR[g], s=30, label={"rule": "Rule", "search": "Search",
                                                              "RL": "Reinforcement learning"}[g])
    ax.legend(loc="lower right", fontsize=7.5, frameon=False, labelcolor=TEXT)
    ax.set_title(f"{config.capitalize()} network, {n_days} test days: change vs best rule",
                 fontsize=9, color=TEXT, loc="left")
    fig.text(0.01, 0.005, "Best rule = urgency-first + capacity-aware + transfers. FIFO + nearest (+152%) left off the scale.", fontsize=7, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_components(changes, config, path, n_days):
    methods = [m for m in LABELS if m in changes and m not in (REFERENCE, "fifo+nearest")]
    cols = ["wait", "delay", "overtime", "disruption", "transfers", "other"]
    data = []
    for m in methods:
        c = changes[m]
        data.append([c["wait"], c["delay"], c["overtime"], c["disruption"], c["transfers"],
                     c["imbalance"] + c["unserved"]])
    lim = max(abs(v) for row in data for v in row) or 1
    cmap = LinearSegmentedColormap.from_list("div", ["#1b64be", "#efefef", "#d6343a"])
    fig, ax = plt.subplots(figsize=(7.2, 0.34 * len(methods) + 1.3), dpi=200)
    ax.imshow(data, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    for i, row in enumerate(data):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(v) > 0.55 * lim else TEXT)
    ax.set_xticks(range(len(cols)), cols, fontsize=8, color=TEXT)
    ax.set_yticks(range(len(methods)), [LABELS[m][0] for m in methods], fontsize=8, color=TEXT)
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"{config.capitalize()}, {n_days} test days: mean change in each weighted cost "
                 "component vs best rule\n(blue = cheaper, red = dearer; other = imbalance + unserved)",
                 fontsize=9, color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", help="results/eval_* folders to merge")
    ap.add_argument("--run", action="store_true", help="run every method instead of merging")
    ap.add_argument("--config", default=str(ROOT / "configs/boston.json"))
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--reference", default=REFERENCE)
    args = ap.parse_args()

    if args.run:
        rows, config = run_all(args.config, args.seeds)
    elif args.runs:
        rows, config = read_runs(args.runs)
    else:
        raise SystemExit("give results/eval_* folders, or --run")

    out = ROOT / "results" / "final"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{config}_days.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(sorted(rows, key=lambda r: (r["method"], r["seed"])))

    table, ref_mean = build_table(rows, args.reference)
    n_days = max(r["days"] for r in table)
    print(write_table(table, ref_mean, config, out))

    images = ROOT / "docs" / "images"
    images.mkdir(parents=True, exist_ok=True)
    plot_forest(table, config, images / f"{config}_vs_best_rule.png", n_days)
    plot_components(component_changes(rows, args.reference, weights(config)), config,
                    images / f"{config}_components.png", n_days)
    print(f"\nSaved results/final/{config}_*.csv|md and docs/images/{config}_*.png")


if __name__ == "__main__":
    main()
