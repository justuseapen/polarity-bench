"""Analysis: results.jsonl -> per-(model,family) positive/negative gap."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


def compute_gaps(results_path: str | Path) -> dict[tuple[str, str], dict]:
    """Return {(model, family): {positive_rate, negative_rate, gap, n_*}}.

    Only status == "ok" rows count toward rates; others are tallied as excluded.
    """
    agg = defaultdict(lambda: {"pos_pass": 0, "pos_n": 0, "neg_pass": 0,
                               "neg_n": 0, "excluded": 0})
    for line in Path(results_path).read_text().strip().splitlines():
        r = json.loads(line)
        key = (r["model"], r["family"])
        if r["status"] != "ok":
            agg[key]["excluded"] += 1
            continue
        if r["polarity"] == "positive":
            agg[key]["pos_n"] += 1
            agg[key]["pos_pass"] += int(r["passed"])
        else:
            agg[key]["neg_n"] += 1
            agg[key]["neg_pass"] += int(r["passed"])

    out = {}
    for key, a in agg.items():
        pos_rate = a["pos_pass"] / a["pos_n"] if a["pos_n"] else 0.0
        neg_rate = a["neg_pass"] / a["neg_n"] if a["neg_n"] else 0.0
        out[key] = {
            "positive_rate": pos_rate,
            "negative_rate": neg_rate,
            "gap": pos_rate - neg_rate,
            "n_positive": a["pos_n"],
            "n_negative": a["neg_n"],
            "n_excluded": a["excluded"],
        }
    return out


def print_table(gaps: dict[tuple[str, str], dict]) -> None:
    print(f"{'model':<28}{'family':<16}{'pos':>6}{'neg':>6}{'gap':>7}{'excl':>6}")
    for (model, family), c in sorted(gaps.items()):
        print(f"{model:<28}{family:<16}{c['positive_rate']:>6.2f}"
              f"{c['negative_rate']:>6.2f}{c['gap']:>7.2f}{c['n_excluded']:>6}")


def save_chart(gaps: dict[tuple[str, str], dict], path: str = "data/gap_chart.png") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = sorted(gaps.keys())
    labels = [f"{m.split('-')[1] if '-' in m else m}\n{f}" for m, f in keys]
    gaps_vals = [gaps[k]["gap"] for k in keys]
    fig, ax = plt.subplots(figsize=(max(8, len(keys) * 0.6), 4))
    ax.bar(range(len(keys)), gaps_vals)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_ylabel("positive_rate - negative_rate")
    ax.set_title("Constraint polarity gap (higher = worse at negation)")
    ax.axhline(0, color="black", linewidth=0.5)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)


def save_pass_rate_chart(gaps: dict[tuple[str, str], dict],
                         path: str = "data/pass_rate_chart.png") -> None:
    """Absolute positive vs negative pass rates (grouped bars).

    Tells the story a flat gap chart cannot: both polarities sit at the ceiling,
    so the zero gap reflects shared success, not shared failure.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = sorted(gaps.keys())
    labels = [f"{m.split('-')[1] if '-' in m else m}\n{f}" for m, f in keys]
    pos = [gaps[k]["positive_rate"] for k in keys]
    neg = [gaps[k]["negative_rate"] for k in keys]
    x = range(len(keys))
    w = 0.4
    fig, ax = plt.subplots(figsize=(max(8, len(keys) * 0.6), 4))
    ax.bar([i - w / 2 for i in x], pos, width=w, label="positive")
    ax.bar([i + w / 2 for i in x], neg, width=w, label="negated")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_ylabel("pass rate")
    ax.set_ylim(0, 1.05)
    ax.set_title("Constraint adherence: positive vs negated (both at ceiling)")
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)


def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="data/results.jsonl")
    p.add_argument("--chart", default="data/gap_chart.png")
    p.add_argument("--pass-rate-chart", default="data/pass_rate_chart.png")
    args = p.parse_args()
    gaps = compute_gaps(args.results)
    print_table(gaps)
    save_chart(gaps, args.chart)
    save_pass_rate_chart(gaps, args.pass_rate_chart)
    print(f"\ncharts saved to {args.chart} and {args.pass_rate_chart}")


if __name__ == "__main__":
    main()
