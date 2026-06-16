"""Phase 2 analysis: gap(N) curve per model + headline chart."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


def compute_gap_curve(results_path: str | Path) -> dict[tuple[str, int], dict]:
    """Return {(model, n): {positive_rate, negative_rate, gap, n_positive, n_negative}}."""
    agg = defaultdict(lambda: {"pos_pass": 0, "pos_n": 0, "neg_pass": 0, "neg_n": 0})
    for line in Path(results_path).read_text().strip().splitlines():
        r = json.loads(line)
        if r.get("status") != "ok":
            continue
        key = (r["model"], r["n"])
        if r["polarity_set"] == "positive":
            agg[key]["pos_n"] += 1
            agg[key]["pos_pass"] += int(r["passed"])
        else:
            agg[key]["neg_n"] += 1
            agg[key]["neg_pass"] += int(r["passed"])
    out = {}
    for key, a in agg.items():
        pos = a["pos_pass"] / a["pos_n"] if a["pos_n"] else 0.0
        neg = a["neg_pass"] / a["neg_n"] if a["neg_n"] else 0.0
        out[key] = {"positive_rate": pos, "negative_rate": neg, "gap": pos - neg,
                    "n_positive": a["pos_n"], "n_negative": a["neg_n"]}
    return out


def print_curve(curve: dict[tuple[str, int], dict]) -> None:
    print(f"{'model':<28}{'N':>3}{'pos':>6}{'neg':>6}{'gap':>7}")
    for (model, n), c in sorted(curve.items()):
        print(f"{model:<28}{n:>3}{c['positive_rate']:>6.2f}"
              f"{c['negative_rate']:>6.2f}{c['gap']:>7.2f}")


def save_curve_chart(curve: dict[tuple[str, int], dict],
                     path: str = "data/ladder_chart.png") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = sorted({m for (m, _) in curve})
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in models:
        ns = sorted(n for (mm, n) in curve if mm == m)
        gaps = [curve[(m, n)]["gap"] for n in ns]
        label = m.split("-")[1] if "-" in m else m
        ax.plot(ns, gaps, marker="o", label=label)
    ax.set_xlabel("N (number of stacked constraints)")
    ax.set_ylabel("positive_rate - negative_rate")
    ax.set_title("Compositional negation gap vs constraint count")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)


def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="data/ladder_results.jsonl")
    p.add_argument("--chart", default="data/ladder_chart.png")
    args = p.parse_args()
    curve = compute_gap_curve(args.results)
    print_curve(curve)
    save_curve_chart(curve, args.chart)
    print(f"\nchart saved to {args.chart}")


if __name__ == "__main__":
    main()
