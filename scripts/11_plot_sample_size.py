#!/usr/bin/env python3
"""
11_plot_sample_size.py - figure of the sample-size study.

  (a) automation and (b) worst-regime violation rate at a 2 % target; band in (a): 95 % bootstrap interval
  (c) the proposed rule in an easier and a harder population     (d) the proposed rule at targets of 2, 3 and 5 %
Input:   outputs/results/sample_size.csv and sample_size.json  (10_sample_size.py, both parts)
Output:  outputs/figures/sample_size.png and .pdf
Usage:   python scripts/11_plot_sample_size.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.paths import FIGURES, RESULTS  # noqa: E402

BLUE, RED, GREEN, BLACK = "#0072B2", "#D55E00", "#009E73", "#000000"     # color-blind-safe (Okabe-Ito)
RULES = {"exact": ("Exact bound (proposed)", RED, "o", "-"), "interval": ("Weight intervals", BLUE, "s", "--"),
         "em": ("EM weights, no guarantee", GREEN, "^", "-."), "unweighted": ("Unweighted", BLACK, "D", ":")}


def main():
    if not (RESULTS / "sample_size.json").exists():
        sys.exit("Run scripts/10_sample_size.py first")
    T, J = pd.read_csv(RESULTS / "sample_size.csv"), json.loads((RESULTS / "sample_size.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8.5, "legend.fontsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    sizes = sorted(T.n_cal.unique())
    fig, ax = plt.subplots(2, 2, figsize=(6.75, 5.4))

    def draw(x, population, alpha, rule, column, label, color, marker, line):
        q = T[(T.population == population) & (T.alpha == alpha) & (T.batch == 100) & (T.rule == rule)].sort_values("n_cal")
        x.plot(q.n_cal, q[column], color=color, marker=marker, ls=line, ms=4.2, lw=1.3, label=label)

    for rule, style in RULES.items():
        draw(ax[0, 0], "observed", 0.02, rule, "automation", *style)
        draw(ax[0, 1], "observed", 0.02, rule, "worst_violation", *style)
    if "bootstrap" in J:
        band = J["bootstrap"]["automation"]
        ax[0, 0].fill_between(sizes, *[[band[str(n)][i] for n in sizes] for i in (0, 1)], color=RED, alpha=0.15, lw=0)
    ax[0, 1].axhline(0.1, ls=(0, (1, 1)), lw=0.9, color="0.4")
    ax[0, 1].text(sizes[-1], 0.115, "nominal 0.10", ha="right", fontsize=8)
    for population, style in (("easier", (BLUE, "s", "--")), ("observed", (RED, "o", "-")), ("harder", (BLACK, "D", ":"))):
        draw(ax[1, 0], population, 0.02, "exact", "automation", f"{population.capitalize()} ({100 * J['error_of_population'][population]:.1f}% error)", *style)
    for alpha, style in ((0.05, (BLUE, "s", "--")), (0.03, (GREEN, "^", "-.")), (0.02, (RED, "o", "-"))):
        draw(ax[1, 1], "observed", alpha, "exact", "automation", f"Target {100 * alpha:.0f}%", *style)
    for k, (x, name) in enumerate(zip(ax.ravel(), ("Automation", "Worst-regime violation rate", "Automation", "Automation"))):
        x.set_xscale("log")
        x.set_xticks(sizes, [str(n) for n in sizes], rotation=45)
        x.minorticks_off()
        x.set(ylim=(-0.02, 1.04), xlabel="Calibration patients", ylabel=name)
        x.set_title(f"({'abcd'[k]})", loc="left", fontsize=9)
    for x, loc in ((ax[0, 1], "upper left"), (ax[1, 0], "upper left"), (ax[1, 1], "lower right")):
        x.legend(frameon=False, loc=loc)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"sample_size.{ext}", dpi=300, bbox_inches="tight")
    print(f"Figure: {FIGURES / 'sample_size.png'}")


if __name__ == "__main__":
    main()
