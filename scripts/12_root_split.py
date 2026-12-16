#!/usr/bin/env python3
"""
12_root_split.py - do the conclusions change when related patient IDs are kept in one fold? (sensitivity analysis)

Some patient IDs differ only in their last letter and hold almost identical slices; in the official folds some of them
are in both training and test. Here both splits are compared with the same three seeds.

Input:   outputs/runs/root/ (02_train.py --split root --seeds 0 1 2), outputs/scores/ (03_score_slices.py)
Output:  outputs/results/root_split.csv
Usage:   python scripts/12_root_split.py [--jobs 4]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scipy.stats import binomtest  # noqa: E402

from src.config import N_RESAMPLES  # noqa: E402
from src.evaluation.patients import patient_table, root_split_table  # noqa: E402
from src.evaluation.rules import clean_and_label_shift, summarize  # noqa: E402
from src.paths import RESULTS  # noqa: E402
from src.utils.blocks import clear_blocks, run_blocks  # noqa: E402


def one(r, tables):
    return [x for name, t in tables.items() for x in clean_and_label_shift(t, r, ("exact", "unweighted"), {"folds": name})]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4, help="parallel processes")
    a = ap.parse_args()
    seeds = (0, 1, 2)
    tables = {"official": patient_table(seeds), "grouped": root_split_table(seeds).sort_values("pid").reset_index(drop=True)}
    x, y = (t.set_index("pid").wrong.sort_index() for t in tables.values())
    only_official, only_grouped = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
    print(f"patient accuracy: official folds {100 * (1 - x.mean()):.2f} %, grouped folds {100 * (1 - y.mean()):.2f} %")
    if only_official + only_grouped:
        p = binomtest(only_grouped, only_official + only_grouped).pvalue
        print(f"wrong only with official folds: {only_official}, only with grouped folds: {only_grouped} (exact McNemar p = {p:.3f})")
    R = run_blocks("root_split", N_RESAMPLES, one, (tables,), block=20, jobs=a.jobs)
    T = summarize(R, ["folds", "scenario", "alpha", "rule"])
    T.round(4).to_csv(RESULTS / "root_split.csv", index=False)
    clear_blocks("root_split")
    print(T[["folds", "scenario", "alpha", "rule", "violation", "automation"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
