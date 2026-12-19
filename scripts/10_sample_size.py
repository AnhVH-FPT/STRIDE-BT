#!/usr/bin/env python3
"""
10_sample_size.py - how many calibration patients are needed? (main result)

Simulation as in 09_simulate_validity.py, with 187 to 1,600 calibration patients (core: src/evaluation/planning.py).
This is a PLANNING estimate and not a validation: sizes above 187 are drawn with replacement from 233 patients, of whom only a few are classified wrongly.
  part main        3 populations x 7 sizes x 2 batch sizes (100, 400) x 2,200 repetitions
  part bootstrap   200 bootstrap samples of the patient groups; shows how uncertain the answer is
Answer = smallest size with at least 50 % automation and a worst-regime violation rate of at most 0.10.

Input:   outputs/scores/  (03_score_slices.py)
Output:  outputs/results/sample_size.csv, sample_size_bootstrap.csv, sample_size.json,
         sample_size_runs.parquet (every repetition; read by 19_sample_size_details.py)
Usage:   python scripts/10_sample_size.py [--parts main bootstrap] [--repetitions 2200] [--bootstrap 200] [--jobs 4]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.evaluation.patients import patient_table  # noqa: E402
from src.evaluation.planning import CELLS, KEY, SIZES, answer, one, one_bootstrap, text  # noqa: E402
from src.evaluation.resampling import WRONG_WEIGHT, Population  # noqa: E402
from src.paths import RESULTS  # noqa: E402
from src.utils.blocks import clear_blocks, run_blocks  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", choices=["main", "bootstrap"], default=["main", "bootstrap"])
    ap.add_argument("--repetitions", type=int, default=2200)
    ap.add_argument("--bootstrap", type=int, default=200, help="number of bootstrap samples")
    ap.add_argument("--jobs", type=int, default=4, help="parallel processes")
    a = ap.parse_args()
    table = patient_table()
    if "main" in a.parts:
        R = run_blocks("sample_size", len(CELLS) * a.repetitions, one, (a.repetitions, table), block=1100, jobs=a.jobs)
        R.to_parquet(RESULTS / "sample_size_runs.parquet", index=False)
        T = R.groupby(KEY).agg(automation=("automation", "mean"), violation=("violation", "mean"))
        T["worst_violation"] = R.groupby([*KEY, "regime"]).violation.mean().groupby(KEY).max()
        T.reset_index().to_csv(RESULTS / "sample_size.csv", index=False)
    if "bootstrap" in a.parts:
        run_blocks(f"sample_size_bootstrap_{a.repetitions}", a.bootstrap, one_bootstrap, (a.repetitions, table), block=a.jobs, jobs=a.jobs).to_csv(
            RESULTS / "sample_size_bootstrap.csv", index=False)
    clear_blocks("sample_size", f"sample_size_bootstrap_{a.repetitions}")

    res = {"error_of_population": {p: Population(table, w).error() for p, w in WRONG_WEIGHT.items()}}
    if (RESULTS / "sample_size.csv").exists():
        T = pd.read_csv(RESULTS / "sample_size.csv")
        res["patients_needed"] = {" | ".join(map(str, k)): text(answer(g)) for k, g in T.groupby(["population", "alpha", "batch", "rule"])}
        q = T[(T.population == "observed") & (T.alpha == 0.02) & (T.batch == 100)]
        print("\nAutomation, observed population, alpha = 0.02, batches of 100")
        print(q.pivot(index="rule", columns="n_cal", values="automation").round(3).to_string())
        print("\nWorst-regime violation rate (valid: at most 0.10)")
        print(q.pivot(index="rule", columns="n_cal", values="worst_violation").round(3).to_string())
        print(f"\nPatients needed (exact): {res['patients_needed']['observed | 0.02 | 100 | exact']}")
    if (RESULTS / "sample_size_bootstrap.csv").exists():
        B = pd.read_csv(RESULTS / "sample_size_bootstrap.csv")
        e = np.sort([answer(g) for _, g in B.groupby("bootstrap")])
        lo, hi = int(np.floor(0.025 * len(e))), int(np.ceil(0.975 * len(e))) - 1
        res["bootstrap"] = {"patients_needed_ci95": [text(e[lo]), text(e[hi])],
                            "automation": {str(n): [float(g.automation.quantile(x)) for x in (0.025, 0.975)] for n, g in B.groupby("n_cal")}}
        print(f"95 % bootstrap interval: {res['bootstrap']['patients_needed_ci95'][0]} to {res['bootstrap']['patients_needed_ci95'][1]}")
    (RESULTS / "sample_size.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
