#!/usr/bin/env python3
"""
03_score_slices.py - calibrated probabilities and density of every test slice (patient split, all seeds).

Per fold and seed: the temperature is fitted on the cal slices and the density model on the train slices, so nothing is
fitted on the patients that are scored. MC-Dropout probabilities are kept for the comparison in 08_compare_rules.py.

Input:   outputs/runs/patient/   (02_train.py --split patient)
Output:  outputs/scores/slice_scores_seed<s>.parquet, outputs/results/patients.csv (one row per patient)
Usage:   python scripts/03_score_slices.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import FOLDS, RECIPE, SEEDS  # noqa: E402
from src.data.splits import load_split  # noqa: E402
from src.evaluation.patients import fit_temperature, load_run, patient_table, run_density, softmax  # noqa: E402
from src.paths import RESULTS, SCORES  # noqa: E402
from src.utils.progress import Progress  # noqa: E402

DROPOUT_PASSES = 30


def mc_dropout(features, w, b, rng):
    """Mean softmax over random dropout masks on the features (the only dropout layer of the network)."""
    p, total = RECIPE["dropout"], 0
    for _ in range(DROPOUT_PASSES):
        keep = (rng.random(features.shape) >= p) / (1 - p)
        total = total + softmax((features * keep) @ w.T + b)
    return total / DROPOUT_PASSES


def main():
    SCORES.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    meta = load_split("patient")
    bar = Progress(len(SEEDS) * len(FOLDS))
    for s in SEEDS:
        rows = []
        for k in FOLDS:
            z, role = load_run("patient", k, s), meta[f"role_f{k}"].values
            cal, test, both = role == "cal", role == "test", np.isin(role, ["cal", "test"])
            T = fit_temperature(z["logits"][cal].astype(float), meta.label.values[cal])
            mcd = mc_dropout(z["features"][both].astype(float), z["fc_w"], z["fc_b"], np.random.default_rng([20261212, s, k]))
            d = meta.loc[test, ["slice_id", "pid", "pid_root", "label", "fold"]].copy()
            d["T"] = T
            d[[f"p_ts{c}" for c in range(3)]] = softmax(z["logits"][test].astype(float) / T)
            d[[f"p_mcd{c}" for c in range(3)]] = mcd[test[both]]
            d["density"] = run_density("patient", k, s)(z["features"][test].astype(np.float64))
            rows.append(d)
            bar.step(f"fold {k} seed {s}: temperature {T:.2f}")
        pd.concat(rows).to_parquet(SCORES / f"slice_scores_seed{s}.parquet", index=False)
    t = patient_table()
    t.to_csv(RESULTS / "patients.csv", index=False)
    print(f"{len(t)} patients, {t.wrong.sum()} with a wrong label: patient accuracy {100 * (1 - t.wrong.mean()):.2f} %")


if __name__ == "__main__":
    main()
