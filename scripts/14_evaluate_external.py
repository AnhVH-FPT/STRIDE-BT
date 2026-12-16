#!/usr/bin/env python3
"""
14_evaluate_external.py - the trained networks and the decision rule on three external cohorts (no training).

Every cohort has one tumor type and comes from other scanners, so label shift and acquisition shift occur together. The
certificate does not cover acquisition shift: this script shows how far flag and batch gate protect in that case.
  cohort    all patients of one cohort are the batch
  mixture   batches of 100 patients from the three cohorts, 21 different class shares

Input:   data/raw/external/ (13_download_external.py), outputs/runs/patient/, outputs/scores/ (02, 03)
Output:  data/processed/external_256.npz, outputs/scores/external_patients.parquet,
         outputs/results/external_accuracy.csv, outputs/results/external_rules.csv
Usage:   python scripts/14_evaluate_external.py [--jobs 4]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.certificate.stride import flag_threshold, gate_fires, thresholds  # noqa: E402
from src.config import ALPHAS, BATCH, CLASSES, FOLDS, N_RESAMPLES, SEEDS  # noqa: E402
from src.data.external import COHORTS, prepare  # noqa: E402
from src.evaluation.patients import build, log_probs, patient_table, run_density, temperatures  # noqa: E402
from src.evaluation.rules import divide, record, summarize  # noqa: E402
from src.evaluation.shifts import PRIORS, sample_batch  # noqa: E402
from src.paths import EXTERNAL_INDEX, EXTERNAL_SLICES, RESULTS, SCORES, run_dir  # noqa: E402
from src.training.model import load_model, predict  # noqa: E402
from src.utils.blocks import clear_blocks, run_blocks  # noqa: E402
from src.utils.progress import Progress  # noqa: E402


def predict_patients():
    """Mean over all 25 networks: none of them has seen these patients."""
    index, image = pd.read_csv(EXTERNAL_INDEX, dtype={"pid": str}), torch.from_numpy(np.load(EXTERNAL_SLICES)["image"])
    temp, members, dens, bar = temperatures(), [], [], Progress(len(FOLDS) * len(SEEDS))
    for k in FOLDS:
        for s in SEEDS:
            lg, ft = predict(load_model(run_dir("patient", k, s) / "model.pt"), image)
            members.append(log_probs(lg, temp[(k, s)]))
            dens.append(run_density("patient", k, s)(ft.astype(np.float64)))
            bar.step(f"fold {k} seed {s}")
    return build(index[["pid", "cohort", "label"]], members, dens)


def one(r, figshare, ext):
    _, cal, _, limit, rate = divide(figshare, r)
    flag, rows = ext.density.values < limit, []
    jobs = [("cohort", c, None, np.flatnonzero(ext.cohort == c)) for c in COHORTS]
    jobs += [("mixture", "all", pi, sample_batch(ext.label, pi, BATCH, np.random.default_rng([r, j]))) for j, pi in enumerate(PRIORS)]
    for scenario, target, pi, i in jobs:
        batch = ext.iloc[i].reset_index(drop=True)
        tau, gate = thresholds(cal, batch, ALPHAS, ("exact", "unweighted")), gate_fires(int(flag[i].sum()), len(i), rate)
        X, f = (batch, flag[i]) if pi is None else (ext, flag)
        for a in ALPHAS:
            for rule in ("exact", "unweighted"):
                base, acc = {"resample": r, "scenario": scenario, "target": target}, X.conf.values >= tau[a][rule]
                for name, m in ((rule, acc), (f"{rule} + flag", acc & ~f), (f"{rule} + flag + gate", acc & ~f & (not gate))):
                    rows.append(record(base, X, m, pi, a, name, gate))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4, help="parallel processes")
    a = ap.parse_args()
    if not EXTERNAL_SLICES.exists():
        prepare()
    f = SCORES / "external_patients.parquet"
    if not f.exists():
        predict_patients().to_parquet(f, index=False)
    ext, figshare = pd.read_parquet(f), patient_table()
    limit = flag_threshold(figshare)
    T = pd.DataFrame([{"cohort": c, "tumor": CLASSES[y], "patients": len(g), "patient accuracy": 1 - g.wrong.mean(),
                       "share of unusual patients": (g.density < limit).mean()} for c, y in COHORTS.items() for g in [ext[ext.cohort == c]]])
    T.round(4).to_csv(RESULTS / "external_accuracy.csv", index=False)
    print(T.round(3).to_string(index=False))
    R = run_blocks("external", N_RESAMPLES, one, (figshare, ext), block=10, jobs=a.jobs)
    S = summarize(R, ["scenario", "target", "alpha", "rule"])
    S.round(4).to_csv(RESULTS / "external_rules.csv", index=False)
    clear_blocks("external")
    print(S[S.alpha == 0.05][["scenario", "target", "rule", "violation", "risk", "automation", "gate"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
