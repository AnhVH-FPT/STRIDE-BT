#!/usr/bin/env python3
"""
06_calibration_unit.py - should patients or slices be the unit of calibration?

A threshold certified on slices treats the slices of one patient as independent, which they are not. Both thresholds are
used here to accept PATIENTS, for 1,000 random halves of the patients and three single networks (no label shift).
"violation" is the share of halves in which more than alpha of the test patients are accepted and wrong. The certificate
limits the TRUE risk (violation at most 0.10); here the risk is measured on only about 115 test patients, so the observed
rate also contains sampling noise. 09_simulate_validity.py checks the guarantee against the true risk.

Input:   outputs/scores/  (03_score_slices.py)
Output:  outputs/results/calibration_unit.csv
Usage:   python scripts/06_calibration_unit.py [--jobs 4]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src.certificate.risk_test import certify  # noqa: E402
from src.config import DELTA  # noqa: E402
from src.evaluation.patients import slice_scores  # noqa: E402
from src.evaluation.rules import calibration_mask  # noqa: E402
from src.paths import RESULTS  # noqa: E402
from src.utils.blocks import clear_blocks, run_blocks  # noqa: E402

SEEDS, N_SPLITS, ALPHAS = (0, 1, 2), 1000, (0.01, 0.02, 0.05, 0.10)
TS = ["p_ts0", "p_ts1", "p_ts2"]


def tables(seed):
    """Slices, and patients with the mean slice probability."""
    s = slice_scores(seed)
    s["conf"], s["wrong"] = s[TS].max(axis=1), (s[TS].values.argmax(1) != s.label.values).astype(int)
    p = s.groupby("pid", sort=True).agg({**{c: "mean" for c in TS}, "label": "first", "fold": "first", "pid_root": "first"}).reset_index()
    p["conf"], p["wrong"] = p[TS].max(axis=1), (p[TS].values.argmax(1) != p.label.values).astype(int)
    return s, p


def threshold(units, alpha):
    grid = np.append(np.unique(np.quantile(units.conf.values, np.linspace(0, 1, 200))), np.inf)
    return certify(units.conf.values, units.wrong.values, alpha, DELTA, grid)


def one(i, data):
    seed, r = SEEDS[i // N_SPLITS], i % N_SPLITS
    s, p = data[seed]
    cal = calibration_mask(p, np.random.default_rng([20261212, seed, r]), 0.5)
    c, t = p[cal], p[~cal]
    rows = []
    for a in ALPHAS:
        for unit, u in (("patients", c), ("slices", s[s.pid.isin(c.pid)]), ("none (accept everybody)", None)):
            accept = t.conf.values >= (threshold(u, a) if u is not None else 0.0)
            risk = float((accept & (t.wrong.values == 1)).mean())
            rows.append({"calibrated on": unit, "alpha": a, "violation": risk > a, "mean risk": risk, "automation": float(accept.mean())})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4, help="parallel processes")
    a = ap.parse_args()
    R = run_blocks("calibration_unit", len(SEEDS) * N_SPLITS, one, ({s: tables(s) for s in SEEDS},), block=200, jobs=a.jobs)
    T = R.groupby(["calibrated on", "alpha"]).mean().reset_index()
    T.round(4).to_csv(RESULTS / "calibration_unit.csv", index=False)
    clear_blocks("calibration_unit")
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
