#!/usr/bin/env python3
"""
04_decide_batch.py - ACCEPT / DEFER / FLAG for every patient of a batch.

With your own classifier: give two CSV files with one row per patient (outputs/demo/*.csv from 00_demo.py are examples).
  --calibration   columns pid, label (0, 1, 2), p0, p1, p2, density; patients the classifier was not trained on
  --batch         the same columns without label
Without files: uses the Figshare patients of 03_score_slices.py. 80 % of the patient groups calibrate, and the batch
holds 100 of the other patients (drawn with replacement) with 60 / 20 / 20 % meningioma / glioma / pituitary tumor.

Output:  a CSV file with one decision and reason per patient (--out), and a summary on the screen.
Usage:   python scripts/04_decide_batch.py --calibration cal.csv --batch new.csv --alpha 0.05
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.certificate.stride import P, decide  # noqa: E402
from src.paths import RESULTS  # noqa: E402


def read(path, columns):
    d = pd.read_csv(path, dtype={"pid": str})
    missing = [c for c in columns if c not in d]
    if missing:
        sys.exit(f"{path}: missing column(s) {', '.join(missing)}")
    if d[columns].isna().any().any() or not np.allclose(d[P].sum(1), 1, atol=1e-3):
        sys.exit(f"{path}: empty values, or p0 + p1 + p2 is not 1")
    return d


def study_batch():
    from src.evaluation.patients import patient_table
    from src.evaluation.rules import divide
    from src.evaluation.shifts import sample_batch
    _, cal, rest, _, _ = divide(patient_table(), 0)
    i = sample_batch(rest.label, [0.6, 0.2, 0.2], 100, np.random.default_rng(0))
    return cal, rest.iloc[i].reset_index(drop=True), rest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration", type=Path)
    ap.add_argument("--batch", type=Path)
    ap.add_argument("--alpha", type=float, default=0.05, help="allowed share of patients that are accepted and wrong")
    ap.add_argument("--out", type=Path, default=RESULTS / "decisions.csv")
    a = ap.parse_args()
    if (a.calibration is None) != (a.batch is None):
        ap.error("give both --calibration and --batch, or neither")
    if not 0 < a.alpha < 1:
        ap.error("--alpha must be between 0 and 1, for example 0.05")
    if a.batch:
        cal, batch, rest = read(a.calibration, ["pid", "label", *P, "density"]), read(a.batch, ["pid", *P, "density"]), None
        if not set(cal.label) <= {0, 1, 2}:
            sys.exit(f"{a.calibration}: label must be 0, 1 or 2")
    else:
        cal, batch, rest = study_batch()
    out, info = decide(cal, batch, a.alpha, rest)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out[["pid", *P, "density", "pred", "conf", "decision", "reason"]].to_csv(a.out, index=False)
    print(json.dumps(info, indent=1))
    if not np.isfinite(info["tau_hat"]):
        print(f"No threshold can be certified at alpha = {a.alpha}: every patient is deferred. Use more calibration patients "
              "or a larger alpha (see 10_sample_size.py).")
    print(f"Decisions: {a.out}")


if __name__ == "__main__":
    main()
