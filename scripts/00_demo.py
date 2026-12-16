#!/usr/bin/env python3
"""
00_demo.py - STRIDE-BT on made-up patients. Needs no data, no GPU and no training; takes a few seconds.

Writes three small files that show the input and output format of scripts/04_decide_batch.py:
  outputs/demo/calibration.csv   800 patients with a known label
  outputs/demo/batch.csv         100 new patients without labels and with other class shares
  outputs/demo/decisions.csv     the decision for each new patient
Usage:  python scripts/00_demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.certificate.stride import P, decide  # noqa: E402
from src.config import CLASSES  # noqa: E402
from src.paths import OUTPUTS  # noqa: E402

ALPHA = 0.05


def make_patients(n, class_shares, rng, prefix):
    """A fictional classifier that is wrong in about 4 % of the patients, mostly with a low confidence."""
    y = rng.choice(3, n, p=class_shares)
    logits = rng.normal(0, 1.0, (n, 3))
    logits[np.arange(n), y] += rng.normal(4.5, 1.5, n)
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    return pd.DataFrame({"pid": [f"{prefix}{i:04d}" for i in range(n)], "label": y, **{c: p[:, j] for j, c in enumerate(P)},
                         "density": rng.normal(0, 1, n)})


def main():
    rng = np.random.default_rng(0)
    cal, batch = make_patients(800, [0.35, 0.38, 0.27], rng, "cal"), make_patients(100, [0.6, 0.2, 0.2], rng, "new")
    truth = batch.label.values
    out, info = decide(cal, batch.drop(columns="label"), ALPHA)
    d = OUTPUTS / "demo"
    d.mkdir(parents=True, exist_ok=True)
    cal.to_csv(d / "calibration.csv", index=False)
    batch.drop(columns="label").to_csv(d / "batch.csv", index=False)
    out.to_csv(d / "decisions.csv", index=False)

    print("First ten decisions:")
    print(out[["pid", "pred", "conf", "decision", "reason"]].head(10).round(3).to_string(index=False))
    print(f"\nTarget: at most {100 * ALPHA:.0f} % of the patients may be accepted and wrong.")
    print(f"Certified threshold of this batch: {info['tau_hat']:.3f}")
    print("Shares:  " + "   ".join(f"{k} {100 * v:.0f} %" for k, v in info["share"].items()))
    print("Class shares that fit the batch (no label was used):")
    for name, (lo, hi), true in zip(CLASSES, info["possible_class_shares"].values(), np.bincount(truth, minlength=3) / len(truth)):
        print(f"  {name:<11} {lo:.2f} to {hi:.2f}   (true share {true:.2f})")
    wrong = (out.decision == "ACCEPT").values & (out.pred.values != truth)
    print(f"Check with the hidden labels: {wrong.sum()} of {len(out)} patients are accepted and wrong.")
    print(f"\nFiles: {d}")


if __name__ == "__main__":
    main()
