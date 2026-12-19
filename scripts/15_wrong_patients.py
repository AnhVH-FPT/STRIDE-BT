#!/usr/bin/env python3
"""
15_wrong_patients.py - which patients are classified wrongly, and how often the rule still accepts them.

100 random divisions without shift (80 % of the patient groups calibrate, the others form one batch). Every batch gets
the decision with flag and gate at a 5 % target. The threshold comes from the `grid` certificate, the main rule of the
study before the exact bound was adopted (src/certificate/stride.py, thresholds()). For every patient, over the
divisions in which it is in the batch: share accepted, accepted while wrong, flagged and deferred.
Groups: accepted-wrong (accepted while wrong at least once), always routed (never accepted), confident correct
(accepted and correct in more than 90 %), other.

Input:   outputs/results/patients.csv  (03_score_slices.py)
Output:  outputs/results/wrong_patients.csv (one row per patient), wrong_patients_profile.csv (one row per group)
Usage:   python scripts/15_wrong_patients.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.certificate.stride import gate_fires, thresholds  # noqa: E402
from src.config import CLASSES, N_RESAMPLES  # noqa: E402
from src.evaluation.patients import patient_table  # noqa: E402
from src.evaluation.rules import divide  # noqa: E402
from src.paths import RESULTS  # noqa: E402
from src.utils.progress import Progress  # noqa: E402

ALPHA = 0.05
GROUPS = ["accepted-wrong", "always routed", "confident correct", "other"]


def main():
    t = patient_table()
    bar, rows = Progress(N_RESAMPLES), []
    for r in range(N_RESAMPLES):
        _, cal, out, limit, rate = divide(t, r)
        flag = out.density.values < limit
        gate = gate_fires(int(flag.sum()), len(out), rate)
        tau = thresholds(cal, out, (ALPHA,), ("grid",))[ALPHA]["grid"]
        accept = (out.conf.values >= tau) & ~flag & (not gate)
        rows.append(pd.DataFrame({"pid": out.pid.values, "accepted": accept, "accepted_wrong": accept & (out.wrong.values == 1),
                                  "flagged": flag, "deferred": ~accept & ~flag}))
        bar.step(f"division {r + 1}")
    runs = pd.concat(rows)
    d = runs.groupby("pid").mean()
    d["n_in_batch"] = runs.groupby("pid").size()
    x = t.set_index("pid").join(d)
    x["group"] = np.select([x.accepted_wrong > 0, x.accepted == 0, (x.accepted - x.accepted_wrong) > 0.9], GROUPS[:3], default="other")
    x["true_class"], x["predicted_class"] = [CLASSES[i] for i in x.label], [CLASSES[i] for i in x.pred]
    x.to_csv(RESULTS / "wrong_patients.csv")
    prof = x.groupby("group").agg(patients=("label", "size"), wrong=("wrong", "mean"), slices=("n_slices", "median"),
                                  confidence=("conf", "median"), density=("density", "median"), flagged=("flagged", "mean"))
    prof.reindex(GROUPS).dropna(how="all").round(3).to_csv(RESULTS / "wrong_patients_profile.csv")
    w = x[x.wrong == 1].sort_values("conf", ascending=False)
    print(f"\n{len(w)} wrongly classified patients ({int((w.accepted_wrong == 0).sum())} never accepted):")
    print(w[["true_class", "predicted_class", "conf", "n_slices", "flagged", "accepted_wrong"]].round(3).to_string())
    print(f"\nwrote {RESULTS / 'wrong_patients.csv'}")


if __name__ == "__main__":
    main()
