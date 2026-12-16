#!/usr/bin/env python3
"""
07_acquisition_shift.py - predictions on noisier or motion-corrupted images (no training).

Rician noise and patient motion, five levels each, are added to the raw test slices, followed by the normal
preprocessing. Every slice is predicted by the five networks for which it is a test slice. Finished settings are skipped.

Input:   outputs/runs/patient/ and outputs/scores/  (02_train.py, 03_score_slices.py), data/raw/mat_files/
Output:  outputs/scores/shift/<kind>_L<level>.parquet, outputs/scores/shifted_patients.parquet,
         outputs/results/acquisition_shift.csv (patient accuracy and share of unusual patients)
Usage:   python scripts/07_acquisition_shift.py [--jobs 4]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from src.certificate.stride import flag_threshold  # noqa: E402
from src.config import FOLDS, SEEDS  # noqa: E402
from src.data.splits import load_split  # noqa: E402
from src.evaluation.patients import patient_table, run_density, table_from_logits  # noqa: E402
from src.evaluation.shifts import KINDS, LEVELS, shifted_slice  # noqa: E402
from src.paths import RESULTS, SCORES, run_dir  # noqa: E402
from src.training.model import load_model, predict  # noqa: E402
from src.utils.progress import Progress  # noqa: E402

LG = ["l0", "l1", "l2"]


def predict_cells(todo, n_done, jobs):
    meta = load_split("patient")
    print("loading the networks and fitting their density models", flush=True)
    nets = {(k, s): (load_model(run_dir("patient", k, s) / "model.pt"), run_density("patient", k, s)) for k in FOLDS for s in SEEDS}
    bar = Progress(n_done + len(todo), n_done)
    with Parallel(n_jobs=jobs) as par:
        for (kind, level), f in todo:
            img = torch.from_numpy(np.stack(par(delayed(shifted_slice)(int(i), kind, level) for i in meta.slice_id)))
            rows = []
            for k in FOLDS:
                test = np.flatnonzero(meta[f"role_f{k}"] == "test")
                for s in SEEDS:
                    net, dens = nets[(k, s)]
                    lg, ft = predict(net, img[test])
                    rows.append(pd.DataFrame(lg, columns=LG).assign(slice_id=meta.slice_id.values[test], seed=s, density=dens(ft.astype(np.float64))))
            tmp = f.with_suffix(".tmp")
            pd.concat(rows).to_parquet(tmp, index=False)
            tmp.replace(f)
            bar.step(f"{kind} level {level}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4, help="parallel processes for the image simulation")
    a = ap.parse_args()
    (SCORES / "shift").mkdir(parents=True, exist_ok=True)
    cells = [((c, lv), SCORES / "shift" / f"{c}_L{lv}.parquet") for c in KINDS for lv in LEVELS]
    todo = [c for c in cells if not c[1].exists()]
    if todo:
        predict_cells(todo, len(cells) - len(todo), a.jobs)

    clean, tabs, rows = patient_table(), [], []
    limit = flag_threshold(clean)
    for (kind, level), f in cells:
        d = pd.read_parquet(f)
        g = {s: x.set_index("slice_id") for s, x in d.groupby("seed")}
        sid = g[0].index.values
        lg, dens = {s: x.loc[sid, LG].values for s, x in g.items()}, {s: x.loc[sid, "density"].values for s, x in g.items()}
        for model, seeds in (("ensemble", SEEDS), ("single", (0,))):
            tabs.append(table_from_logits(sid, lg, dens, seeds).assign(kind=kind, level=level, model=model))
        t = tabs[-2]
        rows.append({"shift": kind, "level": level, "patient accuracy": 1 - t.wrong.mean(), "share of unusual patients": (t.density < limit).mean()})
    pd.concat(tabs, ignore_index=True).to_parquet(SCORES / "shifted_patients.parquet", index=False)
    T = pd.DataFrame(rows)
    T.round(4).to_csv(RESULTS / "acquisition_shift.csv", index=False)
    print(f"patient accuracy on the original images: {1 - clean.wrong.mean():.4f}")
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
