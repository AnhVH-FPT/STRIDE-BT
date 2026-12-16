#!/usr/bin/env python3
"""
05_compare_splits.py - the same network under a slice-wise and a patient-wise split (seeds 0-2).

A slice-wise split puts slices of one patient into both training and test, so its accuracy is too optimistic. Values are
means over the runs; +- is the standard deviation over the folds, averaged over the seeds.

Input:   outputs/runs/{slice,patient}/ (02_train.py --split slice --seeds 0 1 2, and --split patient)
Output:  outputs/results/two_splits.csv, outputs/results/two_splits.json (with the difference and its 95 % interval)
Usage:   python scripts/05_compare_splits.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import cohen_kappa_score, confusion_matrix, roc_auc_score  # noqa: E402

from src.config import CLASSES, FOLDS  # noqa: E402
from src.data.splits import load_split  # noqa: E402
from src.evaluation.patients import load_run, softmax  # noqa: E402
from src.paths import RESULTS  # noqa: E402

SEEDS, N_BOOT = (0, 1, 2), 5000
NAMES = {"precision": "precision", "recall": "recall", "specificity": "specificity", "f1": "F1", "auc": "AUC"}


def metrics(p, y):
    cm = confusion_matrix(y, p.argmax(1), labels=range(3)).astype(float)
    tp, n = np.diag(cm), cm.sum()
    fn, fp = cm.sum(1) - tp, cm.sum(0) - tp
    per = {"precision": tp / np.maximum(tp + fp, 1), "recall": tp / (tp + fn), "specificity": (n - tp - fn - fp) / (n - tp - fn),
           "f1": 2 * tp / (2 * tp + fp + fn), "auc": np.array([roc_auc_score(y == c, p[:, c]) for c in range(3)])}
    return {"Accuracy": tp.sum() / n, **{f"Macro {NAMES[k]}": v.mean() for k, v in per.items()}, "Cohen kappa": cohen_kappa_score(y, p.argmax(1)),
            **{f"{c}: {NAMES[k]}": per[k][i] for i, c in enumerate(CLASSES) for k in per}}


def by_patient(p, y, pid):
    g = pd.DataFrame(p).assign(y=y, pid=pid).groupby("pid").mean()
    return g[[0, 1, 2]].values, g.y.values.astype(int)


def evaluate(split, level):
    """Metrics of every run, and for every slice the share of the three seeds that are right."""
    meta, rows, ok = load_split(split), [], np.zeros(len(load_split(split)))
    for k in FOLDS:
        m = (meta[f"role_f{k}"] == "test").values
        y, pid = meta.label.values[m], meta.pid.values[m]
        for s in SEEDS:
            p = softmax(load_run(split, k, s)["logits"][m].astype(float))
            ok[m] += (p.argmax(1) == y) / len(SEEDS)
            rows.append({"fold": k, "seed": s, **metrics(*(by_patient(p, y, pid) if level == "patient" else (p, y)))})
    R = pd.DataFrame(rows).set_index(["fold", "seed"])
    return R.mean(), R.groupby("seed").std(ddof=1).mean(), ok


def main():
    cols = {"Slice-wise split, slice level": ("slice", "slice"), "Patient-wise split, slice level": ("patient", "slice"),
            "Patient-wise split, patient level": ("patient", "patient")}
    res = {name: evaluate(*a) for name, a in cols.items()}
    T = pd.DataFrame({name: [f"{100 * m[k]:.2f} +- {100 * sd[k]:.2f}" for k in m.index] for name, (m, sd, _) in res.items()},
                     index=res[next(iter(res))][0].index).rename_axis("Metric (%)").reset_index()
    a, b = (res[c][2] for c in list(cols)[:2])
    meta = load_split("patient")
    g, d = pd.factorize(meta.pid_root)[0], a - b
    rng, G = np.random.default_rng(20261215), g.max() + 1
    W = rng.multinomial(G, np.ones(G) / G, size=N_BOOT)                       # bootstrap over patient groups
    diff = {}
    for name, m in (("all", np.ones(len(d), bool)), *((c, (meta.label == i).values) for i, c in enumerate(CLASSES))):
        q = (W @ np.bincount(g[m], d[m], G)) / (W @ np.bincount(g[m], minlength=G))
        diff[name] = {"percentage_points": 100 * d[m].mean(), "ci95": (100 * np.quantile(q, [0.025, 0.975])).tolist()}
    RESULTS.mkdir(parents=True, exist_ok=True)
    T.to_csv(RESULTS / "two_splits.csv", index=False)
    out = {"mean": {n: r[0].to_dict() for n, r in res.items()}, "sd": {n: r[1].to_dict() for n, r in res.items()}, "slice_minus_patient_accuracy": diff}
    (RESULTS / "two_splits.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(T.to_string(index=False))
    print("\nSlice-wise minus patient-wise slice accuracy (percentage points):")
    for k, v in diff.items():
        print(f"  {k:<11} {v['percentage_points']:+.2f}  [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]")


if __name__ == "__main__":
    main()
