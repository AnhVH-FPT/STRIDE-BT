#!/usr/bin/env python3
"""
16_unseen_class.py - can the flag recognize a tumor class that the networks never saw?

For each class C, 25 networks are trained without it (02_train.py --without C): C is removed from train, val and cal
and kept only in the test folds. Per left-out class and fold, the five seeds form an ensemble as in the main pipeline:
temperature fitted on the cal slices, member = softmax of the mean slice log-probability, ensemble = mean.
  confidence  probability of the predicted class (MSP)
  density     density of the image features, fitted on the val slices of the two known classes (64 PCA dimensions),
              mean over the slices and the seeds
  combined    mean of the two calibration ranks (empirical distribution functions on the cal patients)
Unseen = test patients of class C. The five folds are pooled, so every patient counts once. AUROC of the three scores;
DeLong test of combined against confidence, Holm adjustment over the three classes.
Criterion fixed before the analysis: combined AUROC >= 0.85 and more than 0.05 above the confidence AUROC, in at least
two of the three classes. Decision view: share of unseen patients flagged (density below the 5 % calibration quantile)
or deferred (confidence below the threshold certified on the known-class cal patients, without label shift).

Input:   outputs/runs/without0, without1, without2   (02_train.py --without 0 / 1 / 2)
Output:  outputs/results/unseen_class.csv and unseen_class.json
Usage:   python scripts/16_unseen_class.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.certificate.risk_test import certify  # noqa: E402
from src.config import ALPHAS, CLASSES, DELTA, FLAG_QUANTILE, FOLDS, SEEDS  # noqa: E402
from src.data.dataset import without_class  # noqa: E402
from src.data.splits import load_split  # noqa: E402
from src.evaluation.patients import Density, fit_temperature, load_run, softmax  # noqa: E402
from src.paths import RESULTS  # noqa: E402
from src.utils.progress import Progress  # noqa: E402

PCA_DIM = 64


def ecdf(ref, x):
    return np.searchsorted(np.sort(ref), x, side="right") / len(ref)


def midrank(x):
    j, n = np.argsort(x), len(x)
    z, t, i = x[j], np.zeros(n), 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def delong(pos, s1, s2) -> float:
    """Two-sided p-value of DeLong's test for two correlated AUROCs [DeLong et al., Biometrics 1988]."""
    m, n, aucs, v10, v01 = pos.sum(), (~pos).sum(), [], [], []
    for s in (s1, s2):
        p, q = s[pos], s[~pos]
        tx, ty, tz = midrank(p), midrank(q), midrank(np.concatenate([p, q]))
        aucs.append(tz[:m].sum() / (m * n) - (m + 1) / (2 * n))
        v10.append((tz[:m] - tx) / n)
        v01.append(1 - (tz[m:] - ty) / m)
    cov = np.cov(np.array(v10)) / m + np.cov(np.array(v01)) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    return float(2 * norm.sf(abs(z)))


def holm(p):
    adj, run = np.zeros(len(p)), 0.0
    for r, i in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def auroc(score, unseen):
    """AUROC of finding the unseen patients with a score that is LOW for them."""
    return float(roc_auc_score(unseen, -np.asarray(score)))


def fold_patients(c, k, meta):
    """Cal and test patients of one fold of the networks trained without class c."""
    role, y, pid = meta[f"role_f{k}"].values, meta.label.values, meta.pid.astype(str).values
    members = {"cal": [], "test": []}
    for s in SEEDS:
        z = load_run(f"without{c}", k, s)
        cal, val = role == "cal", role == "val"
        T = fit_temperature(z["logits"][cal].astype(float), y[cal])
        dens = Density(z["features"][val].astype(np.float64), y[val], PCA_DIM)
        for r in ("cal", "test"):
            i = role == r
            lp = np.log(np.clip(softmax(z["logits"][i].astype(float) / T), 1e-12, 1))
            members[r].append(pd.DataFrame({"pid": pid[i], "l0": lp[:, 0], "l1": lp[:, 1], "l2": lp[:, 2],
                                            "density": dens(z["features"][i].astype(np.float64)), "label": y[i]})
                              .groupby("pid", sort=True).mean())
    out = {}
    for r, m in members.items():
        p = np.mean([softmax(x[["l0", "l1", "l2"]].values) for x in m], 0)
        out[r] = pd.DataFrame({"pid": m[0].index, "label": m[0].label.astype(int).values, "conf": p.max(1), "pred": p.argmax(1),
                               "density": np.mean([x.density.values for x in m], 0)})
    return out["cal"], out["test"]


def main():
    meta0, bar, res, pvals = load_split("patient"), Progress(len(CLASSES) * len(FOLDS)), {}, []
    for c, name in enumerate(CLASSES):
        meta, parts = without_class(meta0, c), []
        for k in FOLDS:
            cal, t = fold_patients(c, k, meta)
            t["combined"] = (ecdf(cal.conf.values, t.conf.values) + ecdf(cal.density.values, t.density.values)) / 2
            t["unseen"], t["fold"] = (t.label.values == c).astype(int), k
            t["flag"] = t.density.values < np.quantile(cal.density.values, FLAG_QUANTILE)
            wrong = (cal.pred.values != cal.label.values).astype(int)
            for a in ALPHAS:
                t[f"defer_{a}"] = t.conf.values < certify(cal.conf.values, wrong, a, DELTA)
            parts.append(t)
            bar.step(f"without {name}, fold {k}")
        d = pd.concat(parts, ignore_index=True)
        pos = d.unseen.values == 1
        pvals.append(delong(pos, -d.combined.values, -d.conf.values))
        r = {"n_unseen": int(pos.sum()), "n_known": int((~pos).sum()), "auroc_confidence": auroc(d.conf, pos),
             "auroc_density": auroc(d.density, pos), "auroc_combined": auroc(d.combined, pos), "delong_p": pvals[-1],
             "flagged_unseen": float(d.flag[pos].mean()), "flagged_known": float(d.flag[~pos].mean())}
        for a in ALPHAS:
            r[f"flagged_or_deferred_unseen_{a}"] = float((d.flag | d[f"defer_{a}"])[pos].mean())
            r[f"deferred_known_{a}"] = float(d[f"defer_{a}"][~pos].mean())
        r["criterion_met"] = bool(r["auroc_combined"] >= 0.85 and r["auroc_combined"] > r["auroc_confidence"] + 0.05)
        res[name] = r
    for name, p in zip(CLASSES, holm(np.array(pvals))):
        res[name]["delong_p_holm"] = float(p)
    n_ok = sum(r["criterion_met"] for r in res.values())
    out = {"by_left_out_class": res, "classes_meeting_criterion": n_ok, "supported": n_ok >= 2}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "unseen_class.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    table = pd.DataFrame(res).T.round(4)
    table.to_csv(RESULTS / "unseen_class.csv")
    print(table[["n_unseen", "auroc_confidence", "auroc_density", "auroc_combined", "delong_p_holm", "criterion_met"]].to_string())
    print(f"criterion met in {n_ok} of 3 classes")


if __name__ == "__main__":
    main()
