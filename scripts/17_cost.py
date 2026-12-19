#!/usr/bin/env python3
"""
17_cost.py - expected cost of the deferral policies at a fixed reading budget, and of the certified rule.

Cost per patient: accepted and wrong = 1; deferred = 0.05 + (1 - reader accuracy).
Cost settings (all five are evaluated):
  base          as above
  hard_doctor   the reader is 10 points less accurate on patients with ensemble confidence below 0.9
  asymmetric    a glioma accepted as another class costs 2
  reading       every accepted patient costs 0.01 more (checking the automatic report)
  all           the three changes together
Policies at a reading budget B (share of deferred patients; 10, 20, 30 and 40 %), reader accuracies 85, 90, 95, 98 %:
  stride          flagged patients first, then the lowest ensemble confidence
  ens_entropy     highest entropy of the ensemble          single_entropy   highest entropy of one network (seed 0)
  codoc           confidence-density rejector inspired by CoDoC [Dvijotham et al., Nat. Med. 2023]: defer if
                  confidence < t1 or density < t2; (t1, t2) has the lowest cost on the calibration patients under the
                  same cost setting among the pairs that respect the budget
  l2d             learning to defer: logistic regression of "wrong" on confidence, entropy and density, fitted on the
                  calibration patients; the highest predicted error probabilities are deferred
Without budget: certified_exact (proposed) and certified_grid at a 5 % target, with flag and gate; accept_all; defer_all.
Conditions: no shift and the three acquisition settings of 08_compare_rules.py. 100 random divisions as in step 8.

Input:   outputs/results/patients.csv, outputs/scores/  (03_score_slices.py, 07_acquisition_shift.py)
Output:  outputs/results/cost.csv (mean cost and deferral per condition, setting, accuracy, budget and policy),
         cost_relative.csv (cost of `stride` relative to every comparator)
Usage:   python scripts/17_cost.py [--jobs 4]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from src.certificate.stride import P, gate_fires, thresholds  # noqa: E402
from src.config import N_RESAMPLES  # noqa: E402
from src.evaluation.rules import divide  # noqa: E402
from src.evaluation.tables import load_tables  # noqa: E402
from src.paths import RESULTS  # noqa: E402
from src.utils.blocks import clear_blocks, run_blocks  # noqa: E402

ACCURACIES, BUDGETS, ALPHA = (0.85, 0.90, 0.95, 0.98), (0.1, 0.2, 0.3, 0.4), 0.05
SETTINGS = {"base": (0, 0, 0), "hard_doctor": (1, 0, 0), "asymmetric": (0, 1, 0), "reading": (0, 0, 1), "all": (1, 1, 1)}


def entropy(t):
    p = np.clip(t[P].values, 1e-12, 1)
    return -(p * np.log(p)).sum(1)


def top_share(score, budget):
    """Defer the ceil(budget * n) patients with the highest score."""
    d = np.zeros(len(score), bool)
    d[np.argsort(-score, kind="stable")[:int(np.ceil(budget * len(score)))]] = True
    return d


def unit_costs(t, accuracy, setting, pred=None, wrong=None):
    """(cost if deferred, cost if accepted) of every patient."""
    hard, asym, read = SETTINGS[setting]
    pred, wrong = (t.pred.values if pred is None else pred), (t.wrong.values if wrong is None else wrong)
    deferred = 0.05 + 1 - (accuracy - 0.10 * (t.conf.values < 0.9) * hard)
    return deferred, wrong * np.where((t.label.values == 1) & (wrong == 1) & (asym == 1), 2.0, 1.0) + 0.01 * read


def one(r, tabs):
    mask, cal, _, limit, rate = divide(tabs["ensemble"]["clean"], r)
    x = np.c_[cal.conf.values, entropy(cal), cal.density.values]
    mu, sd = x.mean(0), x.std(0) + 1e-9
    l2d = LogisticRegression(max_iter=1000).fit((x - mu) / sd, cal.wrong.values)
    q1, q2 = np.quantile(cal.conf.values, np.linspace(0, 0.6, 20)), np.quantile(cal.density.values, np.linspace(0, 0.3, 20))
    pairs = [(t1, t2) for t1 in q1 for t2 in q2]
    M = np.stack([(cal.conf.values < t1) | (cal.density.values < t2) for t1, t2 in pairs])
    rows = []
    for version in tabs["ensemble"]:
        h, h1 = tabs["ensemble"][version][~mask].reset_index(drop=True), tabs["single"][version][~mask].reset_index(drop=True)
        flag = h.density.values < limit
        gate = gate_fires(int(flag.sum()), len(h), rate)
        tau = thresholds(cal, h, (ALPHA,), ("exact", "grid"))[ALPHA]
        certified = {f"certified_{q}": ~((h.conf.values >= tau[q]) & ~flag & (not gate)) for q in ("exact", "grid")}
        scores = {"stride": np.where(flag, 2.0, 0.0) + 1 - h.conf.values, "ens_entropy": entropy(h), "single_entropy": entropy(h1),
                  "l2d": l2d.predict_proba((np.c_[h.conf.values, entropy(h), h.density.values] - mu) / sd)[:, 1]}
        for setting in SETTINGS:
            for acc in ACCURACIES:
                cal_cost = np.where(M, *unit_costs(cal, acc, setting)).mean(1)
                own, single = unit_costs(h, acc, setting), unit_costs(h, acc, setting, h1.pred.values, h1.wrong.values)

                def add(policy, budget, defer, costs=own):
                    rows.append({"resample": r, "condition": "no_shift" if version == "clean" else version, "setting": setting,
                                 "reader_accuracy": acc, "budget": budget, "policy": policy,
                                 "cost": float(np.where(defer, *costs).mean()), "deferral": float(defer.mean())})
                for b in BUDGETS:
                    ok = np.flatnonzero(M.mean(1) <= b)
                    t1, t2 = pairs[ok[cal_cost[ok].argmin()]] if len(ok) else (0, -np.inf)
                    add("codoc", b, (h.conf.values < t1) | (h.density.values < t2))
                    for policy, v in scores.items():
                        add(policy, b, top_share(v, b), single if policy == "single_entropy" else own)
                for policy, d in certified.items():
                    add(policy, np.nan, d)
                add("accept_all", np.nan, np.zeros(len(h), bool))
                add("defer_all", np.nan, np.ones(len(h), bool))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4, help="parallel processes")
    a = ap.parse_args()
    tabs = load_tables()
    R = run_blocks("cost", N_RESAMPLES, one, (tabs,), block=10, jobs=a.jobs)
    S = R.groupby(["condition", "setting", "reader_accuracy", "budget", "policy"], dropna=False)[["cost", "deferral"]].mean().reset_index()
    S.round(4).to_csv(RESULTS / "cost.csv", index=False)
    b = S[S.budget.notna()].pivot_table(index=["condition", "setting", "reader_accuracy", "budget"], columns="policy", values="cost")
    rel = []
    for other in ("ens_entropy", "single_entropy", "codoc", "l2d"):
        x = (b.stride / b[other] - 1).reset_index(name="relative")
        rel.append(x.assign(comparator=other))
    rel = pd.concat(rel, ignore_index=True)
    rel.round(4).to_csv(RESULTS / "cost_relative.csv", index=False)
    clear_blocks("cost")
    g = rel.groupby("comparator").relative
    print("Cost of `stride` relative to each comparator over all 320 settings (negative = stride cheaper):")
    print(pd.DataFrame({"mean": g.mean(), "min": g.min(), "max": g.max(), "settings stride cheaper": g.apply(lambda v: int((v < 0).sum())),
                        "settings": g.size()}).round(3).to_string())


if __name__ == "__main__":
    main()
