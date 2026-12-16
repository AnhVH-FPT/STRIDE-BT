#!/usr/bin/env python3
"""
08_compare_rules.py - the proposed certificate against other acceptance rules, all with the same flag and batch gate.

100 random divisions: 80 % of the patient groups calibrate, the others are the target patients.
Scenarios:  no_shift, label_shift (21 other class shares, batches of 100), acquisition (three settings of
            07_acquisition_shift.py with a patient accuracy about 5, 15 and 30 points below the original images)
Rules (name = score | certificate):
  ensemble | exact                 proposed
  ensemble | grid, interval, interval_published, em, unweighted     see thresholds() in src/certificate/stride.py
  entropy, single, mc_dropout | exact, unweighted                   other confidence scores
  per_class | unweighted           one threshold for each predicted class
  singleton | unweighted           accept if exactly one class passes the threshold (conformal prediction set)
  accept_all                       no flag, no gate
  best_possible                    largest share that ANY threshold could accept; uses the target labels (reference only)

Input:   outputs/scores/  (03_score_slices.py, 07_acquisition_shift.py)
Output:  outputs/results/compare_rules.csv, compare_rules_runs.parquet, compare_rules_by_difficulty.csv
Usage:   python scripts/08_compare_rules.py [--jobs 4]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.certificate.risk_test import TAUS, certify, hb_pvalue, lowest_certified  # noqa: E402
from src.certificate.stride import P, RULES, gate_fires, thresholds  # noqa: E402
from src.config import ALPHAS, BATCH, DELTA, N_RESAMPLES  # noqa: E402
from src.evaluation.patients import patient_table  # noqa: E402
from src.evaluation.rules import divide, evaluate, record, summarize  # noqa: E402
from src.evaluation.shifts import PRIORS, sample_batch  # noqa: E402
from src.paths import RESULTS, SCORES  # noqa: E402
from src.utils.blocks import clear_blocks, run_blocks  # noqa: E402


def with_entropy(t):
    """Confidence = 1 - normalized entropy of the ensemble."""
    p = np.clip(t[P].values, 1e-12, 1)
    return t.assign(conf=1 + (p * np.log(p)).sum(1) / np.log(3))


def singletons(t, tau):
    return (t[P].values >= tau).sum(1) == 1


def singleton_threshold(cal, alpha):
    risk = np.array([(singletons(cal, t) & (cal.wrong.values == 1)).mean() for t in TAUS[:-1]])
    tau = lowest_certified(hb_pvalue(risk, len(cal), alpha) <= DELTA, TAUS[:-1])
    return tau


def load_tables():
    """score name -> {image version -> patient table}; all tables have the patients in the same order."""
    f = SCORES / "shifted_patients.parquet"
    if not f.exists():
        raise SystemExit("Run scripts/07_acquisition_shift.py first")
    S, clean = pd.read_parquet(f), patient_table()
    acc = S[S.model == "ensemble"].groupby(["kind", "level"], sort=False).wrong.mean().map(lambda w: 1 - w)
    base, cells = 1 - clean.wrong.mean(), []
    for drop in (5, 15, 30):
        cells.append(min((c for c in acc.index if c not in cells), key=lambda c: abs(100 * (base - acc[c]) - drop)))
    print("acquisition settings: " + ", ".join(f"{k} level {v}" for k, v in cells), flush=True)

    def versions(model, t):
        return {"clean": t, **{f"{k} level {v}": S[(S.model == model) & (S.kind == k) & (S.level == v)].reset_index(drop=True) for k, v in cells}}
    ens = versions("ensemble", clean)
    tabs = {"ensemble": ens, "entropy": {k: with_entropy(t) for k, t in ens.items()}, "single": versions("single", patient_table((0,))),
            "mc_dropout": {"clean": patient_table((0,), dropout=True)}}
    assert all((t.pid.values == clean.pid.values).all() for v in tabs.values() for t in v.values())
    return tabs


def one(r, tabs):
    mask, cal, _, limit, rate = divide(tabs["ensemble"]["clean"], r)
    fixed = {a: ([certify(g.conf.values, g.wrong.values, a, DELTA / 3) if len(g) else np.inf for g in (cal[cal.pred == c] for c in range(3))],
                 singleton_threshold(cal, a)) for a in ALPHAS}
    jobs = [("no_shift", "-", "clean", None)] + [("label_shift", str(j), "clean", pi) for j, pi in enumerate(PRIORS)]
    jobs += [("acquisition", v, v, None) for v in tabs["ensemble"] if v != "clean"]
    rows = []
    for scenario, target, version, pi in jobs:
        X = tabs["ensemble"][version][~mask].reset_index(drop=True)
        i = np.arange(len(X)) if pi is None else sample_batch(X.label, pi, BATCH, np.random.default_rng([r, int(target), 41]))
        flag = X.density.values < limit
        gate = gate_fires(int(flag[i].sum()), len(i), rate)
        ok, base = ~flag & (not gate), {"resample": r, "scenario": scenario, "target": target}
        for score, versions in tabs.items():
            if version not in versions:
                continue
            t = versions[version][~mask].reset_index(drop=True)
            rules = RULES if score == "ensemble" else ("exact", "unweighted")
            tau = thresholds(versions["clean"][mask].reset_index(drop=True), t.iloc[i].reset_index(drop=True), ALPHAS, rules)
            rows += [record(base, t, (t.conf.values >= tau[a][q]) & ok, pi, a, f"{score} | {q}", gate) for a in ALPHAS for q in rules]
        for a in ALPHAS:
            per_class, single = fixed[a]
            rows.append(record(base, X, (X.conf.values >= np.asarray(per_class)[X.pred.values]) & ok, pi, a, "per_class | unweighted", gate))
            rows.append(record(base, X, singletons(X, single) & ok, pi, a, "singleton | unweighted", gate))
            rows.append(record(base, X, np.ones(len(X), bool), pi, a, "accept_all", False))
            e = [evaluate(X, X.conf.values >= t, pi) for t in TAUS[:-1]]
            best = max((x for x in e if x["risk"] <= a), key=lambda x: x["automation"], default={"risk": 0.0, "automation": 0.0})
            rows.append({**base, "alpha": a, "rule": "best_possible", "risk": best["risk"], "violation": False, "detectable": False,
                         "automation": best["automation"], "gate": False})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4, help="parallel processes")
    a = ap.parse_args()
    tabs = load_tables()
    R = run_blocks("compare_rules", N_RESAMPLES, one, (tabs,), block=10, jobs=a.jobs)
    R.to_parquet(RESULTS / "compare_rules_runs.parquet", index=False)
    T = summarize(R, ["scenario", "alpha", "rule"])
    T.round(4).to_csv(RESULTS / "compare_rules.csv", index=False)

    # Label shift is only a problem when accepting everybody would break the target
    t = tabs["ensemble"]["clean"]
    risk = PRIORS @ np.array([t.wrong[t.label == c].mean() for c in range(3)])
    L = R[R.scenario == "label_shift"].copy()
    L["accepting everybody"] = np.where(risk[L.target.astype(int)] > L.alpha, "breaks the target", "meets the target")
    D = L.groupby(["alpha", "accepting everybody", "rule"])[["violation", "risk", "automation"]].mean()
    D.reset_index().round(4).to_csv(RESULTS / "compare_rules_by_difficulty.csv", index=False)

    q = L[L.rule.isin(["ensemble | exact", "ensemble | interval"])].groupby(["alpha", "rule", "resample"]).automation.mean().unstack("rule")
    d = (q["ensemble | exact"] - q["ensemble | interval"]).groupby("alpha").agg(["mean", lambda x: x.quantile(0.025), lambda x: x.quantile(0.975)])
    clear_blocks("compare_rules")
    for sc in ("no_shift", "label_shift", "acquisition"):
        print(f"\n{sc}, alpha = 0.05")
        print(T[(T.scenario == sc) & (T.alpha == 0.05)][["rule", "violation", "automation", "automation_low", "automation_high"]].round(3).to_string(index=False))
    print("\nLabel shift, automation of exact minus interval [95 % range]:")
    for al, v in zip(d.index, d.values):
        print(f"  alpha {al}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")


if __name__ == "__main__":
    main()
