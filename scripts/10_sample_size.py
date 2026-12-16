#!/usr/bin/env python3
"""
10_sample_size.py - how many calibration patients are needed? (main result)

Simulation as in 09_simulate_validity.py, with 187 to 1,600 calibration patients. This is a PLANNING estimate and not a
validation: sizes above 187 are drawn with replacement from 233 patients, of whom only a few are classified wrongly.
  part main        3 populations x 7 sizes x 2 batch sizes (100, 400) x 2,200 repetitions
  part bootstrap   200 bootstrap samples of the patient groups; shows how uncertain the answer is
Answer = smallest size with at least 50 % automation and a worst-regime violation rate of at most 0.10.

Input:   outputs/scores/  (03_score_slices.py)
Output:  outputs/results/sample_size.csv, sample_size_bootstrap.csv, sample_size.json
Usage:   python scripts/10_sample_size.py [--parts main bootstrap] [--repetitions 2200] [--bootstrap 200] [--jobs 4]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.certificate.label_shift import prior_polytope  # noqa: E402
from src.certificate.risk_test import accepted_errors, certify_exact, certify_priors  # noqa: E402
from src.certificate.stride import thresholds  # noqa: E402
from src.config import DELTA, DELTA_CONFUSION, DELTA_PRED, DELTA_RISK  # noqa: E402
from src.evaluation.patients import patient_table  # noqa: E402
from src.evaluation.resampling import WRONG_WEIGHT, Population, class_counts  # noqa: E402
from src.paths import RESULTS  # noqa: E402
from src.utils.blocks import clear_blocks, run_blocks  # noqa: E402

SIZES, BATCHES, ALPHAS = (187, 300, 400, 600, 800, 1200, 1600), (100, 400), (0.02, 0.03, 0.05)
RULES = ("exact", "interval", "interval_published", "em", "unweighted")
CELLS = [(p, n, m) for p in WRONG_WEIGHT for n in SIZES for m in BATCHES]
KEY = ["population", "alpha", "batch", "rule", "n_cal"]


def one(j, n_rep, table):
    """One repetition of one cell. known_priors: the true class shares are given (reference)."""
    (name, n, m), i = CELLS[j // n_rep], j % n_rep
    pop, rng = Population(table, WRONG_WEIGHT[name]), np.random.default_rng([20261226, list(WRONG_WEIGHT).index(name), n, m, i])
    regimes, n_cal = pop.regimes(), class_counts(pop.shares, n)
    g = i % len(regimes)
    pi = regimes[g]
    cal = table.iloc[pop.draw(n_cal, rng)].reset_index(drop=True)
    batch = table.iloc[pop.draw(rng.multinomial(m, pi), rng)].reset_index(drop=True)
    tau, err, rows = thresholds(cal, batch, ALPHAS, RULES), accepted_errors(cal.conf.values, cal.wrong.values, cal.label.values), []
    for a in ALPHAS:
        for rule, t in {**tau[a], "known_priors": certify_priors(err, n, a, DELTA, pi, n_cal / n)}.items():
            risk, auto = pop.rates(pop.conf >= t, pi)
            rows.append({"population": name, "n_cal": n, "batch": m, "alpha": a, "rule": rule, "regime": g, "violation": risk > a + 1e-12, "automation": auto})
    return rows


def one_bootstrap(b, n_rep, table):
    """The proposed rule at alpha 0.02 and batches of 100 on one bootstrap sample of the patient groups."""
    rng = np.random.default_rng([20261227, b])
    first = table.drop_duplicates("pid_root")
    rows_of = {r: np.flatnonzero(table.pid_root.values == r) for r in first.pid_root}
    pick = [rng.choice(first.pid_root[first.label == c].values, int((first.label == c).sum())) for c in range(3)]
    X = table.iloc[np.concatenate([rows_of[r] for r in np.concatenate(pick)])].reset_index(drop=True)
    pop, pred, out = Population(X), X.pred.values, []
    regimes = pop.regimes()
    for n in SIZES:
        n_cal, bad, auto = class_counts(pop.shares, n), np.zeros((len(regimes), 2)), []
        for i in range(n_rep):
            g = i % len(regimes)
            c, d = pop.draw(n_cal, rng), pop.draw(rng.multinomial(100, regimes[g]), rng)
            V = prior_polytope(pred[c], pop.y[c], pred[d], DELTA_PRED, DELTA_CONFUSION)[2]
            t = certify_exact(accepted_errors(pop.conf[c], pop.wrong[c], pop.y[c]), n, 0.02, DELTA_RISK, V, n_cal / n)
            risk, a = pop.rates(pop.conf >= t, regimes[g])
            bad[g] += (risk > 0.02 + 1e-12, 1)
            auto.append(a)
        seen = bad[:, 1] > 0
        out.append({"bootstrap": b, "n_cal": n, "automation": float(np.mean(auto)), "worst_violation": float((bad[seen, 0] / bad[seen, 1]).max())})
    return out


def answer(g):
    ok = g[(g.automation >= 0.5) & (g.worst_violation <= 0.10)]
    return float(ok.n_cal.min()) if len(ok) else np.inf


def text(v):
    return int(v) if np.isfinite(v) else f"above {SIZES[-1]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", choices=["main", "bootstrap"], default=["main", "bootstrap"])
    ap.add_argument("--repetitions", type=int, default=2200)
    ap.add_argument("--bootstrap", type=int, default=200, help="number of bootstrap samples")
    ap.add_argument("--jobs", type=int, default=4, help="parallel processes")
    a = ap.parse_args()
    table = patient_table()
    if "main" in a.parts:
        R = run_blocks("sample_size", len(CELLS) * a.repetitions, one, (a.repetitions, table), block=1100, jobs=a.jobs)
        T = R.groupby(KEY).agg(automation=("automation", "mean"), violation=("violation", "mean"))
        T["worst_violation"] = R.groupby([*KEY, "regime"]).violation.mean().groupby(KEY).max()
        T.reset_index().to_csv(RESULTS / "sample_size.csv", index=False)
    if "bootstrap" in a.parts:
        run_blocks(f"sample_size_bootstrap_{a.repetitions}", a.bootstrap, one_bootstrap, (a.repetitions, table), block=a.jobs, jobs=a.jobs).to_csv(
            RESULTS / "sample_size_bootstrap.csv", index=False)
    clear_blocks("sample_size", f"sample_size_bootstrap_{a.repetitions}")

    res = {"error_of_population": {p: Population(table, w).error() for p, w in WRONG_WEIGHT.items()}}
    if (RESULTS / "sample_size.csv").exists():
        T = pd.read_csv(RESULTS / "sample_size.csv")
        res["patients_needed"] = {" | ".join(map(str, k)): text(answer(g)) for k, g in T.groupby(["population", "alpha", "batch", "rule"])}
        q = T[(T.population == "observed") & (T.alpha == 0.02) & (T.batch == 100)]
        print("\nAutomation, observed population, alpha = 0.02, batches of 100")
        print(q.pivot(index="rule", columns="n_cal", values="automation").round(3).to_string())
        print("\nWorst-regime violation rate (valid: at most 0.10)")
        print(q.pivot(index="rule", columns="n_cal", values="worst_violation").round(3).to_string())
        print(f"\nPatients needed (exact): {res['patients_needed']['observed | 0.02 | 100 | exact']}")
    if (RESULTS / "sample_size_bootstrap.csv").exists():
        B = pd.read_csv(RESULTS / "sample_size_bootstrap.csv")
        e = np.sort([answer(g) for _, g in B.groupby("bootstrap")])
        lo, hi = int(np.floor(0.025 * len(e))), int(np.ceil(0.975 * len(e))) - 1
        res["bootstrap"] = {"patients_needed_ci95": [text(e[lo]), text(e[hi])],
                            "automation": {str(n): [float(g.automation.quantile(x)) for x in (0.025, 0.975)] for n, g in B.groupby("n_cal")}}
        print(f"95 % bootstrap interval: {res['bootstrap']['patients_needed_ci95'][0]} to {res['bootstrap']['patients_needed_ci95'][1]}")
    (RESULTS / "sample_size.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
