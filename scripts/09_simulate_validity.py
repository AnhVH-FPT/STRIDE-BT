#!/usr/bin/env python3
"""
09_simulate_validity.py - does the guarantee hold when the true risk is known? (simulation, see src/evaluation/resampling.py)

Two populations (observed, harder) x 10,000 repetitions; the target class shares alternate between no shift and 21
shifted ones. A valid rule has a violation rate of at most 0.10 in every one of these 22 situations.
"certificate" = threshold only; "with flag and gate" = the complete decision rule.

Input:   outputs/scores/  (03_score_slices.py)
Output:  outputs/results/simulation.csv
Usage:   python scripts/09_simulate_validity.py [--repetitions 10000] [--jobs 4]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src.certificate.stride import RULES, expected_flag_rate, flag_threshold, gate_fires, thresholds  # noqa: E402
from src.config import ALPHAS, BATCH  # noqa: E402
from src.evaluation.patients import patient_table  # noqa: E402
from src.evaluation.resampling import WRONG_WEIGHT, Population  # noqa: E402
from src.evaluation.rules import divide  # noqa: E402
from src.paths import RESULTS  # noqa: E402
from src.utils.blocks import clear_blocks, run_blocks  # noqa: E402

POPULATIONS = ("observed", "harder")


def one(j, n_rep, table, n_cal, n_out):
    name, i = POPULATIONS[j // n_rep], j % n_rep
    pop, rng = Population(table, WRONG_WEIGHT[name]), np.random.default_rng([20261216, i, int(name == "harder")])
    regimes = pop.regimes(n_cal / n_cal.sum())
    g = i % len(regimes)
    pi = np.asarray(regimes[g], float)
    cal = table.iloc[pop.draw(n_cal, rng)].reset_index(drop=True)
    out = table.iloc[pop.draw(n_out, rng)]
    batch = table.iloc[pop.draw(rng.multinomial(BATCH, pi / pi.sum()), rng)].reset_index(drop=True)
    limit = flag_threshold(cal)
    gate = gate_fires(int((batch.density.values < limit).sum()), BATCH, expected_flag_rate(out, limit))
    tau, usual, rows = thresholds(cal, batch, ALPHAS), table.density.values >= limit, []
    for a in ALPHAS:
        for rule in RULES:
            acc = pop.conf >= tau[a][rule]
            for mode, m in (("certificate", acc), ("with flag and gate", acc & usual & (not gate))):
                risk, auto = pop.rates(m, pi)
                rows.append({"population": name, "alpha": a, "rule": rule, "mode": mode, "regime": g, "violation": risk > a + 1e-12, "automation": auto})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repetitions", type=int, default=10000)
    ap.add_argument("--jobs", type=int, default=4, help="parallel processes")
    a = ap.parse_args()
    table = patient_table()
    _, cal, out, _, _ = divide(table, 0)
    counts = [np.bincount(t.label, minlength=3) for t in (cal, out)]
    R = run_blocks("simulation", len(POPULATIONS) * a.repetitions, one, (a.repetitions, table, *counts), block=500, jobs=a.jobs)
    key = ["population", "alpha", "mode", "rule"]
    T = R.groupby(key).agg(violation=("violation", "mean"), automation=("automation", "mean"))
    T["worst_regime_violation"] = R.groupby([*key, "regime"]).violation.mean().groupby(key).max()
    T = T.reset_index()
    T.round(4).to_csv(RESULTS / "simulation.csv", index=False)
    clear_blocks("simulation")
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
