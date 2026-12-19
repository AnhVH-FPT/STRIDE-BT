"""
planning.py - the sample-size simulation (scripts 10 and 19): one repetition of a cell, the bootstrap of the patient
groups and the answer "how many calibration patients are needed".
"""
import numpy as np

from src.certificate.label_shift import prior_polytope
from src.certificate.risk_test import accepted_errors, certify_exact, certify_priors
from src.certificate.stride import thresholds
from src.config import DELTA, DELTA_CONFUSION, DELTA_PRED, DELTA_RISK
from src.evaluation.resampling import WRONG_WEIGHT, Population, class_counts

SIZES, BATCHES, ALPHAS = (187, 300, 400, 600, 800, 1200, 1600), (100, 400), (0.02, 0.03, 0.05)
RULES = ("exact", "grid", "interval", "interval_published", "em", "unweighted")
CELLS = [(p, n, m) for p in WRONG_WEIGHT for n in SIZES for m in BATCHES]
KEY = ["population", "alpha", "batch", "rule", "n_cal"]


def one(j, n_rep, table):
    """Repetition j % n_rep of cell j // n_rep (see CELLS)."""
    return repetition(table, *CELLS[j // n_rep], j % n_rep)


def repetition(table, name, n, m, i, rules=RULES):
    """One repetition: calibration sample of n patients and a batch of m patients from population `name`.
    known_priors: the true class shares are given (reference)."""
    pop, rng = Population(table, WRONG_WEIGHT[name]), np.random.default_rng([20261226, list(WRONG_WEIGHT).index(name), n, m, i])
    regimes, n_cal = pop.regimes(), class_counts(pop.shares, n)
    g = i % len(regimes)
    pi = regimes[g]
    cal = table.iloc[pop.draw(n_cal, rng)].reset_index(drop=True)
    batch = table.iloc[pop.draw(rng.multinomial(m, pi), rng)].reset_index(drop=True)
    tau, err, rows = thresholds(cal, batch, ALPHAS, rules), accepted_errors(cal.conf.values, cal.wrong.values, cal.label.values), []
    for a in ALPHAS:
        for rule, t in {**tau[a], "known_priors": certify_priors(err, n, a, DELTA, pi, n_cal / n)}.items():
            risk, auto = pop.rates(pop.conf >= t, pi)
            rows.append({"population": name, "n_cal": n, "batch": m, "repetition": i, "alpha": a, "rule": rule, "regime": g, "risk": risk,
                         "violation": risk > a + 1e-12, "automation": auto})
    return rows


def bootstrap_population(table, b, rng=None):
    """Bootstrap sample b of the patient groups, stratified by class (the random generator continues in one_bootstrap)."""
    rng = np.random.default_rng([20261227, b]) if rng is None else rng
    first = table.drop_duplicates("pid_root")
    rows_of = {r: np.flatnonzero(table.pid_root.values == r) for r in first.pid_root}
    pick = [rng.choice(first.pid_root[first.label == c].values, int((first.label == c).sum())) for c in range(3)]
    return table.iloc[np.concatenate([rows_of[r] for r in np.concatenate(pick)])].reset_index(drop=True)


def one_bootstrap(b, n_rep, table):
    """The proposed rule at alpha 0.02 and batches of 100 on one bootstrap sample of the patient groups."""
    rng = np.random.default_rng([20261227, b])
    X = bootstrap_population(table, b, rng)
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
        out.append({"bootstrap": b, "n_wrong": int(X.wrong.sum()), "n_cal": n, "automation": float(np.mean(auto)), "worst_violation": float((bad[seen, 0] / bad[seen, 1]).max())})
    return out


def answer(g):
    ok = g[(g.automation >= 0.5) & (g.worst_violation <= 0.10)]
    return float(ok.n_cal.min()) if len(ok) else np.inf


def text(v):
    return int(v) if np.isfinite(v) else f"above {SIZES[-1]}"
