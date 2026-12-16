"""
rules.py - shared steps of the comparisons: random calibration / held-out divisions and the scoring of a decision rule.

joint risk   P(accepted and wrong)      the quantity that must stay below alpha
violation    joint risk > alpha on the evaluated patients (1e-12 tolerance: a risk of exactly alpha is allowed)
automation   P(accepted)
"""
import numpy as np
from scipy import stats

from src.certificate.stride import expected_flag_rate, flag_threshold, gate_fires, thresholds
from src.config import ALPHAS, BATCH, CAL_FRACTION
from src.evaluation.shifts import PRIORS, sample_batch

SPLIT_SEED = 20261222


def calibration_mask(table, rng, fraction=CAL_FRACTION) -> np.ndarray:
    """True = calibration. Whole patient groups are drawn, separately in every outer fold."""
    cal = np.zeros(len(table), bool)
    for k in sorted(table.fold.unique()):
        roots = table.loc[table.fold == k, "pid_root"].unique()
        pick = rng.permutation(roots)[: int(np.ceil(fraction * len(roots)))]
        cal |= (table.fold == k).values & table.pid_root.isin(pick).values
    return cal


def divide(table, r, seed=SPLIT_SEED):
    """Resample r: mask, calibration patients, held-out patients, flag threshold, expected flag rate for the gate."""
    m = calibration_mask(table, np.random.default_rng([seed, r]))
    cal, out = table[m].reset_index(drop=True), table[~m].reset_index(drop=True)
    limit = flag_threshold(cal)
    return m, cal, out, limit, expected_flag_rate(out, limit)


def evaluate(table, accept, priors=None) -> dict:
    """Risk and automation; with `priors`, the class-wise rates are weighted by these class shares.
    detectable_risk: one-sided 95 % lower confidence bound of the risk."""
    wrong, y = table.wrong.values == 1, table.label.values
    if priors is None:
        k, n = int((accept & wrong).sum()), len(table)
        low = float(stats.beta.ppf(0.05, k, n - k + 1)) if k else 0.0
        return {"risk": k / n, "automation": float(accept.mean()), "detectable_risk": low}
    risk = auto = low = 0.0
    for c in range(3):
        m = y == c
        if m.any():
            k, n = int((accept & wrong)[m].sum()), int(m.sum())
            risk, auto = risk + priors[c] * k / n, auto + priors[c] * accept[m].mean()
            low += priors[c] * (stats.beta.ppf(0.05 / 3, k, n - k + 1) if k else 0.0)
    return {"risk": float(risk), "automation": float(auto), "detectable_risk": float(low)}


def record(base, table, accept, priors, alpha, rule, gate) -> dict:
    e = evaluate(table, accept, priors)
    return {**base, "alpha": alpha, "rule": rule, "risk": e["risk"], "violation": e["risk"] > alpha + 1e-12,
            "detectable": e["detectable_risk"] > alpha, "automation": e["automation"], "gate": gate}


def clean_and_label_shift(table, r, rules, base=None, alphas=ALPHAS, seed=SPLIT_SEED) -> list:
    """Rows of one resample: the held-out patients as they are, and 21 batches with other class shares."""
    _, cal, out, limit, rate = divide(table, r, seed)
    flag, rows = out.density.values < limit, []
    for j, pi in [(-1, None), *enumerate(PRIORS)]:
        if pi is not None and any(pi[c] > 0 and not (out.label.values == c).any() for c in range(3)):
            continue
        i = np.arange(len(out)) if pi is None else sample_batch(out.label, pi, BATCH, np.random.default_rng([r, j, 41]))
        tau = thresholds(cal, out.iloc[i].reset_index(drop=True), alphas, rules)
        gate = gate_fires(int(flag[i].sum()), len(i), rate)
        b = {**(base or {}), "resample": r, "scenario": "no_shift" if pi is None else "label_shift", "target": j}
        rows += [record(b, out, (out.conf.values >= tau[a][q]) & ~flag & (not gate), pi, a, q, gate) for a in alphas for q in rules]
    return rows


def summarize(runs, keys):
    """Mean over the targets of each resample, then mean and 95 % range over the resamples."""
    cols = ["risk", "violation", "detectable", "automation", "gate"]
    a = runs.groupby([*keys, "resample"])[cols].mean().reset_index()
    g = a.groupby(keys)
    out = g[cols].mean()
    out["automation_low"], out["automation_high"] = g.automation.quantile(0.025), g.automation.quantile(0.975)
    return out.reset_index()
