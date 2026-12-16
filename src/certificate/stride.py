"""
stride.py - the STRIDE-BT decision for an unlabeled batch of patients.

Both inputs are tables with one row per patient and the columns
    p0, p1, p2   class probabilities of any classifier
    density      how typical the image is (higher = more typical); only its order matters
The calibration table also needs `label` (0, 1, 2). The patients must not have been used to train the classifier.

  1. FLAG    density below the 5 % quantile of the calibration patients: the image looks unusual.
  2. GATE    if clearly more patients of the batch are flagged than expected, the whole batch goes to the reader.
  3. ACCEPT  probability of the predicted class >= tau_hat, the threshold certified for this batch.
     DEFER   everything else: a radiologist reads the case.
Labels of the batch are never needed. Guarantee under label shift: with probability at least 1 - delta, the share of
patients that are accepted and wrong is at most alpha. Flag and gate only remove acceptances, so they keep it.
"""
import numpy as np
import pandas as pd
from scipy import stats

from src.certificate import label_shift as ls
from src.certificate import risk_test as rt
from src.config import DELTA, DELTA_CONFUSION, DELTA_PRED, DELTA_RISK, FLAG_QUANTILE, GATE_LEVEL

P = ["p0", "p1", "p2"]
GRID = ls.simplex_grid(0.02)
# exact: proposed. The others are comparison rules.
RULES = ("exact", "grid", "interval", "interval_published", "em", "unweighted")


def add_prediction(df: pd.DataFrame) -> pd.DataFrame:
    """Adds pred, conf (probability of the predicted class) and, if labels exist, wrong."""
    p, out = df[P].values, df.copy()
    out["pred"], out["conf"] = p.argmax(1), p.max(1)
    if "label" in out:
        out["wrong"] = (out.pred.values != out.label.values).astype(int)
    return out


def polytope(cal, batch) -> tuple:
    return ls.prior_polytope(cal.pred.values, cal.label.values, batch.pred.values, DELTA_PRED, DELTA_CONFUSION)


def thresholds(cal: pd.DataFrame, batch: pd.DataFrame, alphas, rules=RULES) -> dict:
    """{alpha: {rule: tau_hat}}. Tables from add_prediction; the labels of `batch` are not read.

    exact               worst case over all class shares that fit the batch (src/certificate/label_shift.prior_polytope)
    grid                the same set checked on a grid, every point with its own bound (a heuristic)
    interval            class-weight intervals of Si et al. (ICLR 2024), with the same division of delta as `exact`
    interval_published  the same with the division of delta of their paper
    em                  class shares estimated by EM, treated as if they were exact (no guarantee)
    unweighted          ignores label shift"""
    n, y, pred = len(cal), cal.label.values, cal.pred.values
    ps, err = np.bincount(y, minlength=3) / n, rt.accepted_errors(cal.conf.values, cal.wrong.values, y)
    A, b, V = polytope(cal, batch)
    f = {"exact": lambda a: rt.certify_exact(err, n, a, DELTA_RISK, V, ps),
         "unweighted": lambda a: rt.certify_priors(err, n, a, DELTA, ps, ps)}
    if "grid" in rules:
        inside = np.vstack([GRID[(GRID @ A.T <= b + 1e-12).all(1)], V])
        f["grid"] = lambda a: rt.certify_priors(err, n, a, DELTA_RISK, inside, ps)
    if "interval" in rules:                                                     # 12 intervals in total
        w = ls.weight_upper(pred, y, batch.pred.values, 0.05 / 12)
        f["interval"] = lambda a: rt.certify_weight_box(err, n, a, DELTA_RISK, w)
    if "interval_published" in rules:
        wp = ls.weight_upper(pred, y, batch.pred.values, DELTA / 13)
        f["interval_published"] = lambda a: rt.certify_weight_box(err, n, a, DELTA / 13, wp)
    if "em" in rules:
        lg = [np.log(np.clip(t[P].values, 1e-12, 1)) for t in (cal, batch)]
        em = ls.em_priors(ls.apply_bcts(lg[1], ls.fit_bcts(lg[0], y)), ps)
        f["em"] = lambda a: rt.certify_priors(err, n, a, DELTA, em, ps)
    return {a: {r: f[r](a) for r in rules} for a in alphas}


def flag_threshold(cal) -> float:
    return float(np.quantile(cal.density.values, FLAG_QUANTILE))


def expected_flag_rate(held_out, threshold: float) -> float:
    """Upper confidence bound of the flag rate on typical patients that were not used for calibration."""
    k, n = int((held_out.density.values < threshold).sum()), len(held_out)
    return 1.0 if k >= n else float(stats.beta.ppf(1 - GATE_LEVEL, k + 1, n - k))


def gate_fires(n_flagged: int, n: int, flag_rate: float) -> bool:
    """True if this many flagged patients are implausible for a typical batch."""
    return bool(n_flagged > stats.binom.ppf(1 - GATE_LEVEL, n, flag_rate))


def decide(cal: pd.DataFrame, batch: pd.DataFrame, alpha: float, held_out: pd.DataFrame | None = None):
    """One decision per patient of the batch. `held_out`: typical patients for the gate (default: the calibration
    patients, for which the expected flag rate is FLAG_QUANTILE). Returns the table and a summary."""
    cal, out = add_prediction(cal), add_prediction(batch.drop(columns="label", errors="ignore"))
    tau, limit = thresholds(cal, out, (alpha,), ("exact",))[alpha]["exact"], flag_threshold(cal)
    flag = out.density.values < limit
    gate = gate_fires(int(flag.sum()), len(out), expected_flag_rate(cal if held_out is None else held_out, limit))
    accept = (out.conf.values >= tau) & ~flag & (not gate)
    out["decision"] = np.where(flag, "FLAG", np.where(accept, "ACCEPT", "DEFER"))
    out["reason"] = np.where(flag, "unusual image", np.where(accept, "confidence above the certified threshold",
                             "batch gate: too many unusual images" if gate else "confidence below the certified threshold"))
    V = polytope(cal, out)[2]
    info = {"alpha": alpha, "tau_hat": tau, "n_calibration": len(cal), "n_batch": len(out), "gate_fired": gate,
            "share": {d: float((out.decision == d).mean()) for d in ("ACCEPT", "DEFER", "FLAG")},
            "possible_class_shares": {f"class{c}": [round(abs(float(x)), 3) for x in (V[:, c].min(), V[:, c].max())] for c in range(3)}}
    return out, info
