"""
label_shift.py - what are the class shares of an unlabeled batch?

Assumption (label shift): the images of each class look the same in the calibration data and in the batch; only the
class shares differ.

  em_priors        point estimate: EM [Saerens et al., Neural Comput. 2002] on probabilities calibrated by bias-corrected
                   temperature scaling [Alexandari et al., ICML 2020]. No finite-sample guarantee.
  prior_polytope   proposed: a set that contains the true class shares with probability >= 1 - delta_pred - delta_confusion
  weight_interval  comparison method: class-weight intervals of [Si et al., PAC Prediction Sets Under Label Shift, ICLR 2024]
                   (weight_upper: their upper ends)
"""
from itertools import combinations

import numpy as np
from scipy import stats
from scipy.optimize import minimize

from src.config import CLASSES

K = len(CLASSES)


# ------------------------------------------------------------------ point estimate
def _log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def fit_bcts(log_probs, y) -> np.ndarray:
    """One temperature and one bias per class, fitted on the labeled calibration patients."""
    def nll(p):
        return -_log_softmax(log_probs / np.exp(p[0]) + p[1:])[np.arange(len(y)), y].mean() + 1e-4 * (p[1:] ** 2).sum()
    r = minimize(nll, np.zeros(K + 1), method="L-BFGS-B")
    return np.concatenate([[np.exp(r.x[0])], r.x[1:]])


def apply_bcts(log_probs, params) -> np.ndarray:
    return np.exp(_log_softmax(log_probs / params[0] + params[1:]))


def em_priors(probs, cal_shares, iters: int = 1000, tol: float = 1e-8) -> np.ndarray:
    ps = np.asarray(cal_shares, float)
    pt = ps.copy()
    for _ in range(iters):
        q = probs * (pt / ps)
        new = (q / q.sum(1, keepdims=True)).mean(0)
        converged = np.abs(new - pt).sum() < tol
        pt = new
        if converged:
            break
    return pt


# ------------------------------------------------------------------ confidence sets
def clopper_pearson(k, n, level):
    """Two-sided exact binomial interval with miscoverage `level`. Arrays broadcast."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    lo = np.where(k > 0, stats.beta.ppf(level / 2, k, n - k + 1), 0.0)
    hi = np.where(k < n, stats.beta.ppf(1 - level / 2, k + 1, n - k), 1.0)
    return np.nan_to_num(lo, nan=0.0), np.nan_to_num(hi, nan=1.0)


def prior_polytope(cal_pred, cal_y, batch_pred, delta_pred: float, delta_confusion: float):
    """Finite-sample confidence set of the class shares pi of the batch.

    With C[k, j] = P(predicted k | class j) and q[k] = P(predicted k) in the batch, label shift gives q = C pi. Exact
    binomial intervals for every q[k] and C[k, j] (Bonferroni) turn this into linear inequalities:
        sum_j C_low[k, j] pi_j <= q_high[k]    and    sum_j C_high[k, j] pi_j >= q_low[k].
    Returns (A, b, vertices) with A pi <= b. If the set is empty (label shift is rejected), all class shares are allowed."""
    cal_pred, cal_y, batch_pred = map(np.asarray, (cal_pred, cal_y, batch_pred))
    q_lo, q_hi = clopper_pearson(np.bincount(batch_pred, minlength=K), len(batch_pred), delta_pred / K)
    conf = np.zeros((K, K))
    np.add.at(conf, (cal_pred, cal_y), 1)
    c_lo, c_hi = clopper_pearson(conf, np.broadcast_to(np.bincount(cal_y, minlength=K), (K, K)), delta_confusion / K ** 2)
    A = np.vstack([c_lo, -c_hi, -np.eye(K)])
    b = np.concatenate([q_hi, -q_lo, np.zeros(K)])
    found = []
    for rows in combinations(range(len(A)), K - 1):         # a vertex = K - 1 active inequalities and sum(pi) = 1
        M = np.vstack([A[list(rows)], np.ones(K)])
        if abs(np.linalg.det(M)) < 1e-12:
            continue
        v = np.linalg.solve(M, np.concatenate([b[list(rows)], [1.0]]))
        if (A @ v <= b + 1e-9).all():
            found.append(np.clip(v, 0, 1))
    if not found:
        return A, b, np.eye(K)
    V = np.unique(np.round(np.array(found), 12), axis=0)
    return A, b, V / V.sum(1, keepdims=True)


def simplex_grid(step: float) -> np.ndarray:
    """Regular grid of class shares (three classes)."""
    g = np.arange(0, 1 + 1e-9, step)
    return np.clip(np.array([(a, c, 1 - a - c) for a in g for c in g if a + c <= 1 + 1e-9]), 0, 1)


def weight_interval(cal_pred, cal_y, batch_pred, level: float):
    """Class-weight intervals: exact binomial intervals for the joint confusion matrix and the batch shares, then
    Gaussian elimination with interval arithmetic. Returns ((lower, upper), "ok"), or (None, "pivot") if a pivot interval
    reaches zero, or (None, "empty") if an interval is empty."""
    conf = np.zeros((K, K))
    np.add.at(conf, (np.asarray(cal_pred), np.asarray(cal_y)), 1)
    L, U = clopper_pearson(conf, np.full((K, K), len(cal_y)), level)
    ql, qu = clopper_pearson(np.bincount(batch_pred, minlength=K), np.full(K, len(batch_pred)), level)
    L, U = np.column_stack([L, ql]), np.column_stack([U, qu])
    for k in range(K - 1):
        if L[k, k] <= 0:
            return None, "pivot"
        for i in range(k + 1, K):
            for j in range(k + 1, K + 1):
                p = [a * b / c for a in (L[i, k], U[i, k]) for b in (L[k, j], U[k, j]) for c in (L[k, k], U[k, k])]
                L[i, j], U[i, j] = L[i, j] - max(p), U[i, j] - min(p)
    if min(L[k, k] for k in range(K)) <= 0:
        return None, "pivot"
    lo, hi = np.zeros(K), np.zeros(K)
    for i in range(K - 1, -1, -1):
        s_lo = s_hi = 0.0
        for j in range(i + 1, K):
            p = [a * b for a in (L[i, j], U[i, j]) for b in (lo[j], hi[j])]
            s_lo, s_hi = s_lo + min(p), s_hi + max(p)
        n_lo, n_hi = L[i, K] - s_hi, U[i, K] - s_lo
        lo[i] = max(0.0, min(n_lo / L[i, i], n_lo / U[i, i]))
        hi[i] = max(n_hi / L[i, i], n_hi / U[i, i])
        if hi[i] < lo[i]:
            return None, "empty"
    return (lo, hi), "ok"


def weight_upper(cal_pred, cal_y, batch_pred, level: float):
    """Upper ends of the class-weight intervals (weight_interval); None if the elimination breaks down."""
    w = weight_interval(cal_pred, cal_y, batch_pred, level)[0]
    return None if w is None else w[1]
