"""
risk_test.py - which acceptance threshold has a certified risk?

A patient is accepted when its confidence score is at least tau. The controlled quantity is the JOINT risk
    R(tau) = P(the patient is accepted AND the automatic label is wrong).
For every tau the null hypothesis "R(tau) > alpha" is tested with a Hoeffding-Bentkus p-value [Bates et al., J. ACM 2021].
The tests run from the strictest threshold downwards and stop at the first one that is not rejected (fixed-sequence
testing, Learn-then-Test [Angelopoulos et al., Ann. Appl. Stat. 2025]), so P(R(tau_hat) <= alpha) >= 1 - delta.

With class weights w_y the risk of a target population with other class shares is tested. Losses are then bounded by
B = max w_y and are rescaled to [0, 1].
"""
import numpy as np
from scipy import stats

from src.config import CLASSES

K = len(CLASSES)
TAUS = np.append(np.linspace(1 / 3, 1.0, 301), np.inf)      # fixed grid; inf = accept nobody


def hb_pvalue(r_hat, n: int, alpha) -> np.ndarray:
    """P-value for "risk > alpha" given the mean r_hat of n losses in [0, 1]. Arrays broadcast."""
    a = np.clip(np.asarray(r_hat, float), 0, 1)
    b = np.broadcast_to(np.asarray(alpha, float), a.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = np.where(a > 0, a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b)), np.log(1 / (1 - b)))
    hoeffding = np.where(a >= b, 1.0, np.exp(-n * kl))
    bentkus = np.e * stats.binom.cdf(np.ceil(n * a), n, b)
    return np.minimum(np.minimum(hoeffding, bentkus), 1.0)


def hb_pvalue_sup(x, n: int, alpha: float, b_max: float) -> np.ndarray:
    """Largest p-value over every loss bound B in [1, b_max], for weighted loss sums x.

    b_max is estimated from the data, and the p-value is not monotone in B because of the rounding in the Bentkus term.
    Between two jumps of ceil(x / B) the p-value increases with B, so only the right ends of these segments matter."""
    x = np.asarray(x, float)
    u, inv = np.unique(x, return_inverse=True)
    out = np.asarray(hb_pvalue(u / n / b_max, n, alpha / b_max), float).copy()
    for i, v in enumerate(u):
        if v / n >= alpha:
            out[i] = 1.0
            continue
        k = np.arange(np.ceil(v / b_max) + 1, np.ceil(v) + 1)
        if len(k):
            a, b = (k - 1) / n, alpha * (k - 1) / v
            hoeffding = np.exp(-n * (a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))))
            out[i] = max(out[i], float(np.minimum(hoeffding, np.e * stats.binom.cdf(k, n, b)).max()))
    return np.minimum(out, 1.0)[inv]


def accepted_errors(score, wrong, y) -> np.ndarray:
    """[len(TAUS), K]: number of accepted and wrong calibration patients of each class, for every threshold."""
    a = (np.asarray(score)[None, :] >= TAUS[:, None]) * np.asarray(wrong)[None, :]
    return np.stack([a[:, np.asarray(y) == c].sum(1) for c in range(K)], 1).astype(float)


def lowest_certified(rejected, taus=TAUS) -> float:
    """Fixed-sequence testing: go down from the largest tau and stop at the first hypothesis that is not rejected."""
    best = np.inf
    for j in range(len(taus) - 1, -1, -1):
        if not rejected[j]:
            break
        best = taus[j]
    return float(best)


def certify(score, wrong, alpha: float, delta: float, taus=TAUS) -> float:
    """Plain certificate without label shift."""
    s, e, taus = np.asarray(score), np.asarray(wrong, float), np.asarray(taus)
    risk = ((s[None, :] >= taus[:, None]) * e[None, :]).sum(1) / len(s)
    return lowest_certified(hb_pvalue(risk, len(s), alpha) <= delta, taus)


def certify_priors(errors, n: int, alpha: float, delta: float, priors, cal_shares) -> float:
    """Weighted certificate for given target class shares. Several rows in `priors`: all of them must be certified."""
    w = np.atleast_2d(np.asarray(priors, float)) / np.asarray(cal_shares, float)[None, :]
    b = w.max(1)
    return lowest_certified((hb_pvalue((errors @ w.T) / n / b[None, :], n, alpha / b[None, :]) <= delta).all(1))


def certify_exact(errors, n: int, alpha: float, delta: float, vertices, cal_shares) -> float:
    """The proposed certificate: the worst case over a whole polytope of target class shares.

    The weighted risk is linear in the class shares, so its maximum is reached at a vertex. One bound B covers the whole
    polytope, and hb_pvalue_sup makes the test valid for every smaller bound as well."""
    w = np.atleast_2d(np.asarray(vertices, float)) / np.asarray(cal_shares, float)[None, :]
    return lowest_certified(hb_pvalue_sup((errors @ w.T).max(1), n, alpha, max(float(w.max()), 1.0)) <= delta)


def certify_weight_box(errors, n: int, alpha: float, delta: float, w_upper) -> float:
    """Comparison method: the same test at the upper ends of the class-weight intervals."""
    if w_upper is None:
        return float(np.inf)
    return lowest_certified(hb_pvalue_sup(errors @ w_upper, n, alpha, max(float(w_upper.max()), 1.0)) <= delta)
