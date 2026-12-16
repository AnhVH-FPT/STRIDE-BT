"""
resampling.py - simulations with a KNOWN true risk (scripts 09 and 10).

The 233 patients are treated as the whole population. Calibration patients and batches are drawn from it with
replacement, so the true risk of every threshold can be computed exactly.
Harder / easier populations: wrongly classified patients are drawn 3 times / half as often within their class.
"""
import numpy as np

from src.evaluation.shifts import PRIORS

WRONG_WEIGHT = {"observed": 1.0, "harder": 3.0, "easier": 0.5}


class Population:
    def __init__(self, table, wrong_weight: float = 1.0):
        self.y, self.wrong, self.conf = table.label.values, table.wrong.values, table.conf.values
        self.idx = [np.flatnonzero(self.y == c) for c in range(3)]
        p = [np.where(self.wrong[g] == 1, wrong_weight, 1.0) for g in self.idx]
        self.prob = [q / q.sum() for q in p]
        self.shares = np.bincount(self.y, minlength=3) / len(self.y)

    def regimes(self, shares=None):
        """Target class shares: no shift, then the 21 shifted ones."""
        return [self.shares if shares is None else shares, *PRIORS]

    def draw(self, counts, rng):
        return np.concatenate([rng.choice(self.idx[c], counts[c], p=self.prob[c]) for c in range(3) if counts[c] > 0])

    def rates(self, accept, priors):
        """True joint risk and true automation for target class shares `priors`."""
        bad = accept & (self.wrong == 1)
        risk = sum(priors[c] * float((self.prob[c] * bad[g]).sum()) for c, g in enumerate(self.idx))
        return risk, sum(priors[c] * float((self.prob[c] * accept[g]).sum()) for c, g in enumerate(self.idx))

    def error(self):
        return self.rates(np.ones(len(self.y), bool), self.shares)[0]


def class_counts(shares, n: int) -> np.ndarray:
    """Whole numbers of patients per class that add up to n."""
    k = np.floor(shares * n).astype(int)
    k[np.argsort(k - shares * n)[: n - k.sum()]] += 1
    return k
