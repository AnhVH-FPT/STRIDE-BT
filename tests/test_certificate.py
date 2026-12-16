"""
Tests of the certificate on made-up numbers. No data and no GPU needed.
Usage:  python -m pytest tests
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from src.certificate import label_shift as ls  # noqa: E402
from src.certificate import risk_test as rt  # noqa: E402
from src.certificate.stride import P, add_prediction, decide, thresholds  # noqa: E402
from src.evaluation.shifts import PRIORS  # noqa: E402

SOURCE = np.array([0.35, 0.38, 0.27])


def patients(n, shares, rng):
    """A classifier with about 10 % wrong patients; class 2 is the most difficult one."""
    y = rng.choice(3, n, p=shares)
    z = rng.normal(0, 1, (n, 3))
    z[np.arange(n), y] += rng.normal(np.array([4.0, 3.5, 2.5])[y], 1.0)
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    return pd.DataFrame({"pid": np.arange(n).astype(str), "label": y, **{c: p[:, j] for j, c in enumerate(P)}, "density": rng.normal(0, 1, n)})


@pytest.fixture(scope="module")
def population():
    return add_prediction(patients(200_000, [1 / 3] * 3, np.random.default_rng(1)))


def true_risk(pop, tau, shares):
    bad = (pop.conf.values >= tau) & (pop.wrong.values == 1)
    return sum(shares[c] * bad[pop.label.values == c].mean() for c in range(3))


def test_pvalue_increases_with_risk():
    r = np.linspace(0, 1, 401)
    for n in (60, 187, 800):
        for a in (0.02, 0.05):
            assert (np.diff(rt.hb_pvalue(r, n, a)) >= -1e-12).all()


def test_supremum_over_the_bound():
    """hb_pvalue_sup is never below the p-value at any bound B, and is close to the largest one."""
    rng = np.random.default_rng(2)
    for _ in range(200):
        n, a, b = int(rng.choice([187, 400, 800])), float(rng.choice([0.02, 0.05])), float(rng.uniform(1, 8))
        x, g = float(rng.uniform(0, n * a)), np.linspace(1, b, 4001)
        dense, sup = float(rt.hb_pvalue(x / n / g, n, a / g).max()), float(rt.hb_pvalue_sup([x], n, a, b)[0])
        assert dense - 1e-9 <= sup < dense + 5e-3


def test_equal_weights_give_the_plain_certificate(population):
    for seed in range(20):
        c = population.sample(300, random_state=seed)
        err, ps = rt.accepted_errors(c.conf, c.wrong, c.label), np.bincount(c.label, minlength=3) / 300
        assert rt.certify(c.conf, c.wrong, 0.05, 0.1) == rt.certify_priors(err, 300, 0.05, 0.1, ps, ps)


def test_vertices_give_the_worst_case(population):
    """No point inside the polytope has a larger weighted risk or a larger weight than the vertices."""
    grid, inside = ls.simplex_grid(0.005), 0
    for seed in range(30):
        rng = np.random.default_rng(seed)
        c = add_prediction(patients(300, SOURCE, rng))
        b = add_prediction(patients(100, PRIORS[seed % 21], rng))
        A, h, V = ls.prior_polytope(c.pred, c.label, b.pred, 0.025, 0.025)
        g = grid[(grid @ A.T <= h + 1e-12).all(1)]
        inside += len(g)
        ps, err = np.bincount(c.label, minlength=3) / 300, rt.accepted_errors(c.conf, c.wrong, c.label)
        if len(g):
            assert ((err @ (g / ps).T).max(1) <= (err @ (V / ps).T).max(1) + 1e-9).all()
            assert (g / ps).max() <= (V / ps).max() + 1e-9
    assert inside > 0


def test_polytope_contains_the_true_shares():
    rng, hits = np.random.default_rng(3), []
    for _ in range(400):
        pi = rng.dirichlet(np.ones(3))
        c, b = add_prediction(patients(200, SOURCE, rng)), add_prediction(patients(100, pi, rng))
        A, h, _ = ls.prior_polytope(c.pred, c.label, b.pred, 0.025, 0.025)
        hits.append((A @ pi <= h + 1e-9).all())
    assert np.mean(hits) >= 0.95


def test_risk_stays_below_the_target(population):
    """The guarantee itself: the true risk exceeds alpha in at most 10 % of the repetitions."""
    rng, bad, accepted = np.random.default_rng(4), [], []
    for i in range(300):
        pi = PRIORS[i % 21]
        c, b = add_prediction(patients(800, SOURCE, rng)), add_prediction(patients(100, pi, rng))
        tau = thresholds(c, b, (0.05,), ("exact",))[0.05]["exact"]
        bad.append(true_risk(population, tau, pi) > 0.05)
        accepted.append(np.isfinite(tau))
    assert np.mean(bad) <= 0.10
    assert np.mean(accepted) > 0.5                      # the rule is not trivially safe


def test_decide_does_not_need_batch_labels():
    rng = np.random.default_rng(5)
    c, b = patients(800, SOURCE, rng), patients(100, [0.6, 0.2, 0.2], rng)
    x, info = decide(c, b, 0.05)
    y, _ = decide(c, b.drop(columns="label"), 0.05)
    assert x.equals(y) and set(x.decision) <= {"ACCEPT", "DEFER", "FLAG"} and len(x) == 100
    assert (x.conf[x.decision == "ACCEPT"] >= info["tau_hat"]).all()


def test_gate_sends_an_unusual_batch_to_the_reader():
    rng = np.random.default_rng(6)
    c, b = patients(800, SOURCE, rng), patients(100, SOURCE, rng)
    b["density"] -= 2.0
    out, info = decide(c, b, 0.05)
    assert info["gate_fired"] and not (out.decision == "ACCEPT").any()
