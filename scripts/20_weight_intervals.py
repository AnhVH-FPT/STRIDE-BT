#!/usr/bin/env python3
"""
20_weight_intervals.py - a stronger version of the comparison method, and paired tests of the proposed rule.

The comparison method `interval` covers every class weight up to the upper end of its interval [Si et al., ICLR 2024].
`interval_normalized` adds what every true weight vector satisfies: sum over the classes of (calibration share x weight)
= 1. The test then covers the worst case of the weighted risk over the box of intervals cut by this plane (its corners
are enumerated) and its largest weight, with the same test and the same division of delta as `exact`.
`interval_normalized_published`: the same with the division of delta of the published method. If the elimination
breaks down or the set is empty, nobody is accepted.

part figshare    the label-shift batches of step 8 (100 divisions x 21 class-share vectors, flag and gate, risk on the
                 held-out patients)
part simulation  the known-risk simulation of step 9 (observed and harder population, 10,000 repetitions, threshold
                 only = "certificate", and with flag and gate = "full")
part planning    the sample-size simulation of step 10 (observed population, alpha 0.02, batches of 100, every size)
part tests       paired tests of `exact` against every comparator on the same draws (parts figshare and simulation):
                 exact McNemar test on the violations, Wilcoxon signed-rank test on the automation, Holm adjustment
                 within each table. Figshare: one pair per batch, and per division (mean over its 21 batches).

Input:   outputs/results/patients.csv  (03_score_slices.py)
Output:  outputs/results/weight_intervals_figshare.parquet, weight_intervals_simulation.parquet,
         weight_intervals_planning.parquet, weight_intervals_summary.csv, paired_tests.csv, weight_intervals.json
Usage:   python scripts/20_weight_intervals.py [--parts figshare simulation planning tests] [--jobs 4]
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from src.certificate.label_shift import prior_polytope, weight_interval  # noqa: E402
from src.certificate.risk_test import accepted_errors, certify_exact, certify_priors, certify_weight_box  # noqa: E402
from src.certificate.stride import expected_flag_rate, flag_threshold, gate_fires, thresholds  # noqa: E402
from src.config import ALPHAS, BATCH, DELTA, DELTA_CONFUSION, DELTA_PRED, DELTA_RISK, N_RESAMPLES  # noqa: E402
from src.evaluation.patients import patient_table  # noqa: E402
from src.evaluation.planning import SIZES, answer, text  # noqa: E402
from src.evaluation.resampling import WRONG_WEIGHT, Population, class_counts  # noqa: E402
from src.evaluation.rules import divide, record  # noqa: E402
from src.evaluation.shifts import PRIORS, sample_batch  # noqa: E402
from src.paths import RESULTS  # noqa: E402
from src.utils.blocks import clear_blocks, run_blocks  # noqa: E402

LEVELS = {"": (0.05 / 12, DELTA_RISK), "_published": (DELTA / 13, DELTA / 13)}     # (interval level, test level)
RULES = ("exact", "grid", "interval", "interval_published", "em", "unweighted")
COMPARATORS = ("grid", "interval", "interval_published", "interval_normalized", "em", "unweighted", "known_priors")
N_SIM, N_REP = 10000, 2200


def normalized_corners(lo, hi, shares):
    """Corners of {w : lo <= w <= hi, sum_k shares_k w_k = 1}: two coordinates at a bound, the third from the plane."""
    out = []
    for j in range(3):
        o = [k for k in range(3) if k != j]
        for bits in itertools.product((0, 1), repeat=2):
            w = np.empty(3)
            for k, b in zip(o, bits):
                w[k] = hi[k] if b else lo[k]
            w[j] = (1.0 - sum(shares[k] * w[k] for k in o)) / shares[j]
            tol = 1e-9 * max(1.0, abs(hi[j]))
            if lo[j] - tol <= w[j] <= hi[j] + tol:
                w[j] = min(max(w[j], lo[j]), hi[j])
                out.append(w)
    return np.unique(np.round(np.array(out), 12), axis=0) if out else None


def interval_rules(cal, batch, err, n, shares, alphas):
    """Thresholds of interval, interval_published and their normalized versions; status of the intervals."""
    taus, status = {a: {} for a in alphas}, {}
    for suffix, (level, test) in LEVELS.items():
        w, st = weight_interval(cal.pred.values, cal.label.values, batch.pred.values, level)
        corners = None if w is None else normalized_corners(w[0], w[1], shares)
        status[f"interval{suffix}"] = st
        status[f"interval_normalized{suffix}"] = st if w is None else ("ok" if corners is not None else "set empty")
        for a in alphas:
            taus[a][f"interval{suffix}"] = certify_weight_box(err, n, a, test, None if w is None else w[1])
            taus[a][f"interval_normalized{suffix}"] = np.inf if corners is None else certify_exact(err, n, a, test, corners * shares[None, :], shares)
    return taus, status


# ------------------------------------------------------------------ figshare
def figshare_one(r, t):
    _, cal, out, limit, rate = divide(t, r)
    err, n = accepted_errors(cal.conf.values, cal.wrong.values, cal.label.values), len(cal)
    shares, flag, rows = np.bincount(cal.label, minlength=3) / n, out.density.values < limit, []
    for j, pi in enumerate(PRIORS):
        i = sample_batch(out.label, pi, BATCH, np.random.default_rng([r, j, 41]))
        batch = out.iloc[i].reset_index(drop=True)
        gate = gate_fires(int(flag[i].sum()), len(i), rate)
        tau, (iv, status) = thresholds(cal, batch, ALPHAS, RULES), interval_rules(cal, batch, err, n, shares, ALPHAS)
        for a in ALPHAS:
            for rule, x in {**tau[a], **iv[a], "known_priors": certify_priors(err, n, a, DELTA, pi, shares)}.items():
                rows.append({**record({"resample": r, "target": j}, out, (out.conf.values >= x) & ~flag & (not gate), pi, a, rule, gate),
                             "status": status.get(rule, "-")})
    return rows


# ------------------------------------------------------------------ simulation
def simulation_one(j, t, n_cal, n_out):
    name, i = ("observed", "harder")[j // N_SIM], j % N_SIM
    pop, rng = Population(t, WRONG_WEIGHT[name]), np.random.default_rng([20261216, i, int(name == "harder")])
    regimes = pop.regimes(n_cal / n_cal.sum())
    g = i % len(regimes)
    pi = np.asarray(regimes[g], float)
    cal = t.iloc[pop.draw(n_cal, rng)].reset_index(drop=True)
    out = t.iloc[pop.draw(n_out, rng)]
    batch = t.iloc[pop.draw(rng.multinomial(BATCH, pi / pi.sum()), rng)].reset_index(drop=True)
    limit = flag_threshold(cal)
    gate = gate_fires(int((batch.density.values < limit).sum()), BATCH, expected_flag_rate(out, limit))
    n, err = len(cal), accepted_errors(cal.conf.values, cal.wrong.values, cal.label.values)
    shares = np.bincount(cal.label, minlength=3) / n
    tau, (iv, status) = thresholds(cal, batch, ALPHAS, RULES), interval_rules(cal, batch, err, n, shares, ALPHAS)
    usual, rows = t.density.values >= limit, []
    for a in ALPHAS:
        for rule, x in {**tau[a], **iv[a], "known_priors": certify_priors(err, n, a, DELTA, pi / pi.sum(), shares)}.items():
            acc = pop.conf >= x
            for mode, m in (("certificate", acc), ("full", acc & usual & (not gate))):
                risk, auto = pop.rates(m, pi)
                rows.append({"population": name, "repetition": i, "regime": g, "alpha": a, "rule": rule, "mode": mode, "risk": risk,
                             "violation": risk > a + 1e-12, "automation": auto, "status": status.get(rule, "-")})
    return rows


# ------------------------------------------------------------------ planning
def planning_one(j, t):
    n, i, a = SIZES[j // N_REP], j % N_REP, 0.02
    pop, rng = Population(t, 1.0), np.random.default_rng([20261226, 0, n, 100, i])     # the draws of step 10
    regimes, n_cal = pop.regimes(), class_counts(pop.shares, n)
    g = i % len(regimes)
    pi = regimes[g]
    cal = t.iloc[pop.draw(n_cal, rng)].reset_index(drop=True)
    batch = t.iloc[pop.draw(rng.multinomial(100, pi), rng)].reset_index(drop=True)
    err, shares = accepted_errors(cal.conf.values, cal.wrong.values, cal.label.values), n_cal / n
    V = prior_polytope(cal.pred.values, cal.label.values, batch.pred.values, DELTA_PRED, DELTA_CONFUSION)[2]
    iv, status = interval_rules(cal, batch, err, n, shares, (a,))
    rows = []
    for rule, x in {"exact": certify_exact(err, n, a, DELTA_RISK, V, shares), **iv[a]}.items():
        risk, auto = pop.rates(pop.conf >= x, pi)
        rows.append({"population": "observed", "n_cal": n, "batch": 100, "repetition": i, "regime": g, "alpha": a, "rule": rule,
                     "risk": risk, "violation": risk > a + 1e-12, "automation": auto, "status": status.get(rule, "-")})
    return rows


# ------------------------------------------------------------------ tests
def holm(p):
    adj, run = np.zeros(len(p)), 0.0
    for r, i in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def paired(ref, other, unit):
    v_ref, v_cmp = ref.violation.values.astype(float), other.violation.values.astype(float)
    d_v, d_a = v_cmp - v_ref, other.automation.values - ref.automation.values
    b, c = int((d_v > 0).sum()), int((d_v < 0).sum())
    return {"unit": unit, "pairs": len(ref), "violation_exact": v_ref.mean(), "violation_comparator": v_cmp.mean(),
            "discordant_comparator_only": b, "discordant_exact_only": c, "automation_mean_difference": d_a.mean(),
            "nonzero_automation_differences": int((d_a != 0).sum()),
            "p_violation": stats.binomtest(b, b + c, 0.5).pvalue if b + c else np.nan,
            "p_automation": stats.wilcoxon(d_a).pvalue if np.any(d_a != 0) else np.nan}


def part_tests():
    rows = []
    F = pd.read_parquet(RESULTS / "weight_intervals_figshare.parquet")
    for a, g in F.groupby("alpha"):
        ref = g[g.rule == "exact"].set_index(["resample", "target"]).sort_index()
        for q in COMPARATORS:
            x = g[g.rule == q].set_index(["resample", "target"]).sort_index()
            rows.append({"table": "figshare", "population": "-", "mode": "full", "alpha": a, "comparator": q, **paired(ref, x, "batch")})
            rd, xd = (y.groupby(level="resample")[["violation", "automation"]].mean() for y in (ref, x))
            rows.append({"table": "figshare", "population": "-", "mode": "full", "alpha": a, "comparator": q, **paired(rd, xd, "division")})
    S = pd.read_parquet(RESULTS / "weight_intervals_simulation.parquet")
    for (p, m, a), g in S.groupby(["population", "mode", "alpha"]):
        ref = g[g.rule == "exact"].set_index("repetition").sort_index()
        for q in COMPARATORS:
            rows.append({"table": "simulation", "population": p, "mode": m, "alpha": a, "comparator": q,
                         **paired(ref, g[g.rule == q].set_index("repetition").sort_index(), "repetition")})
    T = pd.DataFrame(rows)
    for col in ("p_violation", "p_automation"):
        T[f"{col}_holm"] = np.nan
        for _, g in T.groupby(["table", "unit"]):
            ok = g[col].notna()
            if ok.any():
                T.loc[g.index[ok], f"{col}_holm"] = holm(g.loc[ok, col].values)
    T.to_csv(RESULTS / "paired_tests.csv", index=False)
    show = T[(T.unit != "division") & ((T.table == "figshare") | ((T.population == "observed") & (T["mode"] == "certificate")))]
    print(show[["table", "alpha", "comparator", "discordant_exact_only", "discordant_comparator_only", "p_violation_holm",
                "automation_mean_difference", "p_automation_holm"]].to_string(index=False))


def status_share(g):
    st = g.status.astype(str)
    return {"pivot_failure": float((st == "pivot").mean()), "empty_interval": float((st == "empty").mean()), "set_empty": float((st == "set empty").mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", choices=["figshare", "simulation", "planning", "tests"], default=["figshare", "simulation", "planning", "tests"])
    ap.add_argument("--jobs", type=int, default=4, help="parallel processes")
    a = ap.parse_args()
    t = patient_table()
    f = RESULTS / "weight_intervals.json"
    res = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    risk = PRIORS @ np.array([t.wrong[t.label == c].mean() for c in range(3)])
    hard = {al: risk > al for al in ALPHAS}
    summary = pd.read_csv(RESULTS / "weight_intervals_summary.csv").to_dict("records") if (RESULTS / "weight_intervals_summary.csv").exists() else []
    if "figshare" in a.parts:
        F = run_blocks("weight_intervals_figshare", N_RESAMPLES, figshare_one, (t,), block=4, jobs=a.jobs)
        F.to_parquet(RESULTS / "weight_intervals_figshare.parquet", index=False)
        clear_blocks("weight_intervals_figshare")
        summary = [s for s in summary if s["design"] != "figshare"]
        for (al, q), g in F.groupby(["alpha", "rule"]):
            for part, keep in (("all", np.ones(len(PRIORS), bool)), ("nontrivial", hard[al])):
                x = g[keep[g.target.values]]
                summary.append({"design": "figshare", "alpha": al, "rule": q, "vectors": part, "violation": x.violation.mean(),
                                "automation": x.automation.mean(), **status_share(x)})
    if "simulation" in a.parts:
        _, cal, out, _, _ = divide(t, 0)
        counts = [np.bincount(x.label, minlength=3) for x in (cal, out)]
        S = run_blocks("weight_intervals_simulation", 2 * N_SIM, simulation_one, (t, *counts), block=500, jobs=a.jobs)
        S.to_parquet(RESULTS / "weight_intervals_simulation.parquet", index=False)
        clear_blocks("weight_intervals_simulation")
        summary = [s for s in summary if s["design"] != "simulation"]
        for (p, al, q, m), g in S.groupby(["population", "alpha", "rule", "mode"]):
            summary.append({"design": "simulation", "population": p, "alpha": al, "rule": q, "mode": m, "violation": g.violation.mean(),
                            "worst_regime_violation": g.groupby("regime").violation.mean().max(), "automation": g.automation.mean(), **status_share(g)})
    if "planning" in a.parts:
        P = run_blocks("weight_intervals_planning", len(SIZES) * N_REP, planning_one, (t,), block=1100, jobs=a.jobs)
        P.to_parquet(RESULTS / "weight_intervals_planning.parquet", index=False)
        clear_blocks("weight_intervals_planning")
        g = P.groupby(["rule", "n_cal"])
        C = g.agg(automation=("automation", "mean"), violation=("violation", "mean")).reset_index()
        C["worst_violation"] = P.groupby(["rule", "n_cal", "regime"]).violation.mean().groupby(["rule", "n_cal"]).max().values
        summary = [s for s in summary if s["design"] != "planning"]
        summary += [{"design": "planning", "alpha": 0.02, **x} for x in C.to_dict("records")]
        res["planning_endpoints"] = {q: text(answer(x)) for q, x in C.groupby("rule")}
        print(C[C.n_cal == 800].round(3).to_string(index=False))
        print("patients needed:", res["planning_endpoints"])
    if summary:
        T = pd.DataFrame(summary)
        T.to_csv(RESULTS / "weight_intervals_summary.csv", index=False)
        q = T[(T.design == "figshare") & (T.alpha == 0.05)]
        if len(q):
            print(q.pivot(index="rule", columns="vectors", values=["violation", "automation"]).round(3).to_string())
        q = T[(T.design == "simulation") & (T.alpha == 0.05) & (T.population == "observed") & (T["mode"] == "certificate")]
        if len(q):
            print(q[["rule", "worst_regime_violation", "automation", "pivot_failure"]].round(3).to_string(index=False))
    if "tests" in a.parts:
        part_tests()
    f.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
