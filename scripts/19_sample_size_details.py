#!/usr/bin/env python3
"""
19_sample_size_details.py - how robust is the answer of step 10 ("about 800 calibration patients")?

part precision  Monte Carlo precision of every cell of step 10: automation with a 95 % interval (stratified by the 22
                class-share regimes), worst-regime violation with a parametric bootstrap interval of the maximum, and the
                worst-regime automation.
part scores     step 10 again (observed population, batches of 100, every size, 2,200 repetitions) with two other sets
                of patient scores: the official folds with seeds 0-2 only, and the folds grouped by patient group
                (02_train.py --split root, seeds 0-2). Same random numbers as step 10.
part frontier   closed-form planning frontier of the Hoeffding-Bentkus test: the smallest calibration size whose p-value
                is at most delta_r = 0.05 when there is no accepted wrong patient (n0), or when a share eps of the
                calibration patients is accepted and wrong, every error carrying the largest weight B. Then compared
                (not fitted) with the simulation: B* recomputed on the draws of step 10, and on 220 draws per size of
                each of the 200 bootstrap populations of step 10.
part disjoint   step 10 with batches that share no patient group with the calibration sample. The calibration sample is
                drawn as in step 10; the batch is drawn only from patients whose group is not in it. A repetition is
                infeasible when a class of the batch has no patient left. Three score sets as in part scores, plus the
                bootstrap of step 10 on the grouped-fold scores (--bootstrap 200; slow).

Input:   outputs/results/patients.csv, sample_size_runs.parquet, sample_size_bootstrap.csv (10_sample_size.py, both
         parts), outputs/runs/patient and outputs/runs/root (02_train.py)
Output:  outputs/results/sample_size_precision.csv, sample_size_scores.csv, sample_size_frontier.csv,
         sample_size_frontier_check.csv, sample_size_frontier_bootstrap.csv, sample_size_disjoint.csv,
         sample_size_disjoint_bootstrap.csv, sample_size_details.json
Usage:   python scripts/19_sample_size_details.py [--parts precision scores frontier disjoint] [--bootstrap 200] [--jobs 4]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from src.certificate.label_shift import prior_polytope  # noqa: E402
from src.certificate.risk_test import TAUS, accepted_errors, certify_priors, hb_pvalue_sup, lowest_certified  # noqa: E402
from src.certificate.stride import thresholds  # noqa: E402
from src.config import DELTA, DELTA_CONFUSION, DELTA_PRED, DELTA_RISK  # noqa: E402
from src.evaluation.patients import patient_table, root_split_table  # noqa: E402
from src.evaluation.planning import ALPHAS, SIZES, answer, bootstrap_population, one_bootstrap, repetition, text  # noqa: E402
from src.evaluation.resampling import Population, class_counts  # noqa: E402
from src.paths import RESULTS  # noqa: E402
from src.utils.blocks import clear_blocks, run_blocks  # noqa: E402

N_REP, N_BOOT, Z = 2200, 2000, 1.959963984540054
KEY = ["population", "alpha", "batch", "rule", "n_cal"]
# cells are processed in this order, so the bootstrap intervals use the same random numbers on every run
ORDER = {"population": ["observed", "harder", "easier"], "rule": ["exact", "grid", "interval", "interval_published", "known_priors", "unweighted", "em"]}
SORT_NAME = {"observed": "figshare", "harder": "hard", "easier": "easy", "exact": "w_exact", "grid": "w_finite", "interval": "w_ge",
             "interval_published": "w_ge_pub", "em": "w_em", "unweighted": "unweighted", "known_priors": "known_priors"}
FRONTIER_ALPHAS, FRONTIER_B, FRONTIER_EPS, N_MAX = (0.02, 0.03, 0.05), (1.0, 1.5, 2.0, 3.0, 4.0), (0.0, 0.001, 0.002, 0.005), 20000
DISJOINT_RULES = ("exact", "grid", "unweighted", "known_priors")


def summarize(R):
    """Mean automation and violation of every cell, worst-regime violation and worst-regime automation."""
    g = R.groupby(KEY)
    S = g.agg(automation=("automation", "mean"), violation=("violation", "mean"))
    S["worst_violation"] = R.groupby([*KEY, "regime"]).violation.mean().groupby(KEY).max()
    S["worst_regime_automation"] = R.groupby([*KEY, "regime"]).automation.mean().groupby(KEY).min()
    return S.reset_index()


def endpoints(S):
    return {" | ".join(map(str, k)): text(answer(g)) for k, g in S.groupby(["population", "alpha", "batch", "rule"])}


# ------------------------------------------------------------------ precision
def cell_stats(g, rng):
    reg = np.sort(g.regime.unique())
    k = np.array([g.violation.values[g.regime.values == q].sum() for q in reg], float)
    n = np.array([(g.regime.values == q).sum() for q in reg], float)
    am = np.array([g.automation.values[g.regime.values == q].mean() for q in reg])
    se_r = np.sqrt(np.array([g.automation.values[g.regime.values == q].var(ddof=1) for q in reg]) / n)
    se = np.sqrt(np.sum(se_r ** 2)) / len(reg)
    p = k / n
    bmax = rng.binomial(n.astype(int)[None, :], p[None, :], size=(N_BOOT, len(reg))).astype(float) / n
    bmin = rng.normal(am[None, :], se_r[None, :], size=(N_BOOT, len(reg))).min(1)
    q = lambda x: [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]  # noqa: E731
    return {"automation": am.mean(), "automation_ci": [float(am.mean() - Z * se), float(am.mean() + Z * se)], "violation": k.sum() / n.sum(),
            "worst_violation": p.max(), "worst_violation_ci": q(bmax.max(1)), "worst_regime_automation": am.min(),
            "worst_regime_automation_ci": q(bmin)}


def part_precision(res):
    f = RESULTS / "sample_size_runs.parquet"
    if not f.exists():
        sys.exit("Run scripts/10_sample_size.py --parts main first")
    R = pd.read_parquet(f)
    rng, rows = np.random.default_rng([20261217, 3]), []
    keys = sorted(R.groupby(KEY).groups, key=lambda k: tuple(SORT_NAME.get(x, x) if isinstance(x, str) else x for x in k))
    for k in keys:
        g = R[(R.population == k[0]) & (R.alpha == k[1]) & (R.batch == k[2]) & (R.rule == k[3]) & (R.n_cal == k[4])]
        rows.append({**dict(zip(KEY, k)), **cell_stats(g, rng)})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "sample_size_precision.csv", index=False)
    q = C[(C.population == "observed") & (C.alpha == 0.02) & (C.batch == 100) & (C.rule == "exact")].set_index("n_cal")
    res["precision_exact_observed_0.02_100"] = q.drop(columns=["population", "alpha", "batch", "rule"]).to_dict(orient="index")
    print("Exact bound, observed population, alpha 0.02, batches of 100:")
    print(q[["automation", "automation_ci", "worst_violation", "worst_violation_ci", "worst_regime_automation"]].to_string())


# ------------------------------------------------------------------ scores
def score_sets():
    return {"official_seeds0-4": patient_table(), "official_seeds0-2": patient_table((0, 1, 2)), "grouped_seeds0-2": root_split_table()}


def scores_one(j, table, n_sizes):
    return [{**x} for x in repetition(table, "observed", SIZES[j // N_REP % n_sizes], 100, j % N_REP)]


def part_scores(res, jobs):
    sets, out = score_sets(), []
    for name in ("official_seeds0-2", "grouped_seeds0-2"):
        R = run_blocks(f"sample_size_scores_{name}", len(SIZES) * N_REP, scores_one, (sets[name], len(SIZES)), block=1100, jobs=jobs)
        out.append(summarize(R).assign(scores=name))
        clear_blocks(f"sample_size_scores_{name}")
    main = RESULTS / "sample_size.csv"
    if main.exists():
        M = pd.read_csv(main)
        out.append(M[(M.population == "observed") & (M.batch == 100)].assign(scores="official_seeds0-4"))
    S = pd.concat(out, ignore_index=True)
    S.to_csv(RESULTS / "sample_size_scores.csv", index=False)
    res["scores"] = {"endpoints": {f"{k} | {e}": v for k, g in S.groupby("scores") for e, v in endpoints(g).items()},
                     "patient_accuracy": {k: float(1 - t.wrong.mean()) for k, t in sets.items()},
                     "wrong_patients": {k: int(t.wrong.sum()) for k, t in sets.items()}}
    q = S[(S.alpha == 0.02) & (S.rule == "exact")].pivot(index="scores", columns="n_cal", values="automation")
    print("Automation of the exact bound, alpha 0.02, batches of 100, by score set:")
    print(q.round(3).to_string())


# ------------------------------------------------------------------ frontier
def certified_index(x, n, a, b_max):
    """Fixed-sequence test of the weighted loss sums x(tau) over the threshold grid."""
    return lowest_certified(hb_pvalue_sup(x, n, a, b_max) <= DELTA_RISK)


def n_required(a, B, eps):
    """Smallest n with p-value <= delta_r for the expected count n * eps of accepted errors, each of weight B."""
    if B * eps >= a:
        return "not certifiable"
    for n in range(1, N_MAX + 1):
        if hb_pvalue_sup(np.array([B * n * eps]), n, a, B)[0] <= DELTA_RISK:
            return n
    return f"> {N_MAX}"


def curves(pop):
    """r[t, c] = P(accepted and wrong | class c), a[t, c] = P(accepted | class c) for every threshold of the grid."""
    acc, wrong = pop.conf[None, :] >= TAUS[:, None], pop.wrong == 1
    r = np.stack([(acc[:, g] & wrong[g][None, :]).astype(float) @ pop.prob[c] for c, g in enumerate(pop.idx)], 1)
    a = np.stack([acc[:, g].astype(float) @ pop.prob[c] for c, g in enumerate(pop.idx)], 1)
    return r, a


def predicted(pop, r, n, n_cal, b_star, pi):
    """Automation at the threshold the test would certify if the accepted errors equaled their expectation:
    conservative = every error at the weight B*, true_weights = each error at its own weight."""
    eps = r @ (n_cal / n)
    out = {}
    for v, x in (("conservative", b_star * n * eps), ("true_weights", n * (r @ pi))):
        out[v] = pop.rates(pop.conf >= certified_index(x, n, 0.02, b_star), pi)[1]
    return out


def frontier_check_one(j, table):
    """Repetition j of step 10 (observed population, batches of 100): B* and the predicted automation."""
    n, i = SIZES[j // N_REP], j % N_REP
    pop, rng = Population(table, 1.0), np.random.default_rng([20261226, 0, n, 100, i])
    regimes, n_cal = pop.regimes(), class_counts(pop.shares, n)
    pi = regimes[i % len(regimes)]
    cal = table.iloc[pop.draw(n_cal, rng)].reset_index(drop=True)
    batch = table.iloc[pop.draw(rng.multinomial(100, pi), rng)].reset_index(drop=True)
    V = prior_polytope(cal.pred.values, cal.label.values, batch.pred.values, DELTA_PRED, DELTA_CONFUSION)[2]
    b_star = max(float((V / (n_cal / n)[None, :]).max()), 1.0)
    r, _ = curves(pop)
    return [{"n_cal": n, "repetition": i, "b_star": b_star, **predicted(pop, r, n, n_cal, b_star, pi)}]


def frontier_bootstrap_one(b, table):
    """Bootstrap population b of step 10: B* and predicted automation from 220 new draws per size."""
    X = bootstrap_population(table, b)
    pop, rng, out = Population(X), np.random.default_rng([20261218, 71, b]), []
    regimes, (r, _) = pop.regimes(), curves(pop)
    for n in SIZES:
        n_cal, pa, bs = class_counts(pop.shares, n), {"conservative": [], "true_weights": []}, []
        for i in range(220):
            pi = regimes[i % len(regimes)]
            c, d = pop.draw(n_cal, rng), pop.draw(rng.multinomial(100, pi), rng)
            V = prior_polytope(X.pred.values[c], pop.y[c], X.pred.values[d], DELTA_PRED, DELTA_CONFUSION)[2]
            b_star = max(float((V / (n_cal / n)[None, :]).max()), 1.0)
            bs.append(b_star)
            for v, x in predicted(pop, r, n, n_cal, b_star, pi).items():
                pa[v].append(x)
        out.append({"bootstrap": b, "n_wrong": int(X.wrong.sum()), "n_cal": n, "b_star_median": float(np.median(bs)),
                    **{f"automation_{v}": float(np.mean(x)) for v, x in pa.items()}})
    return out


def first_size(g, col):
    ok = g[g[col] >= 0.5]
    return float(ok.n_cal.min()) if len(ok) else np.inf


def part_frontier(res, jobs, n_boot):
    t = patient_table()
    rows = [{"alpha": a, "B": B, "eps": e, "n_required": n_required(a, B, e)} for a in FRONTIER_ALPHAS for B in FRONTIER_B for e in FRONTIER_EPS]
    pop = Population(t)
    r, acc = curves(pop)
    j = int(np.flatnonzero(acc[:-1] @ pop.shares >= 0.5).max())                  # threshold accepting half of the patients
    eps_half = float(r[j] @ pop.shares)
    rows += [{"alpha": 0.02, "B": B, "eps": eps_half, "n_required": n_required(0.02, B, eps_half), "note": "threshold accepting 50 %"}
             for B in FRONTIER_B]
    F = pd.DataFrame(rows)
    F.to_csv(RESULTS / "sample_size_frontier.csv", index=False)
    closed = {f"{a} | {B}": int(np.ceil(np.log(DELTA_RISK) / np.log(1 - a / B))) for a in FRONTIER_ALPHAS for B in FRONTIER_B}
    res["frontier"] = {"n0": {f"{x.alpha} | {x.B}": x.n_required for x in F[F.eps == 0].itertuples()}, "n0_closed_form": closed,
                       "eps_at_half_acceptance": eps_half}
    print("Calibration patients needed (rows: alpha, eps; columns: B):")
    print(F.pivot_table(index=["alpha", "eps"], columns="B", values="n_required", aggfunc="first").to_string())

    R = run_blocks("sample_size_frontier", len(SIZES) * N_REP, frontier_check_one, (t,), block=550, jobs=jobs)
    clear_blocks("sample_size_frontier")
    sim = pd.read_csv(RESULTS / "sample_size.csv") if (RESULTS / "sample_size.csv").exists() else None
    C = R.groupby("n_cal").agg(b_star_median=("b_star", "median"), automation_conservative=("conservative", "mean"),
                               automation_true_weights=("true_weights", "mean")).reset_index()
    if sim is not None:
        s = sim[(sim.population == "observed") & (sim.alpha == 0.02) & (sim.batch == 100) & (sim.rule == "exact")].set_index("n_cal").automation
        C["simulated_automation"] = C.n_cal.map(s)
    C.to_csv(RESULTS / "sample_size_frontier_check.csv", index=False)
    res["frontier"]["predicted_endpoint"] = {v: text(first_size(C, f"automation_{v}")) for v in ("conservative", "true_weights")}
    print(C.round(3).to_string(index=False))

    f = RESULTS / "sample_size_bootstrap.csv"
    if n_boot and f.exists():
        B = run_blocks(f"sample_size_frontier_bootstrap_{n_boot}", n_boot, frontier_bootstrap_one, (t,), block=jobs * 5, jobs=jobs)
        clear_blocks(f"sample_size_frontier_bootstrap_{n_boot}")
        sim_e = pd.read_csv(f).groupby("bootstrap").apply(answer, include_groups=False)
        grid = [*SIZES, np.inf]
        P = pd.DataFrame([{"bootstrap": b, "simulated": sim_e.loc[b], **{v: first_size(g, f"automation_{v}") for v in ("conservative", "true_weights")}}
                          for b, g in B.groupby("bootstrap")])
        P.to_csv(RESULTS / "sample_size_frontier_bootstrap.csv", index=False)
        pos = lambda v: np.array([grid.index(x) for x in v])  # noqa: E731
        res["frontier"]["bootstrap"] = {v: {"share_same": float((pos(P[v]) == pos(P.simulated)).mean()),
                                            "share_within_one_size": float((np.abs(pos(P[v]) - pos(P.simulated)) <= 1).mean()),
                                            "spearman": float(stats.spearmanr(pos(P[v]), pos(P.simulated)).statistic)} for v in ("conservative", "true_weights")}
        print(json.dumps(res["frontier"]["bootstrap"], indent=1))


# ------------------------------------------------------------------ disjoint
def disjoint_one(j, table, n_sizes):
    n, i, a, m = SIZES[j // N_REP % n_sizes], j % N_REP, 0.02, 100
    pop, rng = Population(table, 1.0), np.random.default_rng([20261226, 0, n, m, i])
    regimes, n_cal = pop.regimes(), class_counts(pop.shares, n)
    g = i % len(regimes)
    pi = regimes[g]
    ci = pop.draw(n_cal, rng)
    cal = table.iloc[ci].reset_index(drop=True)
    k = rng.multinomial(m, pi)
    same = pop.draw(k, _copy(rng))                               # the batch step 10 would draw (not used further)
    roots = table.pid_root.values
    in_cal = np.isin(roots, np.unique(roots[ci]))
    left = [x[~in_cal[x]] for x in pop.idx]
    base = {"n_cal": n, "regime": g, "repetition": i, "share_batch_slots_group_in_cal": float(in_cal[same].mean())}
    if any(k[c] > 0 and len(left[c]) == 0 for c in range(3)):
        return [{**base, "rule": q, "feasible": False} for q in DISJOINT_RULES]
    p = [pop.prob[c][~in_cal[x]] / pop.prob[c][~in_cal[x]].sum() if len(left[c]) else pop.prob[c][:0] for c, x in enumerate(pop.idx)]
    b = np.concatenate([rng.choice(left[c], k[c], p=p[c]) for c in range(3) if k[c] > 0])
    batch = table.iloc[b].reset_index(drop=True)
    tau = thresholds(cal, batch, (a,), DISJOINT_RULES[:3])[a]
    tau["known_priors"] = certify_priors(accepted_errors(cal.conf.values, cal.wrong.values, cal.label.values), n, a, DELTA, pi, n_cal / n)
    rows = []
    for q, t in tau.items():
        risk, auto = pop.rates(pop.conf >= t, pi)
        rows.append({**base, "rule": q, "feasible": True, "risk": risk, "violation": risk > a + 1e-12, "automation": auto})
    return rows


def _copy(rng):
    """Independent copy of a random generator (the copy is used, the original continues unchanged)."""
    c = np.random.default_rng()
    c.bit_generator.state = rng.bit_generator.state
    return c


def part_disjoint(res, jobs, n_boot):
    sets, out = score_sets(), []
    for name, t in sets.items():
        R = run_blocks(f"sample_size_disjoint_{name}", len(SIZES) * N_REP, disjoint_one, (t, len(SIZES)), block=1100, jobs=jobs)
        clear_blocks(f"sample_size_disjoint_{name}")
        for (q, n), h in R.groupby(["rule", "n_cal"]):
            f = h[h.feasible]
            out.append({"scores": name, "rule": q, "n_cal": n, "feasible_share": float(h.feasible.mean()),
                        "automation": f.automation.mean() if len(f) else np.nan, "violation": f.violation.mean() if len(f) else np.nan,
                        "worst_violation": f.groupby("regime").violation.mean().max() if len(f) else np.nan,
                        "regimes_with_feasible_repetitions": int(f.regime.nunique()),
                        "share_batch_slots_group_in_cal_step10": float(h.drop_duplicates("repetition").share_batch_slots_group_in_cal.mean())})
    S = pd.DataFrame(out)
    S.to_csv(RESULTS / "sample_size_disjoint.csv", index=False)
    res["disjoint"] = {}
    for (name, q), g in S.groupby(["scores", "rule"]):
        strict = g[g.feasible_share == 1]
        res["disjoint"][f"{name} | {q}"] = {"endpoint_all_repetitions_feasible": text(answer(strict)) if len(strict) else "no size",
                                            "endpoint_feasible_repetitions": text(answer(g.dropna(subset=["automation"])))}
    print(S[S.rule == "exact"].pivot(index="scores", columns="n_cal", values="automation").round(3).to_string())
    print(json.dumps({k: v for k, v in res["disjoint"].items() if k.endswith("| exact")}, indent=1))
    if n_boot:
        B = run_blocks(f"sample_size_disjoint_bootstrap_{n_boot}", n_boot, one_bootstrap, (N_REP, sets["grouped_seeds0-2"]), block=jobs, jobs=jobs)
        clear_blocks(f"sample_size_disjoint_bootstrap_{n_boot}")
        B.to_csv(RESULTS / "sample_size_disjoint_bootstrap.csv", index=False)
        e = np.sort([answer(g) for _, g in B.groupby("bootstrap")])
        lo, hi = int(np.floor(0.025 * len(e))), int(np.ceil(0.975 * len(e))) - 1
        res["grouped_scores_bootstrap"] = {"median": text(e[len(e) // 2]), "ci95": [text(e[lo]), text(e[hi])]}
        print("Bootstrap of the grouped-fold scores:", res["grouped_scores_bootstrap"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", choices=["precision", "scores", "frontier", "disjoint"], default=["precision", "scores", "frontier", "disjoint"])
    ap.add_argument("--bootstrap", type=int, default=200, help="bootstrap samples in parts frontier and disjoint (0 = skip)")
    ap.add_argument("--jobs", type=int, default=4, help="parallel processes")
    a = ap.parse_args()
    f = RESULTS / "sample_size_details.json"
    res = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    for part in a.parts:
        print(f"\n--- part {part}", flush=True)
        {"precision": lambda: part_precision(res), "scores": lambda: part_scores(res, a.jobs),
         "frontier": lambda: part_frontier(res, a.jobs, a.bootstrap), "disjoint": lambda: part_disjoint(res, a.jobs, a.bootstrap)}[part]()
        f.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
