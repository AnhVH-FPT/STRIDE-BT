#!/usr/bin/env python3
"""
18_label_shift_details.py - the label-shift comparison of step 8 in more detail.

part vectors      every one of the 21 class-share vectors separately (violation rate with a Wilson 95 % interval,
                  automation) and pooled over the vectors with a 95 % cluster-bootstrap interval (2,000 resamples of
                  the 100 divisions; all vectors of a division stay together). "Non-trivial" vectors are those for
                  which accepting every patient would break the target (risk on all 233 patients above alpha).
part sensitivity  the same batches, evaluated in 2 x 2 x 2 ways:
                    split       per fold: 80 % of the patient groups of each official fold calibrate (as in step 8)
                                global: every patient group gets one home fold first, so related patient IDs are never
                                on both sides
                    safeguards  flag and gate, or none
                    reference   risk on the held-out patients (pool) or on all 233 patients
                  Rules: exact (proposed), unweighted, grid, em, interval, interval_published, known class shares
                  (reference, not available in practice) and accept all. Also counts the batches that contain a patient
                  whose patient group is partly in the calibration set.

Input:   outputs/results/compare_rules_runs.parquet (08_compare_rules.py), outputs/results/patients.csv
Output:  outputs/results/label_shift_per_vector.csv, label_shift_pooled.csv, label_shift_sensitivity_per_vector.csv,
         label_shift_sensitivity_pooled.csv, label_shift_details.json
Usage:   python scripts/18_label_shift_details.py [--parts vectors sensitivity] [--jobs 4]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.certificate.risk_test import accepted_errors, certify_priors  # noqa: E402
from src.certificate.stride import expected_flag_rate, flag_threshold, gate_fires, thresholds  # noqa: E402
from src.config import ALPHAS, BATCH, CAL_FRACTION, DELTA, N_RESAMPLES  # noqa: E402
from src.evaluation.patients import patient_table  # noqa: E402
from src.evaluation.rules import SPLIT_SEED, divide, record  # noqa: E402
from src.evaluation.shifts import PRIORS, sample_batch  # noqa: E402
from src.paths import RESULTS  # noqa: E402
from src.utils.blocks import clear_blocks, run_blocks  # noqa: E402

Z, N_BOOT = 1.959963984540054, 2000
RULES = ("exact", "unweighted", "grid", "em", "interval", "interval_published")


def wilson(k, n):
    p, d = k / n, 1 + Z * Z / n
    c, h = (p + Z * Z / (2 * n)) / d, Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return max(c - h, 0.0), min(c + h, 1.0)


def accept_all_risk(t):
    """Risk of accepting everybody under each of the 21 vectors, on all patients."""
    return PRIORS @ np.array([t.wrong[t.label == c].mean() for c in range(3)])


def per_vector(R, keys, hard):
    rows = []
    for k, g in R.groupby([*keys, "alpha", "rule", "target"], sort=True):
        k = dict(zip([*keys, "alpha", "rule", "target"], k))
        n, v = len(g), int(g.violation.sum())
        lo, hi = wilson(v, n)
        rows.append({**k, "class_shares_MGP": " / ".join(f"{x:.1f}" for x in PRIORS[k["target"]]), "nontrivial": bool(hard[k["alpha"]][k["target"]]),
                     "divisions": n, "violation": v / n, "violation_wilson_low": lo, "violation_wilson_high": hi,
                     "automation": g.automation.mean(), "risk": g.risk.mean()})
    return pd.DataFrame(rows)


def pooled(R, keys, hard):
    """Mean over the vectors of each group, with a cluster bootstrap over the divisions."""
    W = np.random.default_rng([20261217, 1]).multinomial(N_RESAMPLES, np.full(N_RESAMPLES, 1 / N_RESAMPLES), size=N_BOOT).astype(float)
    draws, rows = np.arange(N_RESAMPLES), []
    for k, g in R.groupby([*keys, "alpha", "rule"], sort=True):
        k = dict(zip([*keys, "alpha", "rule"], k))
        h = hard[k["alpha"]]
        for part, keep in (("all", np.ones(len(PRIORS), bool)), ("nontrivial", h), ("trivial", ~h)):
            if not keep.any():
                continue
            q = g[keep[g.target.values]]
            s = q.groupby("resample")[["violation", "automation", "risk"]].sum().reindex(draws).values.astype(float)
            cnt = q.groupby("resample").size().reindex(draws).values.astype(float)
            ci = lambda b: [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]  # noqa: E731
            rows.append({**k, "vectors": part, "n_vectors": int(keep.sum()), "violation": s[:, 0].sum() / cnt.sum(),
                         "violation_ci": ci(W @ s[:, 0] / (W @ cnt)), "automation": s[:, 1].sum() / cnt.sum(),
                         "automation_ci": ci(W @ s[:, 1] / (W @ cnt)), "risk": s[:, 2].sum() / cnt.sum()})
    return pd.DataFrame(rows)


def worst(V, keys):
    """Vector with the highest violation rate (ties: higher risk, then the lower vector number)."""
    out = {}
    for k, g in V.groupby([*keys, "alpha", "rule"], sort=True):
        w = g.sort_values(["violation", "risk", "target"], ascending=[False, False, True]).iloc[0]
        out[" | ".join(map(str, k))] = {"class_shares_MGP": w.class_shares_MGP, "violation": float(w.violation), "automation": float(w.automation)}
    return out


def global_division(t, r):
    """Calibration = 80 % of the patient groups of every home fold; all patients of a drawn group calibrate."""
    rng = np.random.default_rng([SPLIT_SEED, r, 2])
    home = t.groupby("pid_root", sort=True).fold.agg(lambda s: s.value_counts().sort_index().idxmax())
    pick = []
    for k in sorted(home.unique()):
        roots = home.index.values[home.values == k]
        pick += list(rng.permutation(roots)[: int(np.ceil(CAL_FRACTION * len(roots)))])
    m = t.pid_root.isin(pick).values
    cal, out = t[m].reset_index(drop=True), t[~m].reset_index(drop=True)
    limit = flag_threshold(cal)
    return m, cal, out, limit, expected_flag_rate(out, limit)


def sensitivity_one(r, t):
    rows, sib = [], []
    for split, fn in (("per_fold", divide), ("global", global_division)):
        _, cal, out, limit, rate = fn(t, r)
        err, n, ps = accepted_errors(cal.conf.values, cal.wrong.values, cal.label.values), len(cal), np.bincount(cal.label, minlength=3) / len(cal)
        related = out.pid_root.isin(set(cal.pid_root)).values
        flag_out, flag_all = out.density.values < limit, t.density.values < limit
        for j, pi in enumerate(PRIORS):
            if any(pi[c] > 0 and not (out.label.values == c).any() for c in range(3)):
                continue
            i = sample_batch(out.label, pi, BATCH, np.random.default_rng([r, j, 41]))
            tau = thresholds(cal, out.iloc[i].reset_index(drop=True), ALPHAS, RULES)
            gate = gate_fires(int(flag_out[i].sum()), len(i), rate)
            sib.append({"split": split, "resample": r, "target": j, "batch_slots_related": int(related[i].sum()),
                        "batch_patients_related": len(set(out.pid.values[i][related[i]]))})
            for a in ALPHAS:
                taus = {**tau[a], "known_priors": certify_priors(err, n, a, DELTA, pi, ps), "accept_all": -np.inf}
                for safeguard in ("flag_gate", "none"):
                    keep_out = (~flag_out & (not gate)) if safeguard == "flag_gate" else np.ones(len(out), bool)
                    keep_all = (~flag_all & (not gate)) if safeguard == "flag_gate" else np.ones(len(t), bool)
                    base = {"split": split, "safeguard": safeguard, "resample": r, "target": j}
                    for rule, x in taus.items():
                        rows.append(record({**base, "reference": "pool"}, out, (out.conf.values >= x) & keep_out, pi, a, rule, gate))
                        rows.append(record({**base, "reference": "population"}, t, (t.conf.values >= x) & keep_all, pi, a, rule, gate))
    return [{**x, "_kind": "row"} for x in rows] + [{**x, "_kind": "related"} for x in sib]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", choices=["vectors", "sensitivity"], default=["vectors", "sensitivity"])
    ap.add_argument("--jobs", type=int, default=4, help="parallel processes")
    a = ap.parse_args()
    t = patient_table()
    risk = accept_all_risk(t)
    hard = {al: risk > al for al in ALPHAS}
    f = RESULTS / "label_shift_details.json"
    res = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    res["nontrivial_vectors"] = {str(al): [" / ".join(f"{x:.1f}" for x in PRIORS[j]) for j in np.flatnonzero(hard[al])] for al in ALPHAS}
    if "vectors" in a.parts:
        g = RESULTS / "compare_rules_runs.parquet"
        if not g.exists():
            sys.exit("Run scripts/08_compare_rules.py first")
        R = pd.read_parquet(g)
        R = R[(R.scenario == "label_shift") & R.rule.str.startswith("ensemble | ")].copy()
        R["target"], R["rule"] = R.target.astype(int), R.rule.str.replace("ensemble | ", "", regex=False)
        V, T = per_vector(R, [], hard), pooled(R, [], hard)
        V.round(4).to_csv(RESULTS / "label_shift_per_vector.csv", index=False)
        T.to_csv(RESULTS / "label_shift_pooled.csv", index=False)
        res["vectors"] = {"worst_vector": worst(V, [])}
        q = V[(V.alpha == 0.05) & V.nontrivial & V.rule.isin(["unweighted", "em", "exact", "interval"])]
        print("Target 5 %, non-trivial vectors: violation rate [Wilson 95 %] / automation")
        print(q.assign(cell=q.apply(lambda x: f"{x.violation:.2f} [{x.violation_wilson_low:.2f}, {x.violation_wilson_high:.2f}] / {100 * x.automation:.1f}", axis=1))
              .pivot(index="class_shares_MGP", columns="rule", values="cell").to_string())
        print(T[(T.alpha == 0.05) & (T.vectors == "nontrivial")][["rule", "violation", "violation_ci", "automation"]].round(3).to_string(index=False))
    if "sensitivity" in a.parts:
        out = run_blocks("label_shift_sensitivity", N_RESAMPLES, sensitivity_one, (t,), block=4, jobs=a.jobs)
        R, S = out[out._kind == "row"].drop(columns="_kind"), out[out._kind == "related"].drop(columns="_kind")
        R = R[[c for c in R.columns if not R[c].isna().all()]]
        R["target"] = R.target.astype(int)
        keys = ["split", "safeguard", "reference"]
        V, T = per_vector(R, keys, hard), pooled(R, keys, hard)
        V.round(4).to_csv(RESULTS / "label_shift_sensitivity_per_vector.csv", index=False)
        T.to_csv(RESULTS / "label_shift_sensitivity_pooled.csv", index=False)
        fz = S[S.split == "per_fold"]
        res["sensitivity"] = {"worst_vector": worst(V, keys),
                              "related_patient_groups_per_fold_split": {"batches": len(fz), "share_batches_with_related_patient": float((fz.batch_slots_related > 0).mean()),
                                                                        "mean_distinct_related_patients_per_batch": float(fz.batch_patients_related.mean())},
                              "related_patient_groups_global_split": int((S[S.split == "global"].batch_slots_related > 0).sum())}
        clear_blocks("label_shift_sensitivity")
        q = T[(T.alpha == 0.05) & (T.vectors == "nontrivial")]
        print("\nSensitivity, target 5 %, non-trivial vectors: pooled violation rate / automation")
        print(q.assign(cell=q.apply(lambda x: f"{x.violation:.3f} / {100 * x.automation:.1f}", axis=1))
              .pivot(index=keys, columns="rule", values="cell").to_string())
        print(json.dumps(res["sensitivity"]["related_patient_groups_per_fold_split"]))
    f.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
