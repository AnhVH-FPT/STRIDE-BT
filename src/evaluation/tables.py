"""
tables.py - the patient tables of the comparisons: every confidence score on the original and the shifted images.
Used by 08_compare_rules.py and 17_cost.py.
"""
import numpy as np
import pandas as pd

from src.certificate.stride import P
from src.evaluation.patients import patient_table
from src.paths import SCORES


def with_entropy(t):
    """Confidence = 1 - normalized entropy of the ensemble."""
    p = np.clip(t[P].values, 1e-12, 1)
    return t.assign(conf=1 + (p * np.log(p)).sum(1) / np.log(3))


def load_tables():
    """score name -> {image version -> patient table}; all tables have the patients in the same order."""
    f = SCORES / "shifted_patients.parquet"
    if not f.exists():
        raise SystemExit("Run scripts/07_acquisition_shift.py first")
    S, clean = pd.read_parquet(f), patient_table()
    acc = S[S.model == "ensemble"].groupby(["kind", "level"], sort=False).wrong.mean().map(lambda w: 1 - w)
    base, cells = 1 - clean.wrong.mean(), []
    for drop in (5, 15, 30):
        cells.append(min((c for c in acc.index if c not in cells), key=lambda c: abs(100 * (base - acc[c]) - drop)))
    print("acquisition settings: " + ", ".join(f"{k} level {v}" for k, v in cells), flush=True)

    def versions(model, t):
        return {"clean": t, **{f"{k} level {v}": S[(S.model == model) & (S.kind == k) & (S.level == v)].reset_index(drop=True) for k, v in cells}}
    ens = versions("ensemble", clean)
    tabs = {"ensemble": ens, "entropy": {k: with_entropy(t) for k, t in ens.items()}, "single": versions("single", patient_table((0,))),
            "mc_dropout": {"clean": patient_table((0,), dropout=True)}}
    assert all((t.pid.values == clean.pid.values).all() for v in tabs.values() for t in v.values())
    return tabs
