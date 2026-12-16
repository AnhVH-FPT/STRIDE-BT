"""
splits.py - read, check and recreate the split files in data/splits/.

  patient_split.csv  outer folds = the official patient-wise folds. Inside the other four folds, patients are divided
                     about 70 / 15 / 15 into train / val / cal.
  root_split.csv     the same, with new outer folds grouped by patient group.
  slice_split.csv    stratified 5-fold split of the SLICES that ignores the patient (leakage on purpose, for comparison).

Patient group ("root") = patient ID without its trailing letters. A few IDs such as MR024780B and MR024780E differ only
in the last letter and contain almost identical slices, so they are kept together inside the training folds.
The shipped files were made with scikit-learn 1.8. Other versions may divide the patients differently, so the study
always reads the shipped files; `01_prepare_data.py --check-splits` only compares them with a new division.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

from src.config import FOLDS
from src.paths import SPLITS

SLICE_SEED = 20261212


def load_split(name: str) -> pd.DataFrame:
    """name = "patient", "slice" or "root". Columns role_f1 ... role_f5 hold train / val / cal / test."""
    return pd.read_csv(SPLITS / f"{name}_split.csv", dtype={"pid": str, "pid_root": str})


def check_leakage():
    """No patient of a test fold is used for training, and no patient group is shared by train, val and cal."""
    for name in ("patient", "root"):
        s = load_split(name)
        for k in FOLDS:
            pid, root = ({r: set(s.loc[s[f"role_f{k}"] == r, c]) for r in ("train", "val", "cal", "test")} for c in ("pid", "pid_root"))
            assert not pid["test"] & (pid["train"] | pid["val"] | pid["cal"]), f"{name} split, fold {k}: patient leakage"
            assert not (root["train"] & root["val"] or root["train"] & root["cal"] or root["val"] & root["cal"]), f"{name} split, fold {k}"
            assert name == "patient" or not root["test"] & (root["train"] | root["val"] | root["cal"]), f"root split, fold {k}"


def _inner_roles(df, outer, k):
    role, pool = np.full(len(df), "test", dtype=object), np.flatnonzero(outer != k)
    sub, chunk = df.iloc[pool], np.empty(len(pool), int)
    for c, (_, i) in enumerate(StratifiedGroupKFold(20, shuffle=True, random_state=0).split(sub, sub.label, sub.pid_root)):
        chunk[i] = c
    role[pool] = np.where(chunk < 3, "val", np.where(chunk < 6, "cal", "train"))
    return role


def _grouped(df, outer):
    out = df[["slice_id", "pid", "pid_root", "label", "class_name"]].copy()
    out["fold"] = outer
    for k in FOLDS:
        out[f"role_f{k}"] = _inner_roles(df, outer, k)
    return out


def _slice_wise(df):
    y, out = df.label.values, df[["slice_id", "pid", "label"]].copy()
    skf = StratifiedKFold(5, shuffle=True, random_state=SLICE_SEED)
    for k, (rest, test) in enumerate(skf.split(np.zeros(len(y)), y), 1):
        role = np.empty(len(y), dtype=object)
        tr, vc = train_test_split(rest, test_size=0.30, stratify=y[rest], random_state=SLICE_SEED + k)
        va, ca = train_test_split(vc, test_size=0.50, stratify=y[vc], random_state=SLICE_SEED + 10 + k)
        role[test], role[tr], role[va], role[ca] = "test", "train", "val", "cal"
        out[f"role_f{k}"] = role
    return out


def rebuild() -> dict:
    """Recreate the three split tables from folds_5cv.csv."""
    df = pd.read_csv(SPLITS / "folds_5cv.csv", dtype={"pid": str})
    df["label"] -= 1
    df["pid_root"] = df.pid.str.replace(r"[A-Za-z]+$", "", regex=True)
    outer = np.zeros(len(df), int)
    for k, (_, i) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(df, df.label, df.pid_root), 1):
        outer[i] = k
    return {"patient": _grouped(df, df.fold.values), "root": _grouped(df, outer), "slice": _slice_wise(df)}
