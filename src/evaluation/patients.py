"""
patients.py - from slice predictions to one row per patient.

Every patient is predicted only by the models of the outer fold in which the patient is a TEST patient.
  member     softmax of the mean slice log-probability (after temperature scaling)
  ensemble   mean of the members (five seeds)
  density    log-density of the image features under one Gaussian per class (DDU [Mukhoti et al., CVPR 2023]), fitted on
             the training slices of the same model; mean over the slices and over the seeds
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.decomposition import PCA

from src.certificate.stride import P, add_prediction
from src.config import FOLDS, SEEDS
from src.data.splits import load_split
from src.paths import SCORES, run_dir


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def log_probs(logits, temperature=1.0):
    return np.log(np.clip(softmax(np.asarray(logits, float) / temperature), 1e-12, 1))


def fit_temperature(logits, y) -> float:
    """Temperature scaling [Guo et al., ICML 2017] on the cal slices of a fold."""
    def nll(t):
        return -np.log(softmax(logits / t)[np.arange(len(y)), y] + 1e-12).mean()
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


class Density:
    """One Gaussian per class in a 128-dimensional PCA space of the features."""

    def __init__(self, features, y, dim: int = 128):
        self.dim, self.pca = dim, PCA(dim, random_state=0).fit(features)
        a = self.pca.transform(features)
        ridge = 1e-3 * a.var(0).mean() * np.eye(dim)
        self.parts = []
        for c in np.unique(y):                       # the classes present (two in the unseen-class experiment)
            S = np.cov(a[y == c].T) + ridge
            self.parts.append((a[y == c].mean(0), np.linalg.inv(S), np.linalg.slogdet(S)[1], np.log(np.mean(y == c))))

    def __call__(self, features):
        b = self.pca.transform(features)
        lp = [w - 0.5 * (np.einsum("ij,jk,ik->i", b - m, inv, b - m) + ld + self.dim * np.log(2 * np.pi)) for m, inv, ld, w in self.parts]
        return logsumexp(np.stack(lp, 1), axis=1)


def load_run(split, fold, seed) -> dict:
    f = run_dir(split, fold, seed) / "predictions.npz"
    if not f.exists():
        raise SystemExit(f"{f} is missing: run scripts/02_train.py --split {split}")
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


def run_density(split, fold, seed, roles=("train",)) -> Density:
    """Density model of one trained network, fitted on its own slices with the given roles."""
    meta, z = load_split(split), load_run(split, fold, seed)
    i = np.concatenate([np.flatnonzero(meta[f"role_f{fold}"] == r) for r in roles])
    return Density(z["features"][i].astype(np.float64), meta.label.values[i])


def test_slices(split="patient") -> pd.DataFrame:
    """slice_id-indexed pid, pid_root, label and the outer fold in which the slice is a test slice."""
    return load_split(split).set_index("slice_id")[["pid", "pid_root", "label", "fold"]]


def average_members(members: list, pid) -> np.ndarray:
    """members: one array [n_slices, 3] of slice log-probabilities per network. Returns [n_patients, 3], sorted by pid."""
    return np.mean([softmax(pd.DataFrame(m).groupby(pid, sort=True).mean().values) for m in members], 0)


def build(meta: pd.DataFrame, members: list, densities: list | None = None) -> pd.DataFrame:
    """One row per patient from slice rows. meta: pid, label and optional columns that are constant per patient."""
    pid = meta.pid.values
    t = meta.groupby("pid", sort=True).first()
    t["n_slices"] = meta.groupby("pid", sort=True).size()
    t[P] = average_members(members, pid)
    if densities is not None:
        t["density"] = np.mean([pd.Series(d).groupby(pid, sort=True).mean().values for d in densities], 0)
    return add_prediction(t.reset_index())


def slice_scores(seed) -> pd.DataFrame:
    f = SCORES / f"slice_scores_seed{seed}.parquet"
    if not f.exists():
        raise SystemExit("Run scripts/03_score_slices.py first")
    return pd.read_parquet(f)


def patient_table(seeds=SEEDS, dropout=False) -> pd.DataFrame:
    """The 233 patients with out-of-fold predictions. dropout=True: MC-Dropout probabilities of the given seeds."""
    d = [slice_scores(s) for s in seeds]
    col = [f"p_{'mcd' if dropout else 'ts'}{c}" for c in range(3)]
    return build(d[0][["pid", "pid_root", "label", "fold"]], [np.log(np.clip(x[col].values, 1e-12, 1)) for x in d], [x.density.values for x in d])


def temperatures(seeds=SEEDS) -> dict:
    """(fold, seed) -> temperature."""
    return {(int(k), s): float(t) for s in seeds for k, t in slice_scores(s).groupby("fold")["T"].first().items()}


def table_from_logits(slice_id, logits: dict, densities: dict, seeds=SEEDS) -> pd.DataFrame:
    """Patients from new predictions of the test slices (for example on noisy images); same steps as patient_table."""
    meta, temp = test_slices().loc[slice_id].reset_index(drop=True), temperatures(seeds)
    t = {s: np.array([temp[(k, s)] for k in meta.fold])[:, None] for s in seeds}
    return build(meta, [log_probs(logits[s], t[s]) for s in seeds], [densities[s] for s in seeds])


def root_split_table(seeds=(0, 1, 2)) -> pd.DataFrame:
    """Patients predicted by the models trained on folds grouped by patient group (scripts/02_train.py --split root)."""
    meta, parts = load_split("root"), []
    for k in FOLDS:
        role, members, dens = meta[f"role_f{k}"].values, [], []
        for s in seeds:
            z = load_run("root", k, s)
            cal, test = role == "cal", role == "test"
            T = fit_temperature(z["logits"][cal].astype(float), meta.label.values[cal])
            members.append(log_probs(z["logits"][test], T))
            dens.append(run_density("root", k, s, ("val", "cal"))(z["features"][test].astype(np.float64)))
        parts.append(build(meta.loc[test, ["pid", "pid_root", "label", "fold"]], members, dens))
    return pd.concat(parts).sort_values("pid").reset_index(drop=True)          # same row order as patient_table
