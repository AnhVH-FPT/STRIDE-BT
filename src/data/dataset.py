"""dataset.py - the preprocessed slices in GPU memory, and the class- and patient-balanced sampler."""
import numpy as np
import pandas as pd
import torch

from src.config import IMAGE_SIZE
from src.data.splits import load_split
from src.paths import slices_file


class SliceData:
    """All slices of one split ("patient", "slice" or "root").

    exclude_class: this class is removed from train, val and cal and stays only in the test folds, so the network never
    sees it before testing (unseen-class experiment). The runs are then stored as split "without<class>"."""

    def __init__(self, split: str = "patient", device: str = "cuda", exclude_class: int | None = None, size: int = IMAGE_SIZE):
        f = slices_file(size)
        if not f.exists():
            raise SystemExit("Run scripts/01_prepare_data.py first" + ("" if size == IMAGE_SIZE else f" (with --size {size})"))
        z = np.load(f)
        self.split, self.meta, self.device = split, load_split(split), torch.device(device)
        assert (z["slice_id"] == self.meta.slice_id.values).all() and (z["label"] == self.meta.label.values).all()
        if exclude_class is not None:
            self.split, self.meta = f"without{exclude_class}", without_class(self.meta, exclude_class)
        self.image = torch.from_numpy(z["image"]).to(self.device)
        self.labels = self.meta.label.values
        self.label = torch.from_numpy(self.labels).long().to(self.device)
        self.slice_id, self.pid = self.meta.slice_id.values, self.meta.pid.values

    def indices(self, fold: int, role: str) -> np.ndarray:
        return np.flatnonzero(self.meta[f"role_f{fold}"].values == role)

    def batch(self, idx):
        """Images [B, 1, 256, 256] in [0, 1] and labels [B]."""
        i = torch.as_tensor(np.asarray(idx), device=self.device)
        return self.image[i].unsqueeze(1).float().div_(255.0), self.label[i]


def without_class(meta: pd.DataFrame, c: int) -> pd.DataFrame:
    """Roles of the unseen-class experiment: class c becomes "excluded" in train / val / cal of every fold."""
    meta = meta.copy()
    for col in [x for x in meta.columns if x.startswith("role_f")]:
        meta.loc[(meta.label.values == c) & meta[col].isin(["train", "val", "cal"]).values, col] = "excluded"
    return meta


class BalancedSampler:
    """Every class has the same total weight, every patient the same share of its class, every slice the same share of
    its patient. One epoch draws as many slices as the training set has, with replacement."""

    def __init__(self, idx: np.ndarray, labels: np.ndarray, pids: np.ndarray, seed: int):
        d = pd.DataFrame({"y": labels[idx], "pid": pids[idx]})
        w = 1.0 / (d.y.nunique() * d.groupby("y").pid.transform("nunique") * d.groupby("pid").pid.transform("size"))
        self.idx, self.p, self.rng = idx, (w / w.sum()).values, np.random.default_rng(seed)

    def epoch(self, batch_size: int):
        order = self.rng.choice(self.idx, size=len(self.idx), replace=True, p=self.p)
        for s in range(0, len(order) - batch_size + 1, batch_size):      # the last incomplete batch is dropped
            yield order[s:s + batch_size]

    def steps(self, batch_size: int) -> int:
        return len(self.idx) // batch_size
