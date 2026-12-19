#!/usr/bin/env python3
"""
21_kaggle.py - side analysis: the usual protocol on a public Kaggle collection, and how much of its test set repeats
the training images.

Data: the "Brain Tumor MRI Dataset" of M. Nickparvar on Kaggle (7,200 images, four classes: glioma, meningioma,
pituitary, no tumor; folders Training (5,600) and Testing (1,600)). Download it from Kaggle (an account is needed) and
unzip it so that data/raw/kaggle_nickparvar/Training/<class>/*.jpg and .../Testing/<class>/*.jpg exist.

part prepare   index and preprocess every image (same steps as the Figshare slices); split the Training folder into
               85 % train, 5 % val, 10 % cal (stratified, fixed seed); find repeated images. A Testing image OVERLAPS
               the training data if a Training image is byte-identical, or its normalized cross-correlation (NCC, on
               64 x 64 versions, flipped versions included) with a Training image is above the threshold, or both show
               slices of the same Figshare patient. Threshold = 99th percentile of the NCC between the no-tumor images
               (which cannot be in Figshare) and the Figshare slices. A tumor image is a copy of a Figshare patient if
               its NCC with a Figshare slice is above the threshold or its file name contains "aug".
part train     5 networks (seeds 0-4), the same recipe as the main study with four output classes (needs a GPU)
part evaluate  temperature on the cal images; accuracy and recall of the five seeds and of their ensemble on the whole
               Testing folder, on the images without shared patient and NCC <= 0.95, and on the images without overlap.
This is not an external test: most test images repeat a training patient.

Input:   data/raw/kaggle_nickparvar/, data/processed/slices_256.npz (01_prepare_data.py)
Output:  data/processed/kaggle_256.npz, kaggle_index.csv; outputs/runs/kaggle/fold1_seed<s>/; outputs/results/kaggle.csv,
         kaggle.json
Usage:   python scripts/21_kaggle.py [--parts prepare train evaluate]
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.paths import DATA, RESULTS, SLICES, run_dir  # noqa: E402
from src.utils.progress import Progress  # noqa: E402

RAW = DATA / "raw" / "kaggle_nickparvar"
NPZ, INDEX = DATA / "processed" / "kaggle_256.npz", DATA / "processed" / "kaggle_index.csv"
FOLDERS = {"meningioma": 0, "glioma": 1, "pituitary": 2, "notumor": 3}
CLASSES4, SEEDS, SPLIT_SEED = ("Meningioma", "Glioma", "Pituitary", "No tumor"), (0, 1, 2, 3, 4), 20261215


def load_image(path):
    from PIL import Image

    from src.data.preprocess import process_slice
    return process_slice(np.asarray(Image.open(path).convert("L"), dtype=np.float32))[0]


def ncc_features(img):
    """64 x 64 average-pooled images, centered and scaled to unit length (dot product = NCC)."""
    import torch
    import torch.nn.functional as F
    t = torch.cat([F.adaptive_avg_pool2d(torch.from_numpy(img[s:s + 512]).float()[:, None] / 255.0, 64).flatten(1) for s in range(0, len(img), 512)])
    t = t - t.mean(1, keepdim=True)
    return t / t.norm(dim=1, keepdim=True).clamp_min(1e-8)


def best_match(q, ref_img):
    """Largest NCC of every query with the reference images, flipped references included; index of that reference."""
    a, b = q @ ncc_features(ref_img).T, q @ ncc_features(np.ascontiguousarray(ref_img[:, :, ::-1])).T
    (ma, ia), (mb, ib) = a.max(1), b.max(1)
    return np.maximum(ma.numpy(), mb.numpy()), np.where((mb > ma).numpy(), ib.numpy(), ia.numpy())


def prepare():
    from multiprocessing import Pool

    from sklearn.model_selection import train_test_split

    from src.data.splits import load_split
    if not RAW.exists():
        sys.exit(f"Put the Kaggle images into {RAW} (see the top of this script)")
    rel = sorted(p.relative_to(RAW).as_posix() for p in RAW.rglob("*.jpg"))      # fixed order: the split depends on it
    files = [RAW / r for r in rel]
    d = pd.DataFrame({"rel_path": rel})
    d["split"] = d.rel_path.str.split("/").str[0]
    d["label"] = d.rel_path.str.split("/").str[1].map(FOLDERS)
    d["md5"] = [hashlib.md5(p.read_bytes()).hexdigest() for p in files]
    img, bar = np.zeros((len(d), 256, 256), np.uint8), Progress(-(-len(d) // 900))
    with Pool(2) as pool:
        for i, x in enumerate(pool.imap(load_image, files, chunksize=32)):
            img[i] = x
            if (i + 1) % 900 == 0 or i + 1 == len(d):
                bar.step(f"preprocessed {i + 1}/{len(d)}")
    tr = np.flatnonzero(d.split == "Training")
    a, b = train_test_split(tr, test_size=0.15, stratify=d.label[tr], random_state=SPLIT_SEED)
    c, v = train_test_split(b, test_size=1 / 3, stratify=d.label[b], random_state=SPLIT_SEED)
    d["role_f1"] = "test"
    for r, i in (("train", a), ("val", v), ("cal", c)):
        d.loc[i, "role_f1"] = r
    # repeated images
    if not SLICES.exists():
        sys.exit("Run scripts/01_prepare_data.py first (the Figshare slices are needed to find copies)")
    z, meta = np.load(SLICES), load_split("patient")
    q = ncc_features(img)
    ncc_fig, j = best_match(q, z["image"])
    threshold = float(np.quantile(ncc_fig[(d.label == 3).values], 0.99))
    d["figshare_ncc"], d["figshare_pid"] = ncc_fig, meta.pid.values[j]
    tumor = (d.label < 3).values                                         # a no-tumor image cannot be a Figshare slice
    d["figshare_copy"] = tumor & ((ncc_fig > threshold) | d.rel_path.str.split("/").str[-1].str.lower().str.contains("aug").values)
    te = np.flatnonzero(d.split == "Testing")
    d["ncc_train"] = np.nan
    d.loc[te, "ncc_train"] = best_match(q[te], img[tr])[0]
    train_patients, train_md5 = set(d.figshare_pid[tr][d.figshare_copy[tr]]), set(d.md5[tr])
    test = (d.split == "Testing").values
    d["same_md5"] = test & d.md5.isin(train_md5).values
    d["same_patient"] = test & d.figshare_copy.values & d.figshare_pid.isin(train_patients).values
    d["overlap"] = d.same_md5 | d.same_patient | (d.ncc_train > threshold)
    np.savez_compressed(NPZ, image=img)
    d.to_csv(INDEX, index=False)
    print(f"NCC threshold {threshold:.4f}; {int(d.same_patient.sum())} of {int(test.sum())} test images show a Figshare patient of "
          f"the Training folder; {int(d.overlap.sum())} overlap the training data")


class KaggleData:
    """The Kaggle images in GPU memory, with the interface of src.data.dataset.SliceData (one fold, no patient IDs)."""
    split, n_classes = "kaggle", 4

    def __init__(self):
        import torch
        if not NPZ.exists():
            sys.exit("Run this script with --parts prepare first")
        self.meta, self.device = pd.read_csv(INDEX), torch.device("cuda")
        self.image = torch.from_numpy(np.load(NPZ)["image"]).to(self.device)
        self.labels = self.meta.label.values.astype(np.int64)
        self.label = torch.from_numpy(self.labels).to(self.device)
        self.slice_id = np.arange(len(self.meta))
        self.pid = self.slice_id.astype(str)                   # every image is its own unit

    def indices(self, fold, role):
        return np.flatnonzero(self.meta[f"role_f{fold}"].values == role)

    def batch(self, idx):
        import torch
        i = torch.as_tensor(np.asarray(idx), device=self.device)
        return self.image[i].unsqueeze(1).float().div_(255.0), self.label[i]


def train():
    import torch

    from src.training.trainer import is_done, train as train_one
    if not torch.cuda.is_available():
        sys.exit("Training needs a CUDA GPU")
    data, bar = KaggleData(), Progress(len(SEEDS), sum(is_done("kaggle", 1, s) for s in SEEDS))
    for s in SEEDS:
        if not is_done("kaggle", 1, s):
            res = train_one(data, 1, s)
            bar.step(f"kaggle seed {s}: test accuracy {100 * res['slice_accuracy']['test']:.2f} %")


def metrics(logits, y):
    from sklearn.metrics import f1_score, recall_score
    from scipy.special import softmax
    h = softmax(logits, 1).argmax(1)
    return {"accuracy": float((h == y).mean()), "macro_f1": float(f1_score(y, h, average="macro")),
            **{f"recall_{c}": float(r) for c, r in zip(CLASSES4, recall_score(y, h, labels=range(4), average=None, zero_division=0))}}


def evaluate():
    from scipy.optimize import minimize_scalar
    from scipy.special import log_softmax, softmax
    d = pd.read_csv(INDEX)
    test, cal = (d.role_f1 == "test").values, (d.role_f1 == "cal").values
    y, yc = d.label.values[test], d.label.values[cal]
    t = d[test]
    subsets = {"all": np.ones(len(t), bool), "clean95": ~(t.same_md5 | t.same_patient | (t.ncc_train > 0.95)).values, "clean": ~t.overlap.values}
    runs, probs = [], []
    for s in SEEDS:
        with np.load(run_dir("kaggle", 1, s) / "predictions.npz") as z:
            lg = z["logits"].astype(float)
        T = minimize_scalar(lambda x: -log_softmax(lg[cal] / x, 1)[np.arange(len(yc)), yc].mean(), bounds=(0.05, 20), method="bounded").x
        probs.append(softmax(lg[test] / T, 1))
        runs.append({k: metrics(lg[test][m] / T, y[m]) for k, m in subsets.items()})
    ens = np.log(np.clip(np.mean(probs, 0), 1e-12, 1))
    res = {"n_train": int((d.role_f1 == "train").sum()), "n_cal": int(cal.sum()), "n_test": int(test.sum()),
           "overlap": {"any": int(t.overlap.sum()), "same_md5": int(t.same_md5.sum()), "same_figshare_patient": int(t.same_patient.sum())},
           "seeds": {k: {m: [float(np.mean([r[k][m] for r in runs])), float(np.std([r[k][m] for r in runs], ddof=1))] for m in runs[0][k]} for k in subsets},
           "ensemble": {k: metrics(ens[m], y[m]) for k, m in subsets.items()}}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "kaggle.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    labels = {"all": "Full Testing folder", "clean95": "No shared patient, NCC <= 0.95", "clean": "No overlap (NCC <= threshold)"}
    T = pd.DataFrame([{"test images": labels[k], "images": int(m.sum()), "accuracy (mean of 5 seeds)": res["seeds"][k]["accuracy"][0],
                       "SD": res["seeds"][k]["accuracy"][1], "accuracy (ensemble)": res["ensemble"][k]["accuracy"], "macro F1 (ensemble)": res["ensemble"][k]["macro_f1"],
                       **{f"recall {c} (ensemble)": res["ensemble"][k][f"recall_{c}"] for c in CLASSES4}} for k, m in subsets.items()])
    T.round(4).to_csv(RESULTS / "kaggle.csv", index=False)
    print(T.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", choices=["prepare", "train", "evaluate"], default=["prepare", "train", "evaluate"])
    a = ap.parse_args()
    for part in a.parts:
        {"prepare": lambda: None if INDEX.exists() and NPZ.exists() else prepare(), "train": train, "evaluate": evaluate}[part]()


if __name__ == "__main__":
    main()
