#!/usr/bin/env python3
"""
22_model_selection.py - how the network and the training recipe of the study were chosen (no test data).

Candidates (backbone, recipe, input size); every recipe has lr 1e-4, weight decay 1e-4, batch 32, label smoothing 0.05,
dropout 0.2 and 3 warm-up epochs:
  R0  up to 60 epochs, early stopping on the val macro-F1 (patience 10), base augmentation
  R1  30 epochs, cosine to zero, final weights, base augmentation      R2  R1 + weight averaging (EMA 0.998)
  R3  R2 + strong augmentation (THE RECIPE OF THE STUDY)               R4  R2 + mixup (0.2)
  R5  R2 + strong augmentation + mixup (0.2)                           R6  R2 + lr 3e-4, weight decay 0.05
  R7  R3 at 384 x 384
The study ran the search in stages (seed 0 for every candidate, then seeds 1 and 2 for the best ones); this script trains
the same final set of runs directly: 15 runs (5 folds x seeds 0-2) or 5 runs (seed 0) per candidate, as in the paper.
Score: mean slice macro-F1 and negative log-likelihood on the cal split (15 % of the training patients of each outer
fold, by patient group). Rule fixed before the search: among the candidates with 15 runs, those within 0.005 of the best
macro-F1 are tied; the tied candidate with the lowest compute (multiply-accumulates at its input size), then the lowest
NLL, is chosen. Only val and cal predictions are computed; no test prediction exists before the choice.

Needs a GPU, about 140 training runs, and data/processed/slices_384.npz (01_prepare_data.py --size 384).
Input:   data/processed/slices_256.npz, slices_384.npz
Output:  outputs/runs/selection/<candidate>/fold<k>_seed<s>/, outputs/results/model_selection.csv, model_selection.json
Usage:   python scripts/22_model_selection.py [--candidates RN50-R3-256 ...] [--score-only]
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import FOLDS, RECIPE  # noqa: E402
from src.data.splits import load_split  # noqa: E402
from src.paths import RESULTS, run_dir  # noqa: E402
from src.training.model import GMAC_224  # noqa: E402
from src.utils.progress import Progress  # noqa: E402

BASE = {**RECIPE, "ema_decay": 0.0, "augment": "base"}
EMA = {**BASE, "ema_decay": 0.998}
RECIPES = {"R0": {**BASE, "epochs": 60, "select": "best", "patience": 10}, "R1": BASE, "R2": EMA, "R3": {**EMA, "augment": "strong"},
           "R4": {**EMA, "mixup": 0.2}, "R5": {**EMA, "augment": "strong", "mixup": 0.2}, "R6": {**EMA, "lr": 3e-4, "weight_decay": 0.05},
           "R7": {**EMA, "augment": "strong"}}
SHORT = {"RN50": "resnet50", "CNXT": "convnext_tiny", "EB0": "efficientnet_b0"}
# candidate: seeds (15 runs = seeds 0-2, 5 runs = seed 0), exactly the runs of the study
CANDIDATES = {"RN50-R0-256": 3, "RN50-R1-256": 1, "RN50-R2-256": 1, "RN50-R3-256": 3, "RN50-R4-256": 3, "RN50-R5-256": 3,
              "RN50-R6-256": 1, "RN50-R7-384": 3, "RN50-R0-384": 1, "CNXT-R0-256": 3, "CNXT-R0-384": 1, "CNXT-R4-256": 3,
              "EB0-R0-256": 3}
TIE = 0.005


def parse(name):
    bb, rec, size = name.split("-")
    return SHORT[bb], rec, int(size)


def recipe(name):
    bb, rec, _ = parse(name)
    return {**RECIPES[rec], "backbone": bb}


def gmac(name):
    bb, _, size = parse(name)
    return GMAC_224[bb] * (size / 224) ** 2


def train_all(names):
    import torch

    from src.data.dataset import SliceData
    from src.training.trainer import is_done, train
    if not torch.cuda.is_available():
        sys.exit("Training needs a CUDA GPU")
    runs = [(c, k, s) for c in names for s in range(CANDIDATES[c]) for k in FOLDS]
    bar, data = Progress(len(runs), sum(is_done(f"selection/{c}", k, s) for c, k, s in runs)), {}
    for c, k, s in runs:
        if is_done(f"selection/{c}", k, s):
            continue
        size = parse(c)[2]
        if size not in data:
            data = {size: SliceData("patient", size=size)}                # one image size in GPU memory at a time
        data[size].split = f"selection/{c}"
        res = train(data[size], k, s, recipe(c), roles=("val", "cal"))
        bar.step(f"{c} fold {k} seed {s}: val accuracy {100 * res['slice_accuracy']['val']:.2f} %")


def score(names):
    from scipy.special import softmax
    from sklearn.metrics import f1_score
    meta, rows = load_split("patient"), []
    for c in names:
        for s in range(CANDIDATES[c]):
            for k in FOLDS:
                f = run_dir(f"selection/{c}", k, s) / "predictions.npz"
                if not f.exists():
                    continue
                cal = (meta[f"role_f{k}"] == "cal").values
                with np.load(f) as z:
                    p = softmax(z["logits"][cal].astype(np.float64), 1)
                y = meta.label.values[cal]
                rows.append({"candidate": c, "fold": k, "seed": s, "cal_macro_f1": f1_score(y, p.argmax(1), average="macro"),
                             "cal_nll": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()),
                             "cal_accuracy": float((p.argmax(1) == y).mean())})
    d = pd.DataFrame(rows)
    T = d.groupby("candidate").agg(runs=("fold", "size"), cal_macro_f1=("cal_macro_f1", "mean"), cal_nll=("cal_nll", "mean"),
                                   cal_accuracy=("cal_accuracy", "mean"))
    T["gmac"] = [gmac(c) for c in T.index]
    full = T[T.runs == 15]
    tied = full[full.cal_macro_f1 >= full.cal_macro_f1.max() - TIE]
    chosen = tied.sort_values(["gmac", "cal_nll"]).index[0] if len(tied) else None
    T["tied"], T["chosen"] = T.index.isin(tied.index), T.index == chosen
    T = T.sort_values("cal_macro_f1", ascending=False)
    RESULTS.mkdir(parents=True, exist_ok=True)
    T.round(4).to_csv(RESULTS / "model_selection.csv")
    (RESULTS / "model_selection.json").write_text(json.dumps({"tied": list(tied.index), "chosen": chosen, "rule": __doc__.split("Score:")[1].split("Needs")[0].strip()}, indent=1), encoding="utf-8")
    print(T.round(4).to_string())
    print(f"chosen: {chosen} (tied: {', '.join(tied.index)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", nargs="+", choices=list(CANDIDATES), default=list(CANDIDATES))
    ap.add_argument("--score-only", action="store_true", help="only score the finished runs")
    a = ap.parse_args()
    if not a.score_only:
        train_all(a.candidates)
    score(a.candidates)


if __name__ == "__main__":
    main()
