#!/usr/bin/env python3
"""
02_train.py - train the networks. One run = one split x one fold x one seed.

  --split patient   main experiment: no patient is in both training and test (5 folds x 5 seeds = 25 runs)
  --split slice     slices are divided at random, so patients leak into the test set (only for comparison)
  --split root      patient-wise folds that also keep related patient IDs together (sensitivity analysis)
  --without C       unseen-class experiment: class C (0 meningioma, 1 glioma, 2 pituitary) is removed from train, val
                    and cal and kept in the test folds (patient split, 5 folds x 5 seeds = 25 runs per class)
Finished runs are skipped and a stopped run continues with its next epoch: just run the same command again.

Output:  outputs/runs/<split>/fold<k>_seed<s>/{model.pt, predictions.npz, result.json}   (--without C: split "without<C>")
Usage:   python scripts/02_train.py --split patient
         python scripts/02_train.py --split slice --seeds 0 1 2
         python scripts/02_train.py --without 0          (then --without 1 and --without 2, for 16_unseen_class.py)
         python scripts/02_train.py --folds 1 --seeds 0 --epochs 2      (quick test, written to outputs_quicktest/)
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["patient", "slice", "root"], default="patient")
ap.add_argument("--folds", nargs="+", type=int, choices=range(1, 6), default=[1, 2, 3, 4, 5])
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
ap.add_argument("--without", type=int, choices=[0, 1, 2], help="class left out of training (unseen-class experiment)")
ap.add_argument("--epochs", type=int, help="quick test with fewer epochs; results go to outputs_quicktest/")
A = ap.parse_args()
if A.epochs:
    os.environ["STRIDE_OUTPUTS"] = str(ROOT / "outputs_quicktest")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")        # deterministic kernels; must be set before CUDA starts

import torch  # noqa: E402

from src.config import RECIPE  # noqa: E402
from src.data.dataset import SliceData  # noqa: E402
from src.training.trainer import is_done, train  # noqa: E402
from src.utils.progress import Progress  # noqa: E402


def main():
    if not torch.cuda.is_available():
        sys.exit("Training needs a CUDA GPU and the CUDA build of PyTorch (see README, Installation)")
    if A.without is not None and A.split != "patient":
        sys.exit("--without is only used with the patient split")
    name = A.split if A.without is None else f"without{A.without}"
    runs = [(k, s) for s in A.seeds for k in A.folds]
    todo = [r for r in runs if not is_done(name, *r)]
    print(f"split {name}: {len(runs)} runs, {len(runs) - len(todo)} already finished", flush=True)
    if not todo:
        return
    data, recipe = SliceData(A.split, exclude_class=A.without), {**RECIPE, **({"epochs": A.epochs} if A.epochs else {})}
    bar = Progress(len(runs), len(runs) - len(todo))
    for k, s in todo:
        res = train(data, k, s, recipe)
        bar.step(f"{name} fold {k} seed {s}: test slice accuracy {100 * res['slice_accuracy']['test']:.2f} %")


if __name__ == "__main__":
    main()
