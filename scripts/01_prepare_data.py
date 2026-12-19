#!/usr/bin/env python3
"""
01_prepare_data.py - unzip the Figshare files, check the shipped folds against them, preprocess every slice.

Input:   data/raw/figshare_1512427/  (four brainTumorDataPublic_*.zip files and cvind.mat)
Output:  data/raw/mat_files/*.mat, data/processed/slices_256.npz   (--size 384: slices_384.npz, only for 22_model_selection.py)
Usage:   python scripts/01_prepare_data.py [--check-splits] [--size 384]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import prepare_folds, preprocess, splits  # noqa: E402
from src.paths import slices_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-splits", action="store_true", help="also recreate the split files in memory and compare them")
    ap.add_argument("--size", type=int, default=256, help="input size of the preprocessed slices (384: model selection only)")
    a = ap.parse_args()
    print("1/3  extracting the .mat files", flush=True)
    prepare_folds.extract()
    print("2/3  checking folds and splits", flush=True)
    prepare_folds.check_shipped_folds()
    splits.check_leakage()
    if a.check_splits:
        for name, s in splits.rebuild().items():
            same = s.equals(splits.load_split(name)[s.columns])
            print(f"     {name}_split.csv: {'identical' if same else 'differs (other scikit-learn version); the shipped file is used'}")
    print("3/3  preprocessing", flush=True)
    preprocess.build_cache(a.size)
    print(f"Done: {slices_file(a.size)}")


if __name__ == "__main__":
    main()
