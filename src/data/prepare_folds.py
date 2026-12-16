"""
prepare_folds.py - extract the Figshare .mat files and read patient, label and official fold of every slice.

The official folds (cvind.mat) are patient-wise: no patient ID appears in two folds.
"""
import zipfile

import h5py
import numpy as np
import pandas as pd

from src.config import CLASSES
from src.paths import MAT_DIR, RAW_FIGSHARE, SPLITS

N_SLICES = 3064


def extract():
    """Unzip 1.mat ... 3064.mat into data/raw/mat_files/ (files already extracted are skipped)."""
    MAT_DIR.mkdir(parents=True, exist_ok=True)
    for z in sorted(RAW_FIGSHARE.glob("brainTumorDataPublic_*.zip")):
        with zipfile.ZipFile(z) as zf:
            for info in zf.infolist():
                if not info.filename.endswith(".mat"):
                    continue
                dest = MAT_DIR / info.filename.split("/")[-1]
                if not (dest.exists() and dest.stat().st_size == info.file_size):
                    dest.write_bytes(zf.read(info))
    missing = [i for i in range(1, N_SLICES + 1) if not (MAT_DIR / f"{i}.mat").exists()]
    if missing or not (RAW_FIGSHARE / "cvind.mat").exists():
        raise SystemExit(f"{len(missing)} of {N_SLICES} .mat files are missing. Put the four brainTumorDataPublic_*.zip "
                         f"files and cvind.mat into {RAW_FIGSHARE}")


def build_folds() -> pd.DataFrame:
    """slice_id, pid, label (1-3 as in the .mat files), class_name, fold, read from the raw files."""
    with h5py.File(RAW_FIGSHARE / "cvind.mat", "r") as f:
        cv = np.array(f["cvind"]).ravel().astype(int)
    assert len(cv) == N_SLICES and set(cv) == {1, 2, 3, 4, 5}, "unexpected cvind.mat"
    rows = []
    for i in range(1, N_SLICES + 1):
        with h5py.File(MAT_DIR / f"{i}.mat", "r") as f:
            label = int(np.array(f["cjdata"]["label"]).ravel()[0])
            pid = "".join(chr(int(c)) for c in np.array(f["cjdata"]["PID"]).ravel())
        rows.append({"slice_id": i, "pid": pid, "label": label, "class_name": CLASSES[label - 1], "fold": int(cv[i - 1])})
    df = pd.DataFrame(rows)
    assert df.groupby("pid").fold.nunique().max() == 1, "a patient appears in two folds"
    assert df.groupby("pid").label.nunique().max() == 1, "a patient has two labels"
    return df


def check_shipped_folds():
    """The shipped folds_5cv.csv must describe exactly the downloaded files."""
    a, b = build_folds(), pd.read_csv(SPLITS / "folds_5cv.csv", dtype={"pid": str})
    if not a.equals(b[a.columns]):
        raise SystemExit("data/splits/folds_5cv.csv does not match the downloaded data")
