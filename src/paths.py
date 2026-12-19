"""paths.py - every location used by the code. Set STRIDE_DATA or STRIDE_OUTPUTS to keep them on another disk."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("STRIDE_DATA", ROOT / "data"))
OUTPUTS = Path(os.environ.get("STRIDE_OUTPUTS", ROOT / "outputs"))

SPLITS = ROOT / "data" / "splits"                   # shipped with the code
RAW_FIGSHARE = DATA / "raw" / "figshare_1512427"    # the four zip files and cvind.mat
MAT_DIR = DATA / "raw" / "mat_files"                # 1.mat ... 3064.mat, extracted by 01_prepare_data.py
RAW_EXTERNAL = DATA / "raw" / "external"
SLICES = DATA / "processed" / "slices_256.npz"
EXTERNAL_SLICES = DATA / "processed" / "external_256.npz"
EXTERNAL_INDEX = DATA / "processed" / "external_index.csv"

RUNS = OUTPUTS / "runs"                             # one folder per training run
SCORES = OUTPUTS / "scores"                         # per-slice scores and predictions on shifted images
RESULTS = OUTPUTS / "results"                       # tables and summaries of the analyses
FIGURES = OUTPUTS / "figures"


def slices_file(size: int = 256) -> Path:
    """Preprocessed slices at another input size (only the model selection uses 384)."""
    return SLICES if size == 256 else SLICES.with_name(f"slices_{size}.npz")


def run_dir(split: str, fold: int, seed: int) -> Path:
    """Folder of one training run: model.pt, result.json and predictions.npz."""
    return RUNS / split / f"fold{fold}_seed{seed}"
