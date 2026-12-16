"""
preprocess.py - from a raw slice to a 256 x 256 uint8 image.

  1. clip the slice to its own [0.5, 99.5] percentiles and rescale to [0, 1];
  2. find the head from the image only (threshold 0.08, closing, components of at least 0.5 % of the slice, filled);
  3. crop the head box with a margin of 8 pixels, pad to a square, resize to 256 x 256.
The tumor mask is never used, except to check that the crop removes no tumor pixel.
"""
import h5py
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from src.config import IMAGE_SIZE
from src.paths import MAT_DIR, SLICES, SPLITS
from src.utils.progress import Progress

MARGIN, HEAD_THRESHOLD, MIN_COMPONENT = 8, 0.08, 0.005


def read_mat(slice_id: int):
    """Image (float32) and tumor mask (bool) of one slice; MATLAB stores them transposed."""
    with h5py.File(MAT_DIR / f"{slice_id}.mat", "r") as f:
        return np.array(f["cjdata"]["image"]).T.astype(np.float32), np.array(f["cjdata"]["tumorMask"]).T.astype(bool)


def normalize(img: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(img, [0.5, 99.5])
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def head_mask(norm: np.ndarray) -> np.ndarray:
    fg = ndimage.binary_closing(norm > HEAD_THRESHOLD, iterations=3)
    lab, n = ndimage.label(fg)
    if n == 0:
        return np.ones_like(fg)
    sizes = ndimage.sum(fg, lab, range(1, n + 1))
    keep = np.isin(lab, 1 + np.flatnonzero(sizes >= MIN_COMPONENT * fg.size))
    if not keep.any():
        keep = lab == 1 + int(np.argmax(sizes))
    return ndimage.binary_fill_holes(keep)


def process_slice(img: np.ndarray):
    """Returns the 256 x 256 uint8 image and the crop box (y0, y1, x0, x1)."""
    norm = normalize(img)
    ys, xs = np.nonzero(head_mask(norm))
    y0, y1 = max(ys.min() - MARGIN, 0), min(ys.max() + 1 + MARGIN, img.shape[0])
    x0, x1 = max(xs.min() - MARGIN, 0), min(xs.max() + 1 + MARGIN, img.shape[1])
    a = norm[y0:y1, x0:x1]
    s = max(a.shape)
    sq = np.zeros((s, s), a.dtype)
    oy, ox = (s - a.shape[0]) // 2, (s - a.shape[1]) // 2
    sq[oy:oy + a.shape[0], ox:ox + a.shape[1]] = a
    im = np.asarray(Image.fromarray(sq).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR), dtype=np.float32)
    return np.clip(im * 255 + 0.5, 0, 255).astype(np.uint8), (y0, y1, x0, x1)


def build_cache():
    """Preprocess all slices into data/processed/slices_256.npz (row order = data/splits/folds_5cv.csv)."""
    df = pd.read_csv(SPLITS / "folds_5cv.csv", dtype={"pid": str})
    image, lost = np.zeros((len(df), IMAGE_SIZE, IMAGE_SIZE), np.uint8), 0
    bar = Progress(-(-len(df) // 500))
    for i, sid in enumerate(df.slice_id):
        img, tumor = read_mat(sid)
        image[i], (y0, y1, x0, x1) = process_slice(img)
        lost += int(tumor.sum() - tumor[y0:y1, x0:x1].sum())
        if (i + 1) % 500 == 0 or i + 1 == len(df):
            bar.step(f"{i + 1} slices preprocessed")
    if lost:
        raise SystemExit(f"the head crop removed {lost} tumor pixels")
    SLICES.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SLICES, image=image, slice_id=df.slice_id.values.astype(np.int32), label=(df.label.values - 1).astype(np.int8))
