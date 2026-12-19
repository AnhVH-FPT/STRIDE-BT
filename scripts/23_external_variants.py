#!/usr/bin/env python3
"""
23_external_variants.py - exploratory: do other preprocessing choices change the external results of step 14?

Six variants of the external slices (step 14 = "main"); all are test only, no network is trained again, and the tumor
mask never reaches a network:
  b1  intensity harmonization: the nonzero pixels of every slice are mapped by quantile matching (101 quantiles) onto
      the mean quantile function of the Figshare slices; background stays 0
  b2  skull stripping with SynthStrip (Hoopes et al., NeuroImage 2022) of every UPenn-GBM and PitNET volume, then the
      same slices as main are cut again; Hwang is already skull-stripped and stays unchanged
  b3  adaptive batch normalization: the batch-normalization statistics of every network are estimated again on the main
      slices of each cohort (batches of 64, no labels, no gradient)
  c1  no tumor mask at all: slices every 7 mm from the slice with the largest head area, kept while the head area is at
      least half of that maximum (head = pixels above 0.1 x the 99th percentile of the volume)
  c2  6-mm slabs: each main slice replaced by the mean of the slices within +-3 mm
  c3  matched scale: each main slice shrunk (zero padding, never enlarged) so that its share of nonzero pixels equals
      the Figshare median
Reported per variant: recall of each cohort's class (= patient accuracy, one class per cohort, 95 % Wilson interval);
balanced recall and macro one-vs-rest AUROC over the pooled cohorts with patient bootstrap 95 % intervals (2,000);
share of non-glioma patients called glioma. Site and class are confounded, so these numbers describe, not prove.

b2 needs the SynthStrip network: copy mri_synthstrip (the Python script of the FreeSurfer synthstrip image) as
mri_synthstrip.py and the weights synthstrip.1.pt into one folder (default ~/.synthstrip; option --synthstrip).
Input:   data/raw/external/, data/processed/external_256.npz + external_index.csv (14), outputs/runs/patient/
Output:  data/processed/external_256_<v>.npz (+ external_index_c1.csv), outputs/scores/external_<v>_patients.parquet,
         outputs/results/external_variants.csv, external_variants.json
Usage:   python scripts/23_external_variants.py [--variants b1 b2 b3 c1 c2 c3] [--synthstrip DIR]
"""
import argparse
import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

from src.config import FOLDS, SEEDS  # noqa: E402
from src.data.external import COHORTS, STEP_MM, find_cases  # noqa: E402
from src.data.preprocess import process_slice  # noqa: E402
from src.paths import DATA, EXTERNAL_INDEX, EXTERNAL_SLICES, RESULTS, SCORES, SLICES, run_dir  # noqa: E402
from src.utils.progress import Progress  # noqa: E402

VARIANTS = ("b1", "b2", "b3", "c1", "c2", "c3")
CACHE = DATA / "processed" / "external_cache"


def slices_of(v):
    return EXTERNAL_SLICES if v in ("main", "b3") else EXTERNAL_SLICES.with_name(f"external_256_{v}.npz")


def index_of(v):
    return EXTERNAL_INDEX.with_name("external_index_c1.csv") if v == "c1" else EXTERNAL_INDEX


def _save(path, **arrays):
    tmp = path.with_name("tmp_" + path.name)
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


# ------------------------------------------------------------------ b1, c3: from the main slices
def harmonize(main):
    q = np.linspace(0, 1, 101)

    def qfun(im):
        v = im[im > 0].astype(np.float64)
        return np.quantile(v, q) if v.size else None
    ref = np.mean([f for f in map(qfun, np.load(SLICES)["image"]) if f is not None], 0)
    out = np.zeros_like(main)
    for i, im in enumerate(main):
        f = qfun(im)
        if f is not None:
            m, (u, j) = im > 0, np.unique(f, return_index=True)          # strictly increasing quantiles for np.interp
            o = np.zeros(im.shape)
            o[m] = np.interp(im[m].astype(np.float64), u, ref[j])
            out[i] = np.clip(np.rint(o), 0, 255).astype(np.uint8)
    return out


def match_scale(main):
    fig = np.load(SLICES)["image"]
    target = float(np.median((fig > 0).reshape(len(fig), -1).mean(1)))
    s = np.minimum(1.0, np.sqrt(target / np.maximum((main > 0).reshape(len(main), -1).mean(1), 1e-6)))
    out = main.copy()
    for i in np.flatnonzero(s < 0.995):
        n = max(int(round(256 * s[i])), 8)
        o = (256 - n) // 2
        out[i] = 0
        out[i, o:o + n, o:o + n] = np.asarray(Image.fromarray(main[i]).resize((n, n), Image.BILINEAR))
    return out


# ------------------------------------------------------------------ b2: SynthStrip
class SynthStrip:
    """Brain mask as mri_synthstrip: conform to 1 mm LIA, crop, pad to multiples of 64 (192-320), scale by the 99th
    percentile, predict the signed distance, resample back, mask = distance < 1 mm, largest component, holes filled."""

    def __init__(self, folder):
        import torch
        src = (folder / "mri_synthstrip.py").read_text(encoding="utf-8")
        mod = types.ModuleType("synthstrip_net")
        mod.__dict__.update({"torch": torch, "nn": torch.nn, "np": np})
        exec(compile(src[src.index("class StripModel"):src.index("with torch.no_grad():")], "mri_synthstrip.py", "exec"), mod.__dict__)
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = mod.StripModel()
        self.net.load_state_dict(torch.load(folder / "synthstrip.1.pt", map_location="cpu", weights_only=False)["model_state_dict"])
        self.net.to(self.dev).eval()

    @staticmethod
    def _fit(a, shape):
        out, src, dst, off = np.zeros(shape, a.dtype), [], [], []
        for n, m in zip(a.shape, shape):
            d = (m - n) // 2
            off.append(d)
            src.append(slice(max(-d, 0), max(-d, 0) + min(n, m)))
            dst.append(slice(max(d, 0), max(d, 0) + min(n, m)))
        out[tuple(dst)] = a[tuple(src)]
        return out, np.array(off)

    def __call__(self, data, aff):
        import nibabel as nib
        import nibabel.processing as nibp
        import torch
        data = np.nan_to_num(np.asarray(data, np.float32))
        ext = np.abs(aff[:3, :3]) @ np.array(data.shape)
        shape = tuple(int(np.ceil(e)) + 2 for e in (ext[0], ext[2], ext[1]))
        conf = nibp.conform(nib.Nifti1Image(data, aff), out_shape=shape, voxel_size=(1.0, 1.0, 1.0), order=0, cval=0, orientation="LIA")
        c = np.asarray(conf.dataobj, np.float32)
        nz = np.argwhere(c != 0)
        lo, hi = nz.min(0), nz.max(0) + 1
        crop = c[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        tgt = np.clip(np.ceil(np.array(crop.shape) / 64).astype(int) * 64, 192, 320)
        x, off = self._fit(crop, tuple(tgt))
        x = np.clip((x - x.min()) / np.percentile(x - x.min(), 99), 0, 1)
        with torch.no_grad():
            sdt = self.net(torch.from_numpy(x[None, None]).to(self.dev)).squeeze().float().cpu().numpy()
        full = np.full(c.shape, 100.0, np.float32)
        src = tuple(slice(max(o, 0), max(o, 0) + min(n, m)) for o, n, m in zip(off, crop.shape, tgt))
        dst = tuple(slice(lo[i] + max(-off[i], 0), lo[i] + max(-off[i], 0) + min(crop.shape[i], tgt[i])) for i in range(3))
        full[dst] = sdt[src]
        m = np.asarray(nibp.resample_from_to(nib.Nifti1Image(full, conf.affine), (data.shape, aff), order=1, cval=100.0).dataobj) < 1.0
        lab, n = ndimage.label(m)
        if n > 1:
            m = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
        m = ndimage.binary_fill_holes(m)
        return data * m + min(float(data.min()), 0.0) * ~m


def stripped_loader(cohort, path_of, strip):
    """Like the loaders of src/data/external.py, but the volume is skull-stripped first (NIfTI: PitNET; DICOM: UPenn)."""
    import nibabel as nib
    if cohort == "pitnet":
        im = nib.as_closest_canonical(nib.load(str(path_of)))
        a = np.asarray(im.dataobj, dtype=np.float32)
        a = strip(a[..., 0] if a.ndim == 4 else a, im.affine)
        z = im.affine[2, 3] + im.affine[2, 2] * np.arange(a.shape[2])
        return (lambda j: a[::-1, ::-1, j].T.copy()), z
    import pydicom
    ds = [pydicom.dcmread(f) for f in (path_of / "T1POST").glob("*.dcm")]
    ori = np.array(ds[0].ImageOrientationPatient, float)
    row_t, col_t = ori[:3], ori[3:]
    normal = np.cross(row_t, col_t)
    ds.sort(key=lambda d: np.array(d.ImagePositionPatient, float) @ normal)
    vol = np.stack([d.pixel_array.astype(np.float32) * float(getattr(d, "RescaleSlope", 1)) + float(getattr(d, "RescaleIntercept", 0)) for d in ds])
    ps_r, ps_c = (float(v) for v in ds[0].PixelSpacing)
    o0 = np.array(ds[0].ImagePositionPatient, float)
    dz = (np.array(ds[-1].ImagePositionPatient, float) - o0) / max(len(ds) - 1, 1)
    aff = np.eye(4)                                     # voxel (col, row, slice) -> patient LPS, then to RAS
    aff[:3, 0], aff[:3, 1], aff[:3, 2], aff[:3, 3] = row_t * ps_c, col_t * ps_r, dz, o0
    aff = np.diag([-1, -1, 1, 1]) @ aff
    vol = strip(vol.transpose(2, 1, 0), aff).transpose(2, 1, 0)
    z = np.array([np.array(d.ImagePositionPatient, float) for d in ds]) @ normal
    return (lambda j: vol[j]), z


def skull_strip(main, index, folder):
    if not (folder / "synthstrip.1.pt").exists():
        sys.exit(f"b2 needs mri_synthstrip.py and synthstrip.1.pt in {folder} (see the top of this script)")
    strip, out = SynthStrip(folder), main.copy()
    raw = DATA / "raw" / "external"
    todo = [(c, p) for c in ("upenn", "pitnet") for p in index[index.cohort == c].pid.str.split(":", n=1).str[1].unique()]
    bar = Progress(len(todo))
    for c, p in todo:
        rows = index.index[index.pid == f"{c}:{p}"].values
        f = CACHE / "b2" / c / f"{p}.npz"
        if not f.exists():
            get, z = stripped_loader(c, raw / c / f"{p}_T1.nii.gz" if c == "pitnet" else raw / c / p, strip)
            js = [int(np.argmin(np.abs(z - v))) for v in index.z_mm.values[rows]]
            f.parent.mkdir(parents=True, exist_ok=True)
            _save(f, image=np.stack([process_slice(get(j))[0] for j in js]))
        with np.load(f) as q:
            out[rows] = q["image"]
        bar.step(f"b2 {c} {p}")
    return out


# ------------------------------------------------------------------ c1, c2: from the volumes
def volume_variants(cohort, pid, load, z_main):
    f = CACHE / "c" / cohort / f"{pid}.npz"
    if not f.exists():
        get, z, _ = load()
        z = np.asarray(z, float)
        vol = [get(j) for j in range(len(z))]                          # images only
        ref = 0.1 * np.percentile(np.stack([v[::4, ::4] for v in vol]), 99)
        area = np.array([(v > ref).sum() for v in vol], float)
        z0, sel = z[int(area.argmax())], []
        for k in range(int(np.floor((z.min() - z0) / STEP_MM)), int(np.ceil((z.max() - z0) / STEP_MM)) + 1):
            j = int(np.argmin(np.abs(z - (z0 + STEP_MM * k))))
            if abs(z[j] - (z0 + STEP_MM * k)) <= 1.0 and area[j] >= 0.5 * area.max() and j not in sel:
                sel.append(j)
        c2 = [process_slice(np.mean([vol[i] for i in np.flatnonzero(np.abs(z - v) <= 3.0 + 1e-6)], 0).astype(np.float32))[0] for v in z_main]
        f.parent.mkdir(parents=True, exist_ok=True)
        _save(f, c1=np.stack([process_slice(vol[j])[0] for j in sel]), c1_z=z[sel],
              c2=np.stack(c2) if c2 else np.zeros((0, 256, 256), np.uint8))
    with np.load(f) as q:
        return q["c1"], q["c1_z"], q["c2"]


def thick_and_maskless(main, index):
    c2, rows1, img1 = main.copy(), [], []
    cases = {c: dict(find_cases(c)) for c in COHORTS}
    todo = [(c, full.split(":", 1)[1], full) for c in COHORTS for full in index[index.cohort == c].pid.unique()]
    bar = Progress(len(todo))
    for c, p, full in todo:
        rows = index.index[index.pid == full].values
        a, z1, b = volume_variants(c, p, cases[c][p], index.z_mm.values[rows])
        c2[rows] = b
        img1.append(a)
        rows1 += [{"pid": full, "cohort": c, "label": COHORTS[c], "z_mm": v} for v in z1]
        bar.step(f"c1/c2 {c} {p}")
    pd.DataFrame(rows1).to_csv(index_of("c1"), index=False)
    return np.concatenate(img1), c2


def make_slices(variants, folder):
    if not EXTERNAL_SLICES.exists():
        sys.exit("Run scripts/14_evaluate_external.py first")
    main, index = np.load(EXTERNAL_SLICES)["image"], pd.read_csv(EXTERNAL_INDEX, dtype={"pid": str})
    if "b1" in variants and not slices_of("b1").exists():
        _save(slices_of("b1"), image=harmonize(main))
    if "c3" in variants and not slices_of("c3").exists():
        _save(slices_of("c3"), image=match_scale(main))
    if "b2" in variants and not slices_of("b2").exists():
        _save(slices_of("b2"), image=skull_strip(main, index, folder))
    if {"c1", "c2"} & set(variants) and not (slices_of("c1").exists() and slices_of("c2").exists()):
        c1, c2 = thick_and_maskless(main, index)
        _save(slices_of("c1"), image=c1)
        _save(slices_of("c2"), image=c2)


# ------------------------------------------------------------------ predictions
def adapt_batch_norm(net, image):
    """Batch-normalization statistics estimated again as the average over batches of 64 slices; nothing else changes."""
    import torch
    bns = [m for m in net.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
        m.train()
    with torch.no_grad():
        for s in range(0, len(image), 64):
            x = image[s:s + 64].cuda().unsqueeze(1).float().div_(255.0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                net(x.contiguous(memory_format=torch.channels_last))
    for m in bns:
        m.eval()


def predict_variant(v):
    import torch

    from src.evaluation.patients import build, log_probs, run_density, temperatures
    from src.training.model import load_model, predict
    index = pd.read_csv(index_of(v), dtype={"pid": str})
    image = torch.from_numpy(np.load(slices_of(v))["image"])
    temp, members, dens, bar = temperatures(), [], [], Progress(len(FOLDS) * len(SEEDS))
    for k in FOLDS:
        for s in SEEDS:
            path = run_dir("patient", k, s) / "model.pt"
            if v == "b3":                                              # one adapted copy of the network per cohort
                lg, ft = np.zeros((len(index), 3), np.float32), np.zeros((len(index), 2048), np.float16)
                for c in COHORTS:
                    i = np.flatnonzero(index.cohort.values == c)
                    net = load_model(path)
                    adapt_batch_norm(net, image[i])
                    lg[i], ft[i] = predict(net, image[i])
            else:
                lg, ft = predict(load_model(path), image)
            members.append(log_probs(lg, temp[(k, s)]))
            dens.append(run_density("patient", k, s)(ft.astype(np.float64)))
            bar.step(f"{v} fold {k} seed {s}")
    return build(index[["pid", "cohort", "label"]], members, dens)


# ------------------------------------------------------------------ evaluation
def _auc(s, y):
    r, n1 = rankdata(s), y.sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def _stats(y, p):
    return [float((p[y == c].argmax(1) == c).mean()) for c in range(3)], [float(_auc(p[:, c], y == c)) for c in range(3)]


def wilson(k, n, z=1.959964):
    c, h = (k + z * z / 2) / (n + z * z), z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return [float(c - h), float(c + h)]


def evaluate(variants):
    out, rows = {}, []
    for v in ("main", *variants):
        f = SCORES / ("external_patients.parquet" if v == "main" else f"external_{v}_patients.parquet")
        if not f.exists():
            continue
        E = pd.read_parquet(f)
        y, p, rng = E.label.values, E[["p0", "p1", "p2"]].values, np.random.default_rng(20261215)
        rec, au = _stats(y, p)
        groups, boot = [np.flatnonzero(y == c) for c in range(3)], []
        for _ in range(2000):
            i = np.concatenate([rng.choice(g, len(g)) for g in groups])
            r_, a_ = _stats(y[i], p[i])
            boot.append((np.mean(r_), np.mean(a_)))
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        n = [len(g) for g in groups]
        out[v] = {"patients": n, "recall": rec, "recall_wilson": [wilson(round(r * m), m) for r, m in zip(rec, n)],
                  "balanced_recall": [float(np.mean(rec)), float(lo[0]), float(hi[0])], "auroc": au,
                  "macro_auroc": [float(np.mean(au)), float(lo[1]), float(hi[1])],
                  "non_glioma_called_glioma": float((p[y != 1].argmax(1) == 1).mean())}
        rows.append({"variant": v, "recall meningioma (hwang)": rec[0], "recall glioma (upenn)": rec[1], "recall pituitary (pitnet)": rec[2],
                     "balanced recall": np.mean(rec), "CI low": lo[0], "CI high": hi[0], "macro AUROC": np.mean(au),
                     "AUROC CI low": lo[1], "AUROC CI high": hi[1], "non-glioma called glioma": out[v]["non_glioma_called_glioma"]})
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "external_variants.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    T = pd.DataFrame(rows)
    T.round(4).to_csv(RESULTS / "external_variants.csv", index=False)
    print(T.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    ap.add_argument("--synthstrip", type=Path, default=Path.home() / ".synthstrip", help="folder with mri_synthstrip.py and synthstrip.1.pt")
    a = ap.parse_args()
    make_slices(a.variants, a.synthstrip)
    for v in a.variants:
        f = SCORES / f"external_{v}_patients.parquet"
        if not f.exists():
            predict_variant(v).to_parquet(f, index=False)
    evaluate(a.variants)


if __name__ == "__main__":
    main()
