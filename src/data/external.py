"""
external.py - axial slices from three external 3D cohorts. They are only used for testing, never for training.

  pitnet   pituitary tumor   <id>_T1.nii.gz and <id>_tumor_f.nii.gz
  upenn    glioblastoma      <patient>/T1POST/*.dcm and <patient>/SEG/*.dcm (DICOM segmentation)
  hwang    meningioma        data/tumors/<patient>/<date>/{T1CE,truth}.nii.gz; the earliest study of each patient
The tumor mask only SELECTS the slices: the slice with the largest tumor area, and every 7 mm from it while tumor is
present. The slices are turned like the Figshare slices and get the same preprocessing. Finished patients are cached.
"""
import numpy as np
import pandas as pd

from src.data.preprocess import process_slice
from src.paths import DATA, EXTERNAL_INDEX, EXTERNAL_SLICES, RAW_EXTERNAL
from src.utils.progress import Progress

STEP_MM = 7.0
COHORTS = {"hwang": 0, "upenn": 1, "pitnet": 2}          # cohort -> label


def select_slices(area, z_mm) -> np.ndarray:
    if area.max() <= 0:
        return np.array([], int)
    z0, out = z_mm[int(np.argmax(area))], set()
    for k in range(int(np.floor((z_mm.min() - z0) / STEP_MM)), int(np.ceil((z_mm.max() - z0) / STEP_MM)) + 1):
        j = int(np.argmin(np.abs(z_mm - (z0 + k * STEP_MM))))
        if abs(z_mm[j] - (z0 + k * STEP_MM)) <= 1.0 and area[j] > 0:
            out.add(j)
    return np.array(sorted(out), int)


def read_nifti(image_file, mask_file):
    """Returns (function slice index -> 2D image, slice position in mm, tumor area per slice)."""
    import nibabel as nib
    im, mk = (nib.as_closest_canonical(nib.load(str(f))) for f in (image_file, mask_file))
    a, m = np.asarray(im.dataobj, dtype=np.float32), np.asarray(mk.dataobj) > 0
    a, m = (v[..., 0] if v.ndim == 4 else v for v in (a, m))
    assert a.shape == m.shape, (a.shape, m.shape)
    z = im.affine[2, 3] + im.affine[2, 2] * np.arange(a.shape[2])
    return (lambda j: a[::-1, ::-1, j].T.copy()), z, m.sum((0, 1)).astype(float)


def read_upenn(folder):
    """DICOM series and DICOM segmentation. Segmentation frames are matched to the slices in patient coordinates,
    because some of them are stored with reversed rows or columns."""
    import pydicom
    ds = [pydicom.dcmread(f) for f in (folder / "T1POST").glob("*.dcm")]
    ori = np.array(ds[0].ImageOrientationPatient, float)
    row_t, col_t = ori[:3], ori[3:]
    normal = np.cross(row_t, col_t)
    ds.sort(key=lambda d: np.array(d.ImagePositionPatient, float) @ normal)
    if any(w in str(getattr(ds[0], "SeriesDescription", "")).upper() for w in ("T2", "FLAIR")):
        raise ValueError("not a T1 series")
    vol = np.stack([d.pixel_array.astype(np.float32) * float(getattr(d, "RescaleSlope", 1)) + float(getattr(d, "RescaleIntercept", 0)) for d in ds])
    ps_r, ps_c = (float(v) for v in ds[0].PixelSpacing)
    origin = np.array([np.array(d.ImagePositionPatient, float) for d in ds])
    z = origin @ normal
    seg = pydicom.dcmread(next((folder / "SEG").glob("*.dcm")))
    frames = seg.pixel_array if seg.pixel_array.ndim == 3 else seg.pixel_array[None]
    shared = seg.SharedFunctionalGroupsSequence[0]
    so = np.array(shared.PlaneOrientationSequence[0].ImageOrientationPatient, float)
    row_s, col_s = so[:3], so[3:]
    ss_r, ss_c = (float(v) for v in shared.PixelMeasuresSequence[0].PixelSpacing)
    if min(abs(row_s @ row_t), abs(col_s @ col_t)) < 0.999 or abs(ss_r - ps_r) > 1e-3 or abs(ss_c - ps_c) > 1e-3:
        raise ValueError("the segmentation grid does not fit the image grid")
    mask, (R, C) = np.zeros(vol.shape, bool), vol.shape[1:]
    for frame, g in zip(frames, seg.PerFrameFunctionalGroupsSequence):
        f, p = frame > 0, np.array(g.PlanePositionSequence[0].ImagePositionPatient, float)
        if col_s @ col_t < 0:
            p, f = p + (f.shape[0] - 1) * ss_r * col_s, f[::-1]
        if row_s @ row_t < 0:
            p, f = p + (f.shape[1] - 1) * ss_c * row_s, f[:, ::-1]
        j = int(np.argmin(np.abs(z - p @ normal)))
        if abs(z[j] - p @ normal) >= 0.5:
            continue
        dr, dc = (p - origin[j]) @ col_t / ps_r, (p - origin[j]) @ row_t / ps_c
        if abs(dr - round(dr)) > 0.25 or abs(dc - round(dc)) > 0.25:
            raise ValueError("the segmentation is not on the pixel grid of the image")
        r0, c0 = int(round(dr)), int(round(dc))
        rs, cs = slice(max(r0, 0), min(r0 + f.shape[0], R)), slice(max(c0, 0), min(c0 + f.shape[1], C))
        mask[j, rs, cs] |= f[rs.start - r0: rs.stop - r0, cs.start - c0: cs.stop - c0]
    return (lambda j: vol[j]), z, mask.sum((1, 2)).astype(float)


def find_cases(cohort) -> list:
    """[(patient ID, function that loads the patient)]"""
    d = RAW_EXTERNAL / cohort
    if cohort == "pitnet":
        pairs = [(f, f.with_name(f.name.replace("_T1.nii.gz", "_tumor_f.nii.gz"))) for f in sorted(d.glob("*_T1.nii.gz"))]
        return [(f.name.split("_")[0], (lambda f=f, m=m: read_nifti(f, m))) for f, m in pairs if m.exists()]
    if cohort == "upenn":
        return [(p.name, (lambda p=p: read_upenn(p))) for p in sorted(d.glob("*")) if (p / ".done").exists()]
    out = []
    for p in sorted(x for x in (d / "data" / "tumors").glob("*") if x.is_dir()):
        studies = sorted(x for x in p.iterdir() if (x / "T1CE.nii.gz").exists() and (x / "truth.nii.gz").exists())
        if studies:
            out.append((p.name, (lambda s=studies[0]: read_nifti(s / "T1CE.nii.gz", s / "truth.nii.gz"))))
    return out


def prepare():
    """All cohorts -> data/processed/external_256.npz and external_index.csv (one row per slice)."""
    images, index, skipped = [], [], []
    for cohort, label in COHORTS.items():
        cases, cache = find_cases(cohort), DATA / "processed" / "external_cache" / cohort
        if not cases:
            raise SystemExit(f"No patients in {RAW_EXTERNAL / cohort}: run scripts/13_download_external.py {cohort}")
        cache.mkdir(parents=True, exist_ok=True)
        bar = Progress(len(cases))
        for pid, load in cases:
            f = cache / f"{pid}.npz"
            if not f.exists():
                try:
                    get, z, area = load()
                except Exception as e:  # noqa: BLE001 - one unreadable patient must not stop the cohort
                    skipped.append((cohort, pid, str(e)[:100]))
                    bar.step(f"{cohort} {pid}: skipped")
                    continue
                sel = select_slices(area, z)
                im = np.stack([process_slice(get(j))[0] for j in sel]) if len(sel) else np.zeros((0, 256, 256), np.uint8)
                tmp = f.with_name("tmp_" + f.name)
                np.savez_compressed(tmp, image=im, z_mm=np.asarray(z[sel], float))
                tmp.replace(f)
            with np.load(f) as q:
                images.append(q["image"])
                index += [{"pid": f"{cohort}:{pid}", "cohort": cohort, "label": label, "z_mm": v} for v in q["z_mm"]]
            bar.step(f"{cohort} {pid}")
    np.savez_compressed(EXTERNAL_SLICES, image=np.concatenate(images))
    D = pd.DataFrame(index)
    D.to_csv(EXTERNAL_INDEX, index=False)
    print(D.groupby("cohort").agg(patients=("pid", "nunique"), slices=("pid", "size")).to_string())
    for s in skipped:
        print("skipped:", *s)
