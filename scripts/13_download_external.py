#!/usr/bin/env python3
"""
13_download_external.py - download the three external cohorts (optional; about 70 GB to download, 90 GB on disk; test only).

  pitnet   Pandit et al., Scientific Data 2025, Figshare 10.6084/m9.figshare.27894084, about 32 GB. Only the T1 volumes
           and tumor masks are read out of the large zip file on the server.
  upenn    UPenn-GBM (Bakas et al., Scientific Data 2022) from the NCI Imaging Data Commons, about 15 GB. One
           post-contrast T1 series and its tumor segmentation per patient.
  hwang    meningioma cohort (Hwang et al., Journal of Imaging 2022), Zenodo 10.5281/zenodo.5945963, about 21 GB.
Finished files are skipped and stopped downloads continue. Check the license of each data set before using it.

Output:  data/raw/external/{pitnet,upenn,hwang}/
Usage:   python scripts/13_download_external.py pitnet upenn hwang [--limit 2]
"""
import argparse
import hashlib
import io
import sys
import tarfile
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests  # noqa: E402

from src.paths import RAW_EXTERNAL  # noqa: E402
from src.utils.progress import Progress  # noqa: E402

AGENT = {"User-Agent": "stride-bt-download/1.0"}
HWANG_URL = "https://zenodo.org/api/records/5945963/files/Nii_data.tar.gz/content"
HWANG_MD5 = "c3b2ce5fbad44e1885ac73a03be9d38b"


def get(url, **kw):
    """GET with retries: a lost connection only causes a pause."""
    wait = 5
    while True:
        try:
            r = requests.get(url, headers={**AGENT, **kw.pop("headers", {})}, timeout=180, **kw)
            if r.status_code < 400:
                return r
            if r.status_code not in (408, 429) and r.status_code < 500:
                r.raise_for_status()
            why = f"HTTP {r.status_code}"
        except (requests.ConnectionError, requests.Timeout) as e:
            why = type(e).__name__
        print(f"network ({why}): new attempt in {wait} s", flush=True)
        time.sleep(wait)
        wait = min(2 * wait, 300)


class RemoteFile(io.RawIOBase):
    """A file on a web server that can be read in pieces, so that a zip file can be opened without downloading it all."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(self._range(0, 0).headers["Content-Range"].split("/")[1])

    def _range(self, a, b):
        r = get(self.url, headers={"Range": f"bytes={a}-{b}"})
        if r.status_code != 206:
            raise SystemExit("the server does not support partial downloads")
        return r

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        d = self._range(self.pos, self.pos + n - 1).content
        buf[:len(d)] = d
        self.pos += len(d)
        return len(d)


def pitnet(out, limit):
    meta = get("https://api.figshare.com/v2/articles/27894084").json()
    url = next(f["download_url"] for f in meta["files"] if f["name"].endswith(".zip"))
    z = zipfile.ZipFile(io.BufferedReader(RemoteFile(url), buffer_size=8 << 20))
    files = sorted((i for i in z.infolist() if not i.filename.startswith("__MACOSX")
                    and i.filename.endswith(("_T1.nii.gz", "_tumor_f.nii.gz"))), key=lambda i: i.filename)
    files = files[: 2 * limit] if limit else files
    dest = lambda i: out / Path(i.filename).name  # noqa: E731
    todo = [i for i in files if not (dest(i).exists() and dest(i).stat().st_size == i.file_size)]
    bar = Progress(len(files), len(files) - len(todo))
    for i in todo:
        part = dest(i).with_suffix(".part")
        with z.open(i) as src, open(part, "wb") as f:
            while b := src.read(8 << 20):
                f.write(b)
        part.replace(dest(i))
        bar.step(dest(i).name)


def upenn(out, limit):
    from idc_index import index
    c = index.IDCClient()
    rows = []
    for pid, g in c.index[c.index.collection_id == "upenn_gbm"].groupby("PatientID"):
        name = g.SeriesDescription.fillna("")
        t1 = g[(g.Modality == "MR") & name.str.contains("post", case=False) & name.str.contains("Processed_CaPTk")].copy()
        t1["followup"] = t1.SeriesDescription.str.contains(r"_T\b|_TERA|_T\s*:", regex=True)
        for _, s in t1.sort_values(["followup", "StudyDate"]).iterrows():        # first scan of the patient first
            seg = g[(g.Modality == "SEG") & (g.StudyInstanceUID == s.StudyInstanceUID)].copy()
            if len(seg):                                                        # radiologist-corrected before automatic
                seg["ai"] = seg.SeriesDescription.str.contains("AI segmentation", na=False)
                rows.append((pid, s.SeriesInstanceUID, seg.sort_values("ai").SeriesInstanceUID.iloc[0]))
                break
    rows = rows[:limit] if limit else rows
    todo = [r for r in rows if not (out / r[0] / ".done").exists()]
    bar = Progress(len(rows), len(rows) - len(todo))
    for pid, t1_uid, seg_uid in todo:
        for kind, uid in (("T1POST", t1_uid), ("SEG", seg_uid)):
            c.download_from_selection(downloadDir=str(out / pid / kind), seriesInstanceUID=[uid], dirTemplate=None, quiet=True, show_progress_bar=False)
            if not any((out / pid / kind).glob("*.dcm")):
                raise SystemExit(f"{pid}: the download of {kind} failed; run the same command again")
        (out / pid / ".done").write_text("ok")
        bar.step(pid)


def hwang(out, limit):
    if (out / "data" / "tumors").exists():
        print("hwang: already there")
        return
    dst, part, step = out / "Nii_data.tar.gz", out / "Nii_data.tar.gz.part", 512 << 20
    if not dst.exists():
        done = part.stat().st_size if part.exists() else 0
        with get(HWANG_URL, stream=True, headers={"Range": "bytes=0-0"}) as r:
            size = int(r.headers["Content-Range"].split("/")[1])
        bar = Progress(-(-size // step), done // step)
        while done < size:
            try:
                with get(HWANG_URL, stream=True, headers={"Range": f"bytes={done}-"}) as r, open(part, "ab") as f:
                    for b in r.iter_content(1 << 20):
                        f.write(b)
                        if (done + len(b)) // step > done // step or done + len(b) >= size:
                            bar.step(f"{(done + len(b)) / 1e9:.1f} of {size / 1e9:.1f} GB")
                        done += len(b)
            except requests.RequestException:
                done = part.stat().st_size
        md5 = hashlib.md5()
        with open(part, "rb") as f:
            while b := f.read(1 << 24):
                md5.update(b)
        if md5.hexdigest() != HWANG_MD5:
            raise SystemExit(f"{part} is damaged: delete it and run the command again")
        part.replace(dst)
    print("extracting", flush=True)
    tmp = out / "extracting"
    with tarfile.open(dst) as t:
        t.extractall(tmp, filter="data")
    (tmp / "data").replace(out / "data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cohorts", nargs="+", choices=["pitnet", "upenn", "hwang"])
    ap.add_argument("--limit", type=int, help="only the first N patients (test; not for hwang, which is one file)")
    a = ap.parse_args()
    for c in a.cohorts:
        out = RAW_EXTERNAL / c
        out.mkdir(parents=True, exist_ok=True)
        print(c, flush=True)
        {"pitnet": pitnet, "upenn": upenn, "hwang": hwang}[c](out, a.limit)
    print("Done")


if __name__ == "__main__":
    main()
