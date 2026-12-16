"""blocks.py - run many independent resamples in parallel. Finished blocks are stored, so a stopped analysis continues."""
import shutil

import pandas as pd
from joblib import Parallel, delayed

from src.paths import RESULTS
from src.utils.progress import Progress


def run_blocks(name: str, n: int, fn, args=(), block: int = 20, jobs: int = 4) -> pd.DataFrame:
    """Rows of fn(i, *args) for i = 0 .. n - 1. `fn` returns a list of dicts. Call clear_blocks(name) after saving."""
    d = RESULTS / "_parts" / name
    d.mkdir(parents=True, exist_ok=True)
    starts = range(0, n, block)
    file = lambda b: d / f"{n}_{block}_{b}.parquet"  # noqa: E731
    bar, out = Progress(len(starts), sum(file(b).exists() for b in starts)), []
    with Parallel(n_jobs=jobs) as par:
        for b in starts:
            if not file(b).exists():
                rows = par(delayed(fn)(i, *args) for i in range(b, min(b + block, n)))
                tmp = file(b).with_suffix(".tmp")
                pd.DataFrame([x for r in rows for x in r]).to_parquet(tmp, index=False)
                tmp.replace(file(b))
                bar.step(name)
            out.append(pd.read_parquet(file(b)))
    return pd.concat(out, ignore_index=True)


def clear_blocks(*names: str):
    parts = RESULTS / "_parts"
    for name in names:
        shutil.rmtree(parts / name, ignore_errors=True)
    if parts.exists() and not any(parts.iterdir()):
        parts.rmdir()
