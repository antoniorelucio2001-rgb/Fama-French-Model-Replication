"""Download and parse files from Ken French's data library."""
import io
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
VINTAGE_2015 = ("https://mba.tuck.dartmouth.edu/pages/faculty/Ken.French/Data_Library/"
                "Historical_Archives/08%202015%20Update/ftp/"
                "F-F_Research_Data_5_Factors_2x3_CSV.zip")


def fetch(name, data_dir="data", url=None, save_as=None):
    """Return the local zip path, downloading only if it is not already there."""
    path = Path(data_dir) / f"{save_as or name}_CSV.zip"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = url or f"{BASE}{name}_CSV.zip"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            path.write_bytes(r.read())
    except Exception as e:
        raise RuntimeError(f"Could not download {url}\nSave it by hand as {path}\n({e})")
    return path


def parse(text):
    """First monthly table in a French CSV (value-weighted for portfolio files).

    Returns decimal returns indexed by monthly period.
    """
    header, rows = None, []
    previous = ""
    for line in text.splitlines():
        cells = [c.strip() for c in line.split(",")]
        if re.fullmatch(r"\d{6}", cells[0]):
            if header is None:
                header = [c.strip() for c in previous.split(",")][1:]
            rows.append(cells)
        elif rows:
            break
        elif line.strip():
            previous = line
    if not rows:
        raise ValueError("No monthly table found")
    index = pd.PeriodIndex([f"{r[0][:4]}-{r[0][4:]}" for r in rows], freq="M")
    df = pd.DataFrame([r[1:] for r in rows], index=index, columns=header).astype(float)
    return df.mask((df == -99.99) | (df == -999)) / 100


def load(name, data_dir="data", **kw):
    with zipfile.ZipFile(fetch(name, data_dir, **kw)) as z:
        return parse(io.TextIOWrapper(z.open(z.namelist()[0]), encoding="latin-1").read())


def aligned_periods(universes, aligned, data_dir="data"):
    """Resolve the aligned windows; an open end becomes the last month every universe has."""
    last = min(load(u["factors"], data_dir).index[-1] for u in universes.values())
    return {k: (start, str(last) if end is None else end) for k, (start, end) in aligned.items()}
