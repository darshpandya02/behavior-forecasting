"""Download and load the ExtraSensory dataset (Vaizman, Ellis and Lanckriet, 2017).

The raw files are not committed: the dataset is free to download and use on condition of citing the
original paper, but it carries no license that grants redistribution.
"""
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATASET_URLS, RAW

# Only the columns the tokenizer needs are read, which keeps loading all 60 users to a few seconds.
ACC_STD = "raw_acc:magnitude_stats:std"
CHARGING = ("discrete:battery_state:is_charging", "discrete:battery_state:is_full")
LABELS_FOR_CHECKS = ("label:LOC_home", "label:LOC_main_workplace", "label:SLEEPING", "label:FIX_walking")
USECOLS = ("timestamp", ACC_STD, *CHARGING, *LABELS_FOR_CHECKS)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(raw: Path = RAW) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in DATASET_URLS.items():
        zpath = raw / f"es_{name}.zip"
        if not zpath.exists():
            print(f"downloading {url}", file=sys.stderr)
            urllib.request.urlretrieve(url, zpath)
        got = sha256(zpath)
        if got != digest:
            raise RuntimeError(f"{zpath.name}: sha256 {got} does not match the recorded {digest}")
        out = raw / ("fl" if name == "features_labels" else "loc")
        if not out.exists() or not any(out.iterdir()):
            with zipfile.ZipFile(zpath) as z:
                z.extractall(out)
    print(f"ExtraSensory files verified in {raw}", file=sys.stderr)


def user_ids(raw: Path = RAW) -> list[str]:
    return sorted(p.name.split(".")[0] for p in (raw / "fl").glob("*.features_labels.csv.gz"))


def load_user(uid: str, raw: Path = RAW) -> pd.DataFrame:
    """One row per recorded minute: timestamp, accelerometer std, charging flag, GPS fix, a few labels."""
    df = pd.read_csv(raw / "fl" / f"{uid}.features_labels.csv.gz", usecols=lambda c: c in USECOLS)
    loc_path = raw / "loc" / f"{uid}.absolute_locations.csv.gz"
    if loc_path.exists():
        loc = pd.read_csv(loc_path)
        df = df.merge(loc, on="timestamp", how="left")
    else:
        df["latitude"] = np.nan
        df["longitude"] = np.nan
    out = pd.DataFrame({
        "timestamp": df["timestamp"].astype(np.int64),
        "acc_std": df[ACC_STD].astype(float),
        "charging": (df[CHARGING[0]].fillna(0) + df[CHARGING[1]].fillna(0)).clip(0, 1).astype(float),
        "lat": df["latitude"].astype(float),
        "lon": df["longitude"].astype(float),
    })
    for c in LABELS_FOR_CHECKS:
        out[c.removeprefix("label:")] = df[c].astype(float)
    return out.sort_values("timestamp").reset_index(drop=True)


if __name__ == "__main__":
    download()
