"""Download, check and load the Bitstamp one-minute bars."""
import hashlib
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/processed/bars.npz"
COLUMNS = ["Timestamp", "High", "Low", "Close", "Volume"]
URL = "https://www.kaggle.com/api/v1/datasets/download/mczielinski/bitcoin-historical-data"


def download(cfg):
    """Fetch the dataset version used in the study, or the latest one if it is gone."""
    target = ROOT / cfg["data_file"]
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    try:
        urllib.request.urlretrieve(f"{URL}?datasetVersionNumber={cfg['data_version']}", partial)
    except urllib.error.HTTPError:
        print(f"version {cfg['data_version']} is not available, downloading the latest")
        urllib.request.urlretrieve(URL, partial)
    partial.rename(target)
    return target


def load_bars(data_file):
    if not CACHE.exists():
        frame = pd.read_csv(ROOT / data_file, usecols=COLUMNS)
        step = np.diff(frame.Timestamp.to_numpy())
        if not (step > 0).all():
            raise ValueError("timestamps must be strictly increasing")
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez(CACHE, **{c: frame[c].to_numpy() for c in COLUMNS})
    with np.load(CACHE) as z:
        return {c: z[c] for c in COLUMNS}


def fingerprint(bars, start, stop):
    """SHA-256 of all rows between two dates, so that later dataset versions can be checked."""
    rows = slice(*np.searchsorted(bars["Timestamp"], [epoch(start), epoch(stop)]))
    digest = hashlib.sha256()
    for column in COLUMNS:
        digest.update(np.ascontiguousarray(bars[column][rows], dtype="<f8").tobytes())
    return digest.hexdigest()


def epoch(date):
    return int(pd.Timestamp(date, tz="UTC").timestamp())


def price_series(bars, kind):
    """Price per minute. Minutes without trades carry the last observed price."""
    if kind == "close":
        price = bars["Close"].astype(float)
    elif kind == "typical":
        price = (bars["High"] + bars["Low"] + bars["Close"]) / 3
    else:
        raise ValueError(kind)
    traded = bars["Volume"] > 0
    last = np.maximum.accumulate(np.where(traded, np.arange(len(price)), 0))
    return price[last]


def year_slice(bars, year, warmup_days):
    """Index range of one calendar year plus a warm-up prefix from the previous year."""
    ts = bars["Timestamp"]
    start = np.searchsorted(ts, epoch(f"{year}-01-01"))
    stop = np.searchsorted(ts, epoch(f"{year + 1}-01-01"))
    prefix = warmup_days * 1440
    if start < prefix or (np.diff(ts[start - prefix:stop]) != 60).any():
        raise ValueError(f"incomplete minutes for {year}")
    return slice(start - prefix, stop), prefix
