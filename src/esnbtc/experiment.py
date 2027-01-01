"""Shared steps of the tuning, test and reporting scripts.

A model is described by a name ("esn", "lin1", "lin10") and an input spec:
("set", columns) for a set of the seven features, or ("pca", k, with_price).
"""
import itertools
import json
from functools import lru_cache

import numpy as np

from . import data, features
from .readout import Gram
from .reservoir import Reservoir

CHUNK = 20000
ALL_SETS = [(0,) + c for r in range(7) for c in itertools.combinations(range(1, 7), r)]
PCA_SPECS = [("pca", k, p) for p in (True, False) for k in range(1, 7)]
PRICE_ONLY = (0,)
ALL_SEVEN = tuple(range(7))


def load_config():
    return json.loads((data.ROOT / "configs/protocol.json").read_text())


def load_selected():
    """Settings frozen by scripts/run_tuning.py."""
    return json.loads((data.ROOT / "configs/selected.json").read_text())


def set_name(columns):
    return "+".join(features.NAMES[c] for c in columns)


def spec_key(model, spec):
    body = ",".join(map(str, spec[1])) if spec[0] == "set" else f"{spec[1]},{int(spec[2])}"
    return f"{model}|{spec[0]}|{body}"


def set_key(model, columns):
    return spec_key(model, ("set", columns))


def linear_lag(cfg, selected, columns, horizon, price="close"):
    """Number of lags of the linear model with the lower validation error."""
    return min(cfg["linear_lags"], key=lambda lag: selected["models"][price][
        set_key(f"lin{lag}", columns)][str(horizon)]["val_nrmse"])


def reservoir_configs(cfg):
    """Random search points, identical for every input set. Point 0 holds the thesis values."""
    rng = np.random.default_rng(cfg["search_seed"])
    s = cfg["search"]
    out = [cfg["thesis_config"]]
    for _ in range(cfg["n_configs"] - 1):
        out.append({
            "spectral_radius": float(rng.uniform(*s["spectral_radius"])),
            "input_scaling": float(10 ** rng.uniform(*s["input_scaling_log10"])),
            "bias_scaling": float(rng.uniform(*s["bias_scaling"])),
        })
    return out


def cache_path(year, kind):
    return data.ROOT / f"data/processed/{year}_{kind}.npz"


def prepare_year(cfg, year, kind):
    path = cache_path(year, kind)
    if path.exists():
        return
    bars = data.load_bars(cfg["data_file"])
    price = data.price_series(bars, kind)
    rows, prefix = data.year_slice(bars, year, cfg["warmup_days"])
    x = features.build_features(price[rows], bars["Volume"][rows], cfg["window"], cfg["ewma_alpha"])
    y = features.targets(price[:rows.stop], cfg["horizons"])[rows]
    np.savez(path, x=x, y=y, timestamp=bars["Timestamp"][rows], prefix=prefix)


class Year:
    """Feature matrix of one year. Minutes in splits count from 1 January 00:00."""

    def __init__(self, cfg, year, kind="close"):
        with np.load(cache_path(year, kind)) as z:
            self._set(z["x"], z["y"], z["timestamp"], int(z["prefix"]), cfg["window"] - 1, cfg["purge"])

    @classmethod
    def from_arrays(cls, x, y, prefix, first, purge, timestamp=None):
        year = cls.__new__(cls)
        year._set(x, y, timestamp, prefix, first, purge)
        return year

    def _set(self, x, y, timestamp, prefix, first, purge):
        self.x, self.y, self.timestamp = x, y, timestamp
        self.prefix, self.first, self.purge = prefix, first, purge
        self.length = len(x) - prefix

    def row(self, minute):
        return self.prefix + minute

    def minute_of(self, date):
        return int((data.epoch(date) - self.timestamp[self.prefix]) // 60)


def scale(year, train):
    """Standardize inputs and targets with statistics of the training rows only."""
    rows = slice(year.row(train[0]), year.row(train[1] - year.purge))
    x_scaler = features.Scaler(year.x[rows])
    y_scaler = features.Scaler(year.y[rows])
    return x_scaler(year.x), y_scaler(year.y), y_scaler


def inputs_for(spec, year, x, train):
    """Input matrix of a spec. PCA is fitted on the training rows only."""
    if spec[0] == "set":
        return x[:, list(spec[1])], None
    _, k, with_price = spec
    pca = features.PCA(x[year.row(train[0]):year.row(train[1] - year.purge)])
    safe = np.where(np.isfinite(x), x, 0)
    u = pca(safe, k)
    if with_price:
        u = np.column_stack([safe[:, 0], u])
    return u, pca


def win_columns(spec):
    """Input weight columns used by a spec, so that feature sets share their weights."""
    return list(spec[1]) if spec[0] == "set" else list(range(spec[1] + int(spec[2])))


class EsnModel:
    """Extended state [u; x]."""

    def __init__(self, spec, seed, params, units, leak=1.0):
        self.reservoir = Reservoir(seed, units, win_columns(spec), leak=leak, **params)

    def extended(self, u):
        return np.hstack([u, self.reservoir.states(u)])


class LinearModel:
    """Extended state made of the last `lags` input rows, no reservoir."""

    def __init__(self, n_inputs, lags):
        self.history = np.zeros((lags - 1, n_inputs))
        self.lags = lags

    def extended(self, u):
        joined = np.vstack([self.history, u])
        out = np.hstack([joined[self.lags - 1 - k:len(joined) - k] for k in range(self.lags)])
        self.history = joined[len(joined) - (self.lags - 1):]
        return out


def chunks(start, stop):
    for a in range(start, stop, CHUNK):
        yield a, min(a + CHUNK, stop)


def warm_up(model, u, year, minute):
    for a, b in chunks(year.first, year.row(minute)):
        model.extended(u[a:b])


def segment_gram(model, u, y, year, start, stop):
    """Drive the model over minutes [start, stop); the last `purge` rows are not collected."""
    gram = None
    keep = year.row(stop - year.purge)
    for a, b in chunks(year.row(start), year.row(stop)):
        z = model.extended(u[a:b])
        if gram is None:
            gram = Gram(z.shape[1], y.shape[1])
        m = max(0, min(b, keep) - a)
        gram.add(z[:m], y[a:a + m])
    return gram


def predict(model, u, w, year, start, stop):
    """Forecasts for minutes [start, stop - purge), standardized units."""
    out = []
    for a, b in chunks(year.row(start), year.row(stop - year.purge)):
        out.append(model.extended(u[a:b]) @ w)
    return np.vstack(out)


def tuning_blocks(cfg, year):
    edges = [year.minute_of(d) for d in cfg["tuning_blocks"]]
    return list(zip(edges[:-1], edges[1:]))


@lru_cache(maxsize=None)
def tuning_data(kind):
    """Tuning year, its blocks and the data scaled with the first training block."""
    cfg = load_config()
    year = Year(cfg, cfg["tuning_year"], kind)
    blocks = tuning_blocks(cfg, year)
    x, y, y_scaler = scale(year, blocks[0])
    return year, blocks, x, y, y_scaler


def validation_targets(kind):
    year, blocks, _, y, y_scaler = tuning_data(kind)
    rows = np.concatenate([np.arange(year.row(a), year.row(b - year.purge)) for a, b in blocks[1:]])
    return year, rows, y[rows], y_scaler


def validate(model, u, y, year, blocks, ridge):
    """Expanding window validation. Returns SSE with shape (ridge, folds, horizons)."""
    warm_up(model, u, year, blocks[0][0])
    grams = [segment_gram(model, u, y, year, a, b) for a, b in blocks]
    sse = np.empty((len(ridge), len(blocks) - 1, y.shape[1]))
    train = grams[0]
    for k in range(1, len(blocks)):
        for i, alpha in enumerate(ridge):
            sse[i, k - 1] = grams[k].sse(train.ridge(alpha))
        train = train + grams[k]
    return sse, grams
