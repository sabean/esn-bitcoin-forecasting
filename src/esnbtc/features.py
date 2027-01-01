"""Causal versions of the seven thesis features. Row t uses data up to t only."""
import numpy as np
import pandas as pd

NAMES = ["profile", "first_difference", "volume", "fft_max", "fft_median", "fft_min", "energy"]
FLOOR = 1e-12


def log_returns(price):
    r = np.zeros(len(price))
    r[1:] = np.diff(np.log(price))
    return r


def ewma(x, alpha):
    """s0 = x0, s_n = alpha * x_n + (1 - alpha) * s_{n-1}, thesis Eq. 11."""
    return pd.Series(x).ewm(alpha=alpha, adjust=False).mean().to_numpy()


def fft_statistics(x, window, chunk=20000):
    """Max, median and min of the dB amplitude spectrum of the trailing window."""
    out = np.full((len(x), 3), np.nan)
    views = np.lib.stride_tricks.sliding_window_view(x, window)
    for i in range(0, len(views), chunk):
        spectrum = np.fft.rfft(views[i:i + chunk], axis=1)[:, 1:window // 2]
        db = 20 * np.log10(np.maximum(2 / window * np.abs(spectrum), FLOOR))
        rows = slice(window - 1 + i, window - 1 + i + len(db))
        out[rows, 0] = db.max(axis=1)
        out[rows, 1] = np.median(db, axis=1)
        out[rows, 2] = db.min(axis=1)
    return out


def trailing_energy(x, window):
    total = np.concatenate([[0.0], np.cumsum(x * x)])
    out = np.full(len(x), np.nan)
    out[window - 1:] = np.maximum(total[window:] - total[:-window], 0) / window
    return out


def build_features(price, volume, window=1024, alpha=0.7):
    r = log_returns(price)
    spectrum = fft_statistics(r, window)
    return np.column_stack([
        ewma(r, alpha),
        r,
        np.log10(1 + volume),
        spectrum,
        np.log10(trailing_energy(r, window) + FLOOR),
    ])


def targets(price, horizons):
    """log C(t+h) - log C(t); NaN where t+h is outside the series."""
    logp = np.log(price)
    y = np.full((len(price), len(horizons)), np.nan)
    for k, h in enumerate(horizons):
        y[:-h, k] = logp[h:] - logp[:-h]
    return y


class Scaler:
    def __init__(self, train):
        self.mean = train.mean(axis=0)
        self.std = train.std(axis=0)
        if (self.std == 0).any():
            raise ValueError("constant column in training data")

    def __call__(self, x):
        return (x - self.mean) / self.std


class PCA:
    """Fitted on training rows only."""

    def __init__(self, train):
        self.mean = train.mean(axis=0)
        _, s, vt = np.linalg.svd(train - self.mean, full_matrices=False)
        self.components = vt
        self.explained = s ** 2 / np.sum(s ** 2)

    def __call__(self, x, k):
        return (x - self.mean) @ self.components[:k].T
