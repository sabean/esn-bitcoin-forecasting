"""Synthetic one-minute bars of a random walk, where returns cannot be predicted."""
import numpy as np


def random_walk_bars(minutes, trades, seed, minute_std=1e-3, chunk=20000):
    """Close, high and low per minute of a log price made of `trades` independent steps per minute."""
    rng = np.random.default_rng(seed)
    close, high, low = np.empty(minutes), np.empty(minutes), np.empty(minutes)
    last = 0.0
    for a in range(0, minutes, chunk):
        b = min(a + chunk, minutes)
        steps = rng.standard_normal((b - a) * trades) * (minute_std / np.sqrt(trades))
        path = (last + np.cumsum(steps)).reshape(b - a, trades)
        last = path[-1, -1]
        close[a:b], high[a:b], low[a:b] = path[:, -1], path.max(axis=1), path.min(axis=1)
    return {"Close": np.exp(close), "High": np.exp(high), "Low": np.exp(low)}
