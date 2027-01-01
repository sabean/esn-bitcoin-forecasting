"""Error measures and the block bootstrap."""
import numpy as np


def nrmse(y, pred):
    """RMSE divided by the standard deviation of the evaluated targets, thesis Eq. 14."""
    var = np.var(y)
    if var == 0:
        raise ValueError("NRMSE is undefined for a constant target")
    return float(np.sqrt(np.mean((y - pred) ** 2) / var))


def skill(y, pred, reference):
    """1 - MSE(model) / MSE(reference)."""
    return float(1 - np.mean((y - pred) ** 2) / np.mean((y - reference) ** 2))


def directional_accuracy(y, pred):
    """Share of equal signs; rows with a zero target are left out."""
    moved = y != 0
    return float(np.mean(np.sign(pred[moved]) == np.sign(y[moved])))


def block_bootstrap(model_errors, reference_errors, block, resamples, rng):
    """Paired moving block bootstrap (Kunsch, 1989) of squared errors.

    Returns the relative change in mean error against the reference with a 95% percentile
    interval, and a two-sided p-value for a mean difference of zero.
    """
    n = len(reference_errors)
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(resamples, k))
    tail = n - (k - 1) * block  # the last block is cut so that each resample has n rows

    def resampled_means(x):
        total = np.concatenate([[0.0], np.cumsum(x)])
        full = total[block:] - total[:-block]
        part = total[tail:] - total[:-tail]
        return (full[starts[:, :-1]].sum(axis=1) + part[starts[:, -1]]) / n

    diff = model_errors - reference_errors
    means = resampled_means(diff)
    relative = means / resampled_means(reference_errors)
    mean = float(diff.mean())
    low, high = np.percentile(relative, [2.5, 97.5])
    p = (1 + np.sum(np.abs(means - means.mean()) >= abs(mean))) / (resamples + 1)
    return {"mean": mean / float(reference_errors.mean()), "low": float(low), "high": float(high),
            "p": float(p)}


def holm(p_values):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1)
    return out.tolist()
