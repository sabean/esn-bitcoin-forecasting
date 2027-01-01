"""Ridge readout from accumulated cross products, thesis Eq. 5."""
import numpy as np


class Gram:
    """Sufficient statistics of extended states Z (rows x D) and targets Y (rows x H)."""

    def __init__(self, d, h):
        self.zz = np.zeros((d, d))
        self.zy = np.zeros((d, h))
        self.yy = np.zeros(h)
        self.y_sum = np.zeros(h)
        self.n = 0

    def add(self, z, y):
        self.zz += z.T @ z
        self.zy += z.T @ y
        self.yy += (y * y).sum(axis=0)
        self.y_sum += y.sum(axis=0)
        self.n += len(z)
        return self

    def __add__(self, other):
        out = Gram(*self.zy.shape)
        for name in ("zz", "zy", "yy", "y_sum", "n"):
            setattr(out, name, getattr(self, name) + getattr(other, name))
        return out

    def ridge(self, alpha):
        a = self.zz / self.n + alpha * np.eye(len(self.zz))
        b = self.zy / self.n
        try:
            return np.linalg.solve(a, b)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(a, b, rcond=None)[0]

    def sse(self, w):
        """Sum of squared errors per target column for weights w (D x H)."""
        return self.yy - 2 * (w * self.zy).sum(axis=0) + (w * (self.zz @ w)).sum(axis=0)
