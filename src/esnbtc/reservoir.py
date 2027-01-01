"""Echo state network reservoir, thesis Eq. 1, with an optional leak rate."""
import numpy as np
from numba import njit

N_INPUTS = 7


@njit(cache=True)
def _run(drive, w, leak, x, out):
    for t in range(drive.shape[0]):
        x = (1.0 - leak) * x + leak * np.tanh(w @ x + drive[t])
        out[t] = x
    return x


class Reservoir:
    """Weights drawn once per seed, so that all input sets share the same network.

    columns selects which of the N_INPUTS input columns of Win are used.
    """

    def __init__(self, seed, units, columns, spectral_radius, input_scaling, bias_scaling, leak=1.0):
        rng = np.random.default_rng(seed)
        win = rng.random((units, N_INPUTS)) - 0.5
        w = rng.random((units, units)) - 0.5
        b = rng.random(units) - 0.5
        w *= spectral_radius / np.max(np.abs(np.linalg.eigvals(w)))
        self.win = np.ascontiguousarray(win[:, columns] * input_scaling)
        self.w = np.ascontiguousarray(w)
        self.b = b * bias_scaling
        self.leak = float(leak)
        self.x = np.zeros(units)

    def reset(self):
        self.x = np.zeros_like(self.x)

    def states(self, inputs):
        """Drive the reservoir with inputs (time x K); the state carries over between calls."""
        inputs = np.asarray(inputs, dtype=float)
        if inputs.ndim != 2 or inputs.shape[1] != self.win.shape[1]:
            raise ValueError("inputs must have shape (time, K)")
        if not np.isfinite(inputs).all():
            raise ValueError("inputs contain NaN or infinity")
        drive = np.ascontiguousarray(inputs @ self.win.T + self.b)
        out = np.empty((len(inputs), len(self.b)))
        self.x = _run(drive, self.w, self.leak, self.x, out)
        return out
