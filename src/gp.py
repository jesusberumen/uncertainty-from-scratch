"""Gaussian process regression with a squared-exponential kernel.

Follows Rasmussen and Williams (2006), algorithm 2.1.
"""
import itertools
import numpy as np


def rbf(a, b, lengthscale, signal_var):
    d2 = (a[:, None] - b[None, :]) ** 2
    return signal_var * np.exp(-0.5 * d2 / lengthscale**2)


class GP:
    def __init__(self, lengthscale=1.0, signal_var=1.0, noise_var=0.1):
        self.lengthscale = lengthscale
        self.signal_var = signal_var
        self.noise_var = noise_var

    def fit(self, x, y):
        self.x = x
        self.y_mean = y.mean()
        yc = y - self.y_mean
        K = rbf(x, x, self.lengthscale, self.signal_var) + self.noise_var * np.eye(len(x))
        self.L = np.linalg.cholesky(K)
        self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, yc))
        # log marginal likelihood, eq. 2.30
        self.lml = (-0.5 * yc @ self.alpha
                    - np.log(np.diag(self.L)).sum()
                    - 0.5 * len(x) * np.log(2 * np.pi))
        return self

    def predict(self, xs, include_noise=True):
        """Mean and variance at xs. With include_noise the variance is for a new
        observation y, otherwise for the underlying function f."""
        Ks = rbf(self.x, xs, self.lengthscale, self.signal_var)
        mean = Ks.T @ self.alpha + self.y_mean
        v = np.linalg.solve(self.L, Ks)
        var = self.signal_var - (v**2).sum(axis=0)
        if include_noise:
            var = var + self.noise_var
        return mean, np.maximum(var, 1e-12)


def fit_by_grid(x, y, lengthscales=None, signal_vars=None, noise_vars=None):
    """Pick hyperparameters by maximizing the log marginal likelihood on a grid.

    A grid is slower than gradient ascent but has no failure modes to debug.
    """
    lengthscales = lengthscales if lengthscales is not None else np.geomspace(0.2, 5, 15)
    signal_vars = signal_vars if signal_vars is not None else np.geomspace(0.1, 10, 9)
    noise_vars = noise_vars if noise_vars is not None else np.geomspace(1e-3, 1, 13)
    best = None
    for ls, sv, nv in itertools.product(lengthscales, signal_vars, noise_vars):
        gp = GP(ls, sv, nv).fit(x, y)
        if best is None or gp.lml > best.lml:
            best = gp
    return best
