"""A small network that predicts a mean and a variance, written in numpy.

Two tanh hidden layers. The last layer has two outputs: the mean, and a raw
number s that becomes the variance through softplus(s) + 1e-6. Training
minimizes the Gaussian negative log-likelihood, as in Lakshminarayanan et al.
(2017). Gradients are written out by hand; `check_gradients` compares them
with finite differences.
"""
import numpy as np


def softplus(s):
    return np.logaddexp(0.0, s)


def sigmoid(s):
    return 0.5 * (1.0 + np.tanh(0.5 * s))


class MLP:
    def __init__(self, hidden=50, seed=0):
        rng = np.random.default_rng(seed)
        def layer(n_in, n_out):
            return rng.normal(0, np.sqrt(1.0 / n_in), (n_in, n_out)), np.zeros(n_out)
        self.params = {}
        self.params["W1"], self.params["b1"] = layer(1, hidden)
        self.params["W2"], self.params["b2"] = layer(hidden, hidden)
        self.params["W3"], self.params["b3"] = layer(hidden, 2)

    def forward(self, x):
        p = self.params
        X = x[:, None]
        h1 = np.tanh(X @ p["W1"] + p["b1"])
        h2 = np.tanh(h1 @ p["W2"] + p["b2"])
        out = h2 @ p["W3"] + p["b3"]
        mu, s = out[:, 0], out[:, 1]
        var = softplus(s) + 1e-6
        self._cache = (X, h1, h2, s)
        return mu, var

    def loss(self, x, y):
        mu, var = self.forward(x)
        return float(np.mean(0.5 * np.log(var) + 0.5 * (y - mu) ** 2 / var))

    def gradients(self, x, y):
        mu, var = self.forward(x)
        X, h1, h2, s = self._cache
        p, n = self.params, len(x)
        r = y - mu
        d_mu = -r / var / n
        d_var = (0.5 / var - 0.5 * r**2 / var**2) / n
        d_out = np.stack([d_mu, d_var * sigmoid(s)], axis=1)
        g = {}
        g["W3"], g["b3"] = h2.T @ d_out, d_out.sum(0)
        d_z2 = (d_out @ p["W3"].T) * (1 - h2**2)
        g["W2"], g["b2"] = h1.T @ d_z2, d_z2.sum(0)
        d_z1 = (d_z2 @ p["W2"].T) * (1 - h1**2)
        g["W1"], g["b1"] = X.T @ d_z1, d_z1.sum(0)
        return g

    def fit(self, x, y, steps=3000, lr=0.01, warmup=500):
        """Adam on the full batch. For the first `warmup` steps the variance
        output is frozen at its starting value, so the mean gets fitted first.
        Without this, a network can explain everything as noise and stop
        learning the mean."""
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(v) for k, v in self.params.items()}
        b1, b2, eps = 0.9, 0.999, 1e-8
        for t in range(1, steps + 1):
            g = self.gradients(x, y)
            if t <= warmup:
                g["W3"][:, 1] = 0.0
                g["b3"][1] = 0.0
            for k in self.params:
                m[k] = b1 * m[k] + (1 - b1) * g[k]
                v[k] = b2 * v[k] + (1 - b2) * g[k] ** 2
                mhat, vhat = m[k] / (1 - b1**t), v[k] / (1 - b2**t)
                self.params[k] -= lr * mhat / (np.sqrt(vhat) + eps)
        return self

    def predict(self, x):
        return self.forward(x)


def check_gradients(seed=0, h=1e-6):
    """Largest relative difference between hand-written and numerical gradients."""
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(-3, 3, 20), rng.normal(0, 1, 20)
    net = MLP(hidden=8, seed=seed)
    g = net.gradients(x, y)
    worst = 0.0
    for k, P in net.params.items():
        for idx in np.ndindex(P.shape):
            old = P[idx]
            P[idx] = old + h; up = net.loss(x, y)
            P[idx] = old - h; down = net.loss(x, y)
            P[idx] = old
            num = (up - down) / (2 * h)
            worst = max(worst, abs(num - g[k][idx]) / max(1e-8, abs(num) + abs(g[k][idx])))
    return worst


class Ensemble:
    """M networks trained from different random starts. The prediction is the
    mixture of their Gaussians: the mean of the means, and a variance that adds
    the average predicted noise to the spread between the means."""

    def __init__(self, n_members=5, hidden=50, seed=0):
        self.members = [MLP(hidden, seed=seed * 100 + i) for i in range(n_members)]

    def fit(self, x, y, **kw):
        for net in self.members:
            net.fit(x, y, **kw)
        return self

    def predict(self, x):
        mus, vars_ = zip(*(net.predict(x) for net in self.members))
        mus, vars_ = np.array(mus), np.array(vars_)
        mean = mus.mean(0)
        var = (vars_ + mus**2).mean(0) - mean**2
        return mean, var, mus.var(0), vars_.mean(0)
