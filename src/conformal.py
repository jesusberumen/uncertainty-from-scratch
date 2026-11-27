"""Split conformal prediction (Angelopoulos and Bates 2021, section 1)."""
import numpy as np


def split_indices(n, cal_fraction, rng):
    idx = rng.permutation(n)
    n_cal = int(round(cal_fraction * n))
    return idx[n_cal:], idx[:n_cal]


def conformal_quantile(scores, alpha=0.05):
    """The ceil((n+1)(1-alpha))/n empirical quantile of the calibration scores.
    The +1 is what makes the coverage guarantee hold for finite n."""
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


class SplitConformal:
    """Wraps any fitted model with a predict(x) that returns a mean first."""

    def __init__(self, model, alpha=0.05):
        self.model, self.alpha = model, alpha

    def calibrate(self, x_cal, y_cal):
        mu = self.model.predict(x_cal)[0]
        self.q = conformal_quantile(np.abs(y_cal - mu), self.alpha)
        return self

    def interval(self, x):
        mu = self.model.predict(x)[0]
        return mu - self.q, mu + self.q
