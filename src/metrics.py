"""The two numbers every method in this project is judged on."""
import numpy as np


def coverage(y, low, high):
    """Fraction of points whose true value falls inside [low, high]."""
    return float(np.mean((y >= low) & (y <= high)))


def mean_width(low, high):
    return float(np.mean(high - low))


Z95 = 1.959963984540054  # 97.5th percentile of the standard normal


def normal_interval(mean, var, z=Z95):
    sd = np.sqrt(var)
    return mean - z * sd, mean + z * sd
