"""Toy datasets where the true function and the noise are known."""
import numpy as np

# Training inputs come from two blocks with a hole between them, so every
# method gets tested in three places: where it saw data, in the hole, and
# past the edge of the data.
TRAIN_BLOCKS = [(-3.0, -1.0), (1.0, 3.0)]
REGIONS = {"seen": None, "gap": (-1.0, 1.0), "outside": (3.0, 4.5)}


def wave(x):
    return np.sin(x) + 0.3 * x


def wave_noise_sd(x):
    """Noise grows with |x|, so a single noise level is the wrong model."""
    return 0.1 + 0.15 * np.abs(x)


def oscillator(t):
    """Damped oscillator, the displacement of a mass on a spring with friction."""
    return 2.0 * np.exp(-0.25 * (t + 3.0)) * np.cos(2.0 * (t + 3.0))


def oscillator_noise_sd(t):
    return np.full_like(t, 0.15)


DATASETS = {
    "wave": (wave, wave_noise_sd),
    "oscillator": (oscillator, oscillator_noise_sd),
}


def sample_training_x(n, rng):
    lo1, hi1 = TRAIN_BLOCKS[0]
    lo2, hi2 = TRAIN_BLOCKS[1]
    half = n // 2
    return np.sort(np.concatenate([rng.uniform(lo1, hi1, half), rng.uniform(lo2, hi2, n - half)]))


def sample_region_x(region, n, rng):
    if region == "seen":
        return sample_training_x(n, rng)
    lo, hi = REGIONS[region]
    return np.sort(rng.uniform(lo, hi, n))


def make_split(name, n_train=200, n_test=500, seed=0):
    """Return training data and one test set per region for dataset `name`."""
    f, sd = DATASETS[name]
    rng = np.random.default_rng(seed)
    x = sample_training_x(n_train, rng)
    y = f(x) + rng.normal(0, sd(x))
    tests = {}
    for region in REGIONS:
        xt = sample_region_x(region, n_test, rng)
        tests[region] = (xt, f(xt) + rng.normal(0, sd(xt)))
    return (x, y), tests
