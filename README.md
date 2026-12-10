# Uncertainty from scratch

A model that predicts a number should also say how sure it is. In this repository I implement three ways of doing that by hand, in numpy: Gaussian processes, deep ensembles and conformal prediction. Then I check whether their 95% intervals contain the truth 95% of the time.

Each method is tested in three places: where it saw training data, in a gap between two blocks of training data, and past the edge of the data.

![Coverage of the 95% intervals by method and region](figures/coverage.png)

## Results

Mean coverage of the 95% intervals over ten seeds. The full table, with widths and standard deviations, is in notebook 04 and `results/comparison.csv`.

| | wave: seen | gap | outside | oscillator: seen | gap | outside |
|---|---|---|---|---|---|---|
| Gaussian process | 0.95 | 1.00 | 0.88 | 0.93 | 0.98 | 0.99 |
| Deep ensemble (5 networks) | 0.83 | 0.84 | 0.75 | 0.90 | 0.41 | 0.66 |
| Split conformal | 0.97 | 0.82 | 0.76 | 0.98 | 0.29 | 0.61 |
| Conformal scaled by ensemble sd | 0.97 | 0.99 | 0.98 | 0.98 | 0.68 | 0.90 |

What I found:

1. Where the test data looks like the calibration data, conformal prediction gives the coverage it promises, even around a network whose own intervals undercover.
2. In the gap and outside the data, no method has a guarantee. The GP did best, but these are smooth 1D functions, the case a GP is built for.
3. Overall coverage can hide errors in both directions. On the wave data the GP reaches 95% by being too wide near the centre and too narrow at the edges, because it assumes one noise level (notebook 01).
4. Ensembles vary a lot between seeds. In the oscillator gap their coverage has a standard deviation of 0.34.
5. Scaled conformal reached high coverage on the wave data by making its intervals very wide. The networks sometimes predict a tiny variance next to a training point, and one such point in the calibration set inflates every interval (notebook 04).

## Notebooks

Read them in order. Each one starts from what the previous one could not do.

| Notebook | What it does |
|---|---|
| [`00_confidence_intervals`](notebooks/00_confidence_intervals.ipynb) | What a 95% interval means, built with the bootstrap on a fitted slope, and how to test coverage |
| [`01_gaussian_processes`](notebooks/01_gaussian_processes.ipynb) | GP regression from the kernel up, hyperparameters by marginal likelihood |
| [`02_deep_ensembles`](notebooks/02_deep_ensembles.ipynb) | Networks that predict a mean and a variance, backprop written by hand, ensembles of five |
| [`03_conformal_prediction`](notebooks/03_conformal_prediction.ipynb) | Split conformal around a network, checking the guarantee, and scaled scores |
| [`04_comparison`](notebooks/04_comparison.ipynb) | All four methods on two datasets and ten seeds |

## Replicating it

You need Python 3.10 or newer.

```
git clone https://github.com/jesusberumen/uncertainty-from-scratch
cd uncertainty-from-scratch
pip install -r requirements.txt
jupyter lab notebooks/
```

Run the notebooks in order with "Run all". Notebooks 00 to 03 take a few seconds each. Notebook 04 takes about four minutes on a laptop and rewrites `results/comparison.csv` and `figures/coverage.png`. Every random draw has a fixed seed, so you should get the same numbers.

If you want to work through it rather than read it, write your own `bootstrap_slopes` in notebook 00 before looking at mine, and answer the four questions at the end before reading `literature/notes/00-confidence-intervals.md`.

## How the code is organized

```
src/data.py         the two toy datasets and the three test regions
src/gp.py           Gaussian process with a squared-exponential kernel
src/mlp.py          numpy network with mean and variance outputs, gradient check, ensemble
src/conformal.py    split conformal prediction
src/metrics.py      coverage, interval width, normal intervals
notebooks/          the five notebooks, in reading order
literature/         reading list and my notes on each source
results/            output of notebook 04
references.bib      bibliography
```

## Limits

- Both datasets are one-dimensional and smooth. The conclusions about the GP may not carry over to more inputs or rougher functions.
- I did not tune the networks. Regularization would probably help the ensembles and the scaled conformal intervals.
- Ten seeds is enough to see the spread, not to pin down small differences.

## Next

- Regularized ensembles, or a floor on the predicted variance
- A GP whose noise level depends on x
- A problem with several inputs, where an exact GP gets expensive
- Models with the physics built in. The reading for this is in the second table of [`literature/README.md`](literature/README.md)

## Reading

The sources are listed in [`literature/README.md`](literature/README.md), with my notes on each in `literature/notes/` and full entries in [`references.bib`](references.bib).
