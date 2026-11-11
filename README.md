# Uncertainty from scratch

A model that predicts a number should also say how sure it is. This repository implements three ways of doing that by hand, runs them on the same data, and checks which ones are honest about their own uncertainty.

The three methods:

- **Gaussian processes**, which give a full distribution over functions.
- **Deep ensembles**, which train several networks and read their disagreement.
- **Conformal prediction**, which wraps any model and gives intervals with a coverage guarantee.

The question behind the comparison is simple: when a method reports a 95% interval, does the truth fall inside it 95% of the time?

## Status

Work in progress. The notebooks are written in order and each one builds on the last.

| Notebook | Topic | State |
|---|---|---|
| `00_confidence_intervals` | What an interval means, built with the bootstrap | ready |
| `01_gaussian_processes` | GP regression from the kernel up | planned |
| `02_deep_ensembles` | Ensembles of small networks | planned |
| `03_conformal_prediction` | Split conformal intervals | planned |
| `04_comparison` | Coverage and interval width on shared datasets | planned |

Results and figures will be added here once notebook 04 exists.

## Layout

```
notebooks/       the notebooks, numbered in reading order
src/             code shared between notebooks
literature/      reading list and my notes on each source
references.bib   bibliography
```

## Running it

```
pip install -r requirements.txt
jupyter lab notebooks/
```

Notebook 00 has one function left as an exercise. The cells after it fail until you write it, which is intended.

## Reading

The sources this project follows are listed in [`literature/README.md`](literature/README.md), with full entries in [`references.bib`](references.bib).
