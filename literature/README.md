# Reading list

Read in this order. Each source has a notes file in `notes/` with what the source claims, what this project takes from it, and what was unclear to me on the first read. Notes for sources 1 and 2 are combined in `00-confidence-intervals.md`, as answers to the questions in notebook 00.

| # | Source | Read for | Notebook |
|---|---|---|---|
| 1 | Wasserman, *All of Statistics*, ch. 6 and 8 | Estimators, confidence intervals, the bootstrap | 00 |
| 2 | Efron and Tibshirani, *An Introduction to the Bootstrap*, ch. 1, 2, 12 and 13 | Why resampling works and when it does not | 00 |
| 3 | Rasmussen and Williams, *Gaussian Processes for Machine Learning*, ch. 2 | GP regression | 01 |
| 4 | Lakshminarayanan, Pritzel and Blundell (2017) | Deep ensembles | 02 |
| 5 | Angelopoulos and Bates (2021), sections 1 and 2 | Conformal prediction | 03 |
| 6 | Guo, Pleiss, Sun and Weinberger (2017) | What calibration means and how to measure it | 04 |

Rasmussen and Williams is free at <https://gaussianprocess.org/gpml/>. Angelopoulos and Bates is on arXiv as 2107.07511.

## Next: physics inside the model

The project ends with a question: the neural networks failed exactly where they had no data, so does building the physics into a model change how far it can be trusted? These are the sources I am reading next, in order. They have no notebooks yet.

| # | Source | Read for |
|---|---|---|
| 7 | Ghattas and Willcox (2021), *Acta Numerica*, parts 1 and 3 | Overview: inverse problems and model reduction as two ways to learn physics-based models from data |
| 8 | Kramer, Peherstorfer and Willcox (2024), *Annual Review of Fluid Mechanics* | Operator Inference: reduced models with a structure fixed by the governing equations, fitted to simulation data |
| 9 | Peherstorfer and Willcox (2016), *CMAME* | The original Operator Inference paper |
| 10 | Kapteyn, Pretorius and Willcox (2021), *Nature Computational Science* | Digital twins as probabilistic graphical models |
| 11 | Nelsen and Stuart (2024), *SIAM Review*, sections 1 and 2 | Operator learning with random features, which is close to Gaussian process regression (notebook 01) |
| 12 | Nelsen (2024), PhD thesis, abstract and introduction | Why operator learning needs statistical theory, not only test-set error |
| 13 | Peherstorfer, Willcox and Gunzburger (2018), *SIAM Review* | Multifidelity methods for uncertainty quantification (skim) |

Where to find them: Ghattas and Willcox at <https://kiwi.oden.utexas.edu/papers/Learning-from-data-inverse-problems-model-reduction-Ghattas-Willcox.pdf>, Kramer et al. at <https://doi.org/10.1146/annurev-fluid-121021-025220>, Kapteyn et al. on arXiv as 2012.05841, Nelsen and Stuart on arXiv as 2408.06526, and Nelsen's thesis at <https://thesis.library.caltech.edu/16383/>.

## Notes template

```
# Short title of the source

**Citation key:** as in references.bib
**Read:** date, which chapters or sections

## What it claims
## What this project uses from it
## What I did not understand at first
```
