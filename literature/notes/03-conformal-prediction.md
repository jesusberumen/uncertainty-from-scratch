# A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification

**Citation key:** angelopoulos2021gentle
**Read:** sections 1 and 2

## What it claims

Given any model and a calibration set the model did not train on, you can build prediction sets with coverage of at least 1 - α. The only assumption is that calibration and test points are exchangeable, which holds if they are drawn from the same distribution. The guarantee is marginal: it averages over the calibration set and over test points, not each x separately.

## What this project uses from it

- Split conformal with the absolute residual as the score, in `src/conformal.py`
- The ⌈(n+1)(1-α)⌉/n quantile
- Scores divided by a predicted standard deviation, which the paper discusses as a way to get adaptive widths

## What I did not understand at first

- Where the +1 in the quantile comes from. With n calibration scores, a new test score is equally likely to fall in any of the n+1 positions when all of them are sorted. That is the whole argument.
- That "marginal" coverage allows the intervals to be too wide in one region and too narrow in another, as long as it averages out. Notebook 03 shows this with plain conformal on the wave data.
- That the guarantee says nothing outside the calibration distribution. The gap and outside regions are exactly that case.
