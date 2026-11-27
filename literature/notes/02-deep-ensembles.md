# Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles

**Citation key:** lakshminarayanan2017simple
**Read:** sections 1 to 3, and the 1D regression figure

## What it claims

Train several networks from different random starts, each predicting a mean and a variance with the Gaussian negative log-likelihood, and combine them as a mixture. This gives uncertainty estimates as good as or better than Bayesian neural networks, with less work. The paper also uses adversarial training, which I left out.

## What this project uses from it

- The two-output network and the NLL loss, in `src/mlp.py`
- The mixture formula: mean of the means, and variance equal to the average variance plus the variance of the means
- Five members, as in the paper's experiments

## What I did not understand at first

- How a variance output can be trained at all without a label for it. The NLL rewards a small variance only where the error is small, so the network learns it from the residuals.
- That the two parts of the mixture variance mean different things. The average predicted variance is noise in the data. The spread of the means is the networks not knowing. Plotting them separately in notebook 02 made this clear.
- The softplus on the variance and the warm-up period are my choices, not the paper's exact recipe.
