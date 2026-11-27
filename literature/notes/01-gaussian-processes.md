# Gaussian Processes for Machine Learning, chapter 2

**Citation key:** rasmussen2006gaussian
**Read:** chapter 2, sections 2.1 to 2.3, and section 5.4.1 for the marginal likelihood

## What it claims

A GP is a distribution over functions, fully set by a mean and a kernel. If the prior and the noise are Gaussian, conditioning on data has a closed form: the posterior is again a GP, with the mean and variance in equations 2.25 and 2.26. Hyperparameters can be chosen by maximizing the log marginal likelihood (eq. 2.30), which balances fitting the data against the complexity of the model.

## What this project uses from it

- Algorithm 2.1 (Cholesky instead of an inverse), in `src/gp.py`
- The squared-exponential kernel, with a lengthscale and a signal variance
- The difference between the variance of f(x) and of a new noisy y. Coverage of observations needs the second one, which adds the noise variance.

## What I did not understand at first

- Why the marginal likelihood does not just pick the wiggliest function. The log-determinant term grows with model flexibility and acts as the penalty.
- That the noise variance is one number for the whole input space. That is exactly what broke on the wave data, where the noise grows with |x|.
