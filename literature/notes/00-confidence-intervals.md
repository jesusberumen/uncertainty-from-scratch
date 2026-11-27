# Notebook 00: confidence intervals

Answers to the four questions at the end of `notebooks/00_confidence_intervals.ipynb`. Sources: Wasserman ch. 6 and 8, Efron and Tibshirani ch. 1, 2, 12 and 13.

## 1. Why does the fitted slope change when the data changes?

Because the noise is part of the data. Each new set of 30 points has different noise, and least squares fits the noise along with the line. With noise of 1.5 and x between 0 and 5, the middle 95% of a thousand refits went from 1.62 to 2.41. The true slope is 2.

## 2. What does the bootstrap replace, and why is that allowed?

It replaces collecting new datasets, which you can't do in practice. Resampling with replacement treats the 30 points you have as a stand-in for the whole population. That works when the sample looks like the population, which is more likely the more points you have. In the notebook the bootstrap histogram had about the same width as the histogram from fresh data, but it was centred on my estimate (2.15) and not on 2.

## 3. What is slightly wrong with "there is a 95% chance the true slope is in my interval"?

The true slope is fixed, so once the interval is computed it either contains it or not. The 95% belongs to the procedure: if you repeat it many times, about 95% of the intervals catch the truth. My interval was [1.81, 2.46], and it happens to contain 2. In the coverage test, 280 of 300 intervals did (93%).

What confused me at first is that the sentence in the question is close to how a Bayesian credible interval is read. That is a different object and needs a prior. Notebook 01 gets closer to it.

## 4. What happens to the interval with n = 300, and why?

It shrinks from [1.81, 2.46] (width 0.66) to [1.81, 2.04] (width 0.22), about 2.9 times narrower. The standard error of a least-squares slope goes as 1/√n, so ten times more data should give √10 ≈ 3.2 times narrower. The gap between 2.9 and 3.2 comes from using a single random dataset for each n.

## What I would check next

The coverage came out at 93%, a bit under 95%. Percentile intervals are known to undercover with small samples. Efron and Tibshirani describe corrected intervals (BCa) for this. I did not try them here.
