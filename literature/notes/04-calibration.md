# On Calibration of Modern Neural Networks

**Citation key:** guo2017calibration
**Read:** sections 1 to 3

## What it claims

Modern classification networks are often overconfident: their predicted probabilities are higher than their accuracy. The paper measures this with reliability diagrams and the expected calibration error, and shows that a single temperature parameter fitted on a validation set fixes most of it.

## What this project uses from it

The paper is about classification, so I did not use its methods directly. I used its question: does a stated confidence match how often the model is right? For regression, the equivalent is whether a 95% interval contains the truth 95% of the time, which is the coverage test in every notebook.

## What I did not understand at first

- How calibration relates to coverage. A classifier is calibrated if, among all predictions made with 80% confidence, 80% are right. Coverage at one level is one point of that curve for intervals. I only checked the 95% level. Checking several levels would be the regression version of a reliability diagram.
- Temperature scaling is close in spirit to the scaled conformal intervals in notebook 03: both fit one number on held-out data to rescale a model's own uncertainty.
