# BayesNAM

**Paper:** BayesNAM: Leveraging Inconsistency for Reliable Explanations.
Kim, Park, Choi, Lee and Lee. 2024.
<https://arxiv.org/pdf/2411.06367>

**Class:** [`xainam.models.BayesNAM`][xainam.models.BayesNAM]

## Idea

Several NAMs can fit the same data equally well with different explanations, for example when two
features are correlated and one can be used for the other. BayesNAM does not hide this: its weights
are random variables, and each draw of the weights gives another explanation. Where the draws
disagree, the explanation is not reliable.

## Prediction

The function of a feature `j` is a neural network with weights `w_j`. For one draw of the weights:

```text
prediction = bias + f_1(x_1; w_1) + f_2(x_2; w_2) + ... + f_n(x_n; w_n)

w = mu + softplus(rho) * noise,    noise ~ Normal(0, 1)
```

`mu` and `rho` are learned, so every weight has its own Gaussian distribution.

- In training mode, each forward pass draws new weights.
- In evaluation mode, the means `mu` are used, so the prediction is deterministic.
- `sample_contributions` draws several sets of weights. The mean and standard deviation of the
  draws give the shape functions and their uncertainty. It evaluates `batch_size` rows at a time.
- With `pairs`, the pairs of features have their own variational subnetworks, as in `NAM`.

## Training

Bayes by Backprop: the loss is the data loss plus the Kullback-Leibler divergence between the
distribution of the weights and a Gaussian prior (`KLDivergencePenalty`), combined with feature
dropout (`term_dropout`).

## Differences from the paper

The paper uses residual convolutional subnetworks with batch normalization. This model uses the
multilayer perceptrons of the [NAM](nam.md).

## Example

```pycon
>>> from xainam.data import Schema
>>> import torch
>>> from xainam.models import BayesNAM
>>> from xainam.tasks import Regression
>>> model = BayesNAM(schema=Schema.numeric(4), task=Regression(), hidden_sizes=(8,), term_dropout=0.2)
>>> generator = torch.Generator().manual_seed(0)
>>> samples = model.sample_contributions(torch.zeros(5, 4), num_samples=20, generator=generator)
>>> samples.shape  # (num_samples, batch_size, num_terms, num_outputs)
torch.Size([20, 5, 4, 1])

```
