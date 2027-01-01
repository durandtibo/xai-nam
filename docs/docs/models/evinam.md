# EviNAM

**Paper:** EviNAM: Intelligibility and Uncertainty via Evidential Neural Additive Models.
Schleibaum, Thielmann, Teusch, Säfken and Müller. 2026.
<https://arxiv.org/pdf/2601.08556>

**Class:** a [`xainam.models.NAM`][xainam.models.NAM] with the task
[`xainam.tasks.EvidentialRegression`][xainam.tasks.EvidentialRegression] or
[`xainam.tasks.EvidentialClassification`][xainam.tasks.EvidentialClassification]

## Idea

EviNAM does not only predict a value: it predicts the parameters of a distribution over the
distribution of the target (_evidential learning_). One forward pass gives a prediction, its
uncertainty and the contribution of each feature to each parameter.

## Prediction

For a regression, the model predicts the four parameters of a Normal-Inverse-Gamma distribution.
Each one is its own additive model, with `softplus(z) = log(1 + exp(z))` applied to every term of
the parameters that must be positive:

```text
gamma =     b_gamma             + f_1_gamma(x_1)           + ... + f_n_gamma(x_n)
nu    =     softplus(b_nu)      + softplus(f_1_nu(x_1))    + ... + softplus(f_n_nu(x_n))
alpha = 1 + softplus(b_alpha)   + softplus(f_1_alpha(x_1)) + ... + softplus(f_n_alpha(x_n))
beta  =     softplus(b_beta)    + softplus(f_1_beta(x_1))  + ... + softplus(f_n_beta(x_n))
```

The predicted value is `gamma`. The noise of the data (aleatoric uncertainty) is
`sqrt(beta * (1 + nu) / (alpha * nu))`, and the lack of knowledge of the model (epistemic
uncertainty) is `1 / sqrt(nu)`, equation 4 of the paper.

For a classification with `C` classes, the model predicts the parameters of a Dirichlet
distribution, one per class `c`:

```text
alpha_c = 1 + softplus(b_c) + softplus(f_1c(x_1)) + ... + softplus(f_nc(x_n))

probability_c = alpha_c / (alpha_1 + ... + alpha_C)
```

The `f` are the outputs of the networks of a [NAM](nam.md). Pairs of features can be added with
`pairs`.

## Training

`fit` trains the model with the loss of its task.

## Example

```pycon
>>> from xainam.data import Schema
>>> import torch
>>> from xainam.models import NAM
>>> from xainam.tasks import EvidentialRegression
>>> model = NAM(schema=Schema.numeric(4), task=EvidentialRegression(), hidden_sizes=(8,)).eval()
>>> outputs = model(torch.zeros(5, 4)).outputs
>>> outputs.shape  # (gamma, nu, alpha, beta)
torch.Size([5, 4])
>>> uncertainty = model.task.uncertainty(outputs)
>>> uncertainty["aleatoric"].shape, uncertainty["epistemic"].shape
(torch.Size([5, 1]), torch.Size([5, 1]))

```
