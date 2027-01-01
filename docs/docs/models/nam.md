# NAM

**Paper:** Neural Additive Models: Interpretable Machine Learning with Neural Nets.
Agarwal, Melnick, Frosst, Zhang, Lengerich, Caruana and Hinton. NeurIPS 2021.
<https://arxiv.org/pdf/2004.13912>

**Class:** [`xainam.models.NAM`][xainam.models.NAM]

## Idea

A Neural Additive Model gives each feature its own small neural network. A network only sees its
feature, so the effect of a feature can be read by plotting its network, while the network can still
learn a highly non-linear shape.

## Prediction

```text
prediction = bias + f_1(x_1) + f_2(x_2) + ... + f_n(x_n)
```

With pairwise interactions (the `pairs` argument, empty by default), one network per chosen pair is
added:

```text
prediction = bias + f_1(x_1) + ... + f_n(x_n) + sum over the pairs (i, j) of f_ij(x_i, x_j)
```

## The function of a feature

Each `f_j` is a multilayer perceptron, by default with hidden layers of 64, 64 and 32 units, ReLU
activations and optional dropout. Its output layer has no bias, because `bias` is shared by all the
terms.

The first hidden layer can instead be an ExU (exp-centered) layer, which fits jagged functions. A
unit `o` computes:

```text
h_o = min(max(sum over i of exp(w_io) * (x_i - b_io), 0), 1)
```

## Training

The networks are trained jointly by gradient descent. The paper regularizes them with dropout,
weight decay, a penalty on the outputs of the networks and _feature dropout_, which drops whole
terms (`term_dropout`). It also averages several models, see [Ensemble](ensemble.md). The model
scales the features to `[-1, 1]` itself.

## Example

```pycon
>>> from xainam.data import Schema
>>> import torch
>>> from xainam.models import NAM
>>> from xainam.tasks import Regression
>>> model = NAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(16, 8)).eval()
>>> output = model(torch.ones(4, 3))
>>> output.contributions.shape
torch.Size([4, 3, 1])
>>> torch.allclose(output.outputs, model.bias + output.contributions.sum(dim=1))
True

```

## Related

A `NAM` with the `Cox` task is a CoxNAM for survival analysis: the prediction is then a log
relative hazard.
