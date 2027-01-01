# NATT

**Paper:** Interpretable Additive Tabular Transformer Networks.
Thielmann, Reuter, Kneib, Rügamer and Säfken. TMLR 2024.
<https://openreview.net/forum?id=TdJ7lpzAkD>

**Class:** [`xainam.models.NATT`][xainam.models.NATT]

## Idea

The Neural Additive Tabular Transformer Network keeps one network per numerical feature, which stays
readable, and models all the categorical features together with a transformer, which can capture
their interactions.

## Prediction

With the numerical features `x_1, ..., x_p` and the categorical features `c_1, ..., c_q`:

```text
prediction = bias + f_1(x_1) + f_2(x_2) + ... + f_p(x_p) + f_cat(c_1, c_2, ..., c_q)
```

- Each `f_j` is a multilayer perceptron, as in a [NAM](nam.md).
- For `f_cat`, each category becomes a learned vector. The vectors, together with an extra `[cls]`
  token, go through transformer layers. A multilayer perceptron reads the final `[cls]` token.

`f_cat` is one single term: it is not split between the categorical features. The attention of the
`[cls]` token to each of them (`categorical_importance`) indicates which ones it looks at.

A categorical feature is an input column with the codes `0`, `1`, ... A code out of range is the
"unknown" category. A missing value (NaN) of a nullable categorical feature gives `f_cat` its learned
constant.

## Training

All the parts are trained jointly by gradient descent.

## Differences from the paper

The variant with pairwise interactions of the numerical features (NA2TT) is not implemented.

## Example

```pycon
>>> from xainam.data import Schema
>>> import torch
>>> from xainam.data import Categorical, Numeric, Schema
>>> from xainam.models import NATT
>>> from xainam.tasks import Regression
>>> schema = Schema(
...     [
...         Numeric("a"),
...         Categorical("b", ("u", "v", "w")),
...         Numeric("c"),
...         Categorical("d", ("p", "q", "r", "s", "t")),
...     ]
... )
>>> model = NATT(schema=schema, task=Regression(), embedding_dim=16)
>>> model.terms  # two numerical features and one categorical group
((0,), (2,), (1, 3))
>>> x = torch.tensor([[0.5, 2.0, -0.5, 4.0], [0.1, 0.0, 0.3, 1.0]])
>>> model(x).contributions.shape
torch.Size([2, 3, 1])

```
