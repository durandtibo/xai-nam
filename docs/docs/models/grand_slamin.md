# GrandSlamin

**Paper:** GRAND-SLAMIN' Interpretable Additive Modeling with Structural Constraints.
Ibrahim, Afriat, Behdin and Mazumder. NeurIPS 2023.
<https://proceedings.neurips.cc/paper_files/paper/2023/file/c057cb81b8d3c67093427bf1c16a4e9f-Paper-Conference.pdf>

**Class:** [`xainam.models.GrandSlamin`][xainam.models.GrandSlamin]

## Idea

A model with all the pairs of features has too many terms to read. GrandSlamin learns, along with
the functions, one gate per term that switches the term on or off. It can also require that a pair
is only used when its features are used on their own (a _hierarchy_).

## Prediction

```text
prediction = bias + z_1 * f_1(x_1) + ... + z_n * f_n(x_n)
                  + sum over the pairs (i, j) of q_ij * f_ij(x_i, x_j)
```

Each gate `z` is between 0 and 1. It is the smooth-step of a learned parameter `mu`, of width
`gamma`:

```text
u = min(max(mu / gamma, -1/2), 1/2)
z = -2 u^3 + (3/2) u + 1/2
```

The factor `q_ij` of a pair depends on the `hierarchy`:

| `hierarchy`        | `q_ij`                           | A pair can be used when  |
| ------------------ | -------------------------------- | ------------------------ |
| `"none"` (default) | `z_ij`                           | its gate is open         |
| `"weak"`           | `(z_i + z_j - z_i * z_j) * z_ij` | one of its features is   |
| `"strong"`         | `z_i * z_j * z_ij`               | both of its features are |

## Training

`GateSelectionPenalty` pushes the gates towards 0 and `GateEntropyPenalty` towards 0 or 1.

## Differences from the paper

The paper uses soft decision trees as functions. This model uses the networks of the
[NAM](nam.md).

## Example

```pycon
>>> from xainam.data import Schema
>>> import torch
>>> from xainam.models import GrandSlamin
>>> from xainam.tasks import Regression
>>> model = GrandSlamin(
...     schema=Schema.numeric(3), task=Regression(), hierarchy="strong", hidden_sizes=(8,)
... )
>>> model(torch.zeros(5, 3)).contributions.shape  # 3 features and 3 pairs
torch.Size([5, 6, 1])
>>> model.gates().shape
torch.Size([6])

```
