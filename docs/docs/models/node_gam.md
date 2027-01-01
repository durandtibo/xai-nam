# NODEGAM

**Paper:** NODE-GAM: Neural Generalized Additive Model for Interpretable Deep Learning.
Chang, Caruana and Goldenberg. ICLR 2022.
<https://arxiv.org/pdf/2106.01613>

**Class:** [`xainam.models.NODEGAM`][xainam.models.NODEGAM]

## Idea

NODE-GAM uses differentiable decision trees instead of one network per feature. Each tree learns to
use a single feature, so the trees of a feature together form its function.

## Prediction

The model has layers of trees (`num_layers` of `num_trees` trees). The prediction is a weighted sum
of the outputs of all the trees, which groups by feature:

```text
prediction = bias + f_1(x_1) + f_2(x_2) + ... + f_n(x_n)

f_j(x_j) = sum over the trees t that use the feature j of w_t * tree_t(x_j)
```

The trees are _oblivious_: all the nodes of a level share the same split, so a tree of depth `D` has
`D` splits and `2^D` leaves. A split is soft: the value `v` read by the tree goes to one side with a
weight that increases smoothly with `(v - threshold) / scale`. A tree output is:

```text
tree(v) = sum over the leaves l of response_l * product of the split weights on the path to l
```

In the first layer, `v` is the feature. In the next layers, a tree also reads the outputs of the
previous trees of the same feature: `v` is the average of the feature and of these outputs, or, with
`attention_dim`, the feature plus a weighted sum of them.

## Training

The thresholds, scales, leaf responses, weights and the choice of the feature of each tree are
trained by gradient descent. The choice starts soft and becomes hard after `anneal_steps` training
forward passes: train longer than that. Call `initialize` on a batch of training data first.

In evaluation mode, and after annealing, each function depends on its feature only.

## Differences from the paper

The pairwise variant (NODE-GA2M), the QHAdam optimizer, the learning rate warmup and the
preprocessing are not implemented.

## Example

```pycon
>>> from xainam.data import Schema, TableData
>>> import torch
>>> from xainam.models import NODEGAM
>>> from xainam.tasks import Regression
>>> model = NODEGAM(
...     schema=Schema.numeric(3), task=Regression(), num_layers=2, num_trees=16, depth=3
... ).eval()
>>> data = torch.rand(100, 3, generator=torch.Generator().manual_seed(0))
>>> model.initialize(TableData(model.schema, data))
>>> model(data).contributions.shape
torch.Size([100, 3, 1])

```
