# MultitaskNAM

**Paper:** Neural Additive Models: Interpretable Machine Learning with Neural Nets.
Agarwal, Melnick, Frosst, Zhang, Lengerich, Caruana and Hinton. NeurIPS 2021.
<https://arxiv.org/pdf/2004.13912>

**Class:** [`xainam.models.MultitaskNAM`][xainam.models.MultitaskNAM]

## Idea

A Neural Additive Model explains a prediction with one function per feature. The multitask variant
predicts several tasks at once. The tasks share the subnetworks of each feature, and each task
chooses how to combine them, so the tasks learn from each other while keeping their own shapes.

## Prediction

Each feature `j` has `K` subnetworks `g_j1, ..., g_jK` (`num_subnets`, by default the number of
tasks). For the task `t`:

```text
prediction_t = bias_t + f_1t(x_1) + f_2t(x_2) + ... + f_nt(x_n)

f_jt(x_j) = a_j1t * g_j1(x_j) + a_j2t * g_j2(x_j) + ... + a_jKt * g_jK(x_j)
```

The subnetworks `g` are shared by the tasks. The weights `a` and `bias_t` are specific to a task.
Each subnetwork is a multilayer perceptron of one feature, with a ReLU or ExU first layer.

## Training

All the tasks are trained together by gradient descent. With `term_dropout`, a feature is dropped
for all the tasks at once.

## Example

```pycon
>>> from xainam.data import Schema
>>> import torch
>>> from xainam.models import MultitaskNAM
>>> from xainam.tasks import Regression
>>> model = MultitaskNAM(schema=Schema.numeric(4), task=Regression(3), hidden_sizes=(8,))
>>> output = model(torch.zeros(5, 4))
>>> output.outputs.shape
torch.Size([5, 3])
>>> output.contributions.shape
torch.Size([5, 4, 3])

```
