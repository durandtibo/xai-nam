# TimeNAM

**Paper:** Extending the Neural Additive Model for Survival Analysis with EHR Data.
Peroni, Kurban, Yang, Kim, Kang and Song. 2022.
<https://arxiv.org/pdf/2211.07814>

**Class:** [`xainam.models.TimeNAM`][xainam.models.TimeNAM]

## Idea

Survival analysis predicts when an event happens. The classical Cox model assumes that the effect of
a feature on the risk is the same at all times. TimeNAM removes this assumption: each function
depends on one feature _and_ on the time.

## Prediction

The prediction is the log of the relative risk (_hazard_) at the time `t`:

```text
prediction = bias + f_1(x_1, t) + f_2(x_2, t) + ... + f_n(x_n, t)

hazard(t | x) = baseline_hazard(t) * exp(prediction)
```

Each `f_j` is a multilayer perceptron of two inputs, the feature and the time, so it is a surface
rather than a curve. The input of the model has one column per feature followed by the time, and
the schema describes the time column too.

## Training

`sample_risk_sets` builds the rows: each subject with an event, followed by subjects still at risk
at that time. It returns the rows, their target and, with `missing`, their mask of missing values.
the `CoxTime` task compares their risks. Scale the time like the features. `shape_surfaces`
and `plot_shape_surfaces` show the functions.

## Differences from the paper

The pairwise variant (TimeNA2M) is not implemented. The baseline hazard, needed to turn predictions
into survival probabilities, is not estimated either.

## Example

```pycon
>>> from xainam.data import Schema
>>> import torch
>>> from xainam.models import TimeNAM
>>> from xainam.tasks import Regression
>>> model = TimeNAM(
...     schema=Schema.numeric(4), task=Regression(), hidden_sizes=(8,)
... )  # 3 features and the time
>>> model.terms
((0, 3), (1, 3), (2, 3))
>>> model(torch.zeros(5, 4)).contributions.shape
torch.Size([5, 3, 1])

```
