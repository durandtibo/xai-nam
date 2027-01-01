# Data

:book: This page describes the `xainam.data` package.

## Scaling the features

A model takes the features in their raw units and scales them itself to `[-1, 1]`, as in the
paper. The scaling is done in the precision of the features, before they are converted to the dtype of
the model: give times in seconds or other values with a large offset as `float64` (for example with
`to_tensors(..., dtype=torch.float64)`), because a `float32` tensor has already lost their precision.
`initialize` fits its `scaler` on the training data, and `fit` and `fit_ridge` call it for a
model that is not initialized, so no separate step is needed. The scaling is saved in the
`state_dict`, and it does not change when a model is trained further. The columns of the
categorical features of `NATT` are not scaled.

```pycon
>>> from xainam.data import Schema
>>> import torch
>>> from xainam.models import NAM
>>> from xainam.tasks import Regression
>>> model = NAM(schema=Schema.numeric(2), task=Regression())
>>> model.initialize(torch.tensor([[0.0, 10.0], [4.0, 30.0]]))
>>> model.scaler.scale(torch.tensor([[2.0, 10.0]]))
tensor([[ 0., -1.]])

```

`MinMaxScaler`, which the models use, can also be used alone. It scales each feature linearly to `[-1, 1]` by default, as in the paper. Fit it on the
training data. It is a `torch.nn.Module`, so its statistics are saved in the `state_dict`. Another
range is set with `feature_range`. Values outside the fitted range are mapped outside
`feature_range`, and a constant feature is mapped to its lower bound.

```pycon
>>> import torch
>>> from xainam.data import MinMaxScaler
>>> scaler = MinMaxScaler(2).fit(torch.tensor([[0.0, 10.0], [4.0, 30.0]]))
>>> scaled = scaler(torch.tensor([[2.0, 10.0]]))
>>> scaled
tensor([[ 0., -1.]])
>>> scaler.inverse_transform(scaled)
tensor([[ 2., 10.]])

```

`features` restricts the scaling to some columns, and leaves the others unchanged in both
directions, for example the codes of categorical features. The `state_dict` of the scaler stores
`features` and `feature_range`, so it only loads into a scaler built with the same values.

```pycon
>>> scaler = MinMaxScaler(2, features=[1]).fit(torch.tensor([[0.0, 10.0], [4.0, 30.0]]))
>>> scaler(torch.tensor([[3.0, 10.0]]))
tensor([[ 3., -1.]])

```

## Schema and table data

A `Schema` describes the features: their names, their kinds (`Numeric` or `Categorical`, with its
categories) and whether they are nullable. A `TableData` holds the tensors of a dataset with its
schema. A category is its position in the categories, and a missing value is NaN, which only a
nullable feature can have. No model or training function reads a `TableData` yet: they take the
tensors described in the next sections.

`Schema.infer` builds the schema of a `polars` DataFrame, on the training data. `TableData.from_frame`
reads a DataFrame with a schema, so the codes of the categories are those of the training data. A
category that is not in the schema is read as missing.

```pycon
>>> from coola.utils.imports import is_polars_available
>>> from xainam.data import Schema, TableData
>>> if is_polars_available():
...     import polars as pl
...
...     frame = pl.DataFrame({"age": [20, 30, None], "city": ["b", "a", "b"], "churn": [0, 1, 1]})
...     schema = Schema.infer(frame, features=["age", "city"])
...     table = TableData.from_frame(frame, schema, target="churn")
...     first, second = table.split([2, 1])
...     print(schema.names, len(first), len(second))
('age', 'city') 2 1

```

## Missing values

Missing values are marked by a `missing` mask, a `bool` tensor of the shape of the features, and
the features are NaN at these positions, as in a
[`TabularData`](#from-a-dataframe-to-tensors). The mask is the only source of missingness: a NaN that
is not marked is an error. There are two ways to handle them, described by the models and
data tools below. Imputing them without telling the model can distort the shape functions.

**Indicator features.** `MissingIndicatorImputer` replaces each missing value by the mean of its
feature and appends one indicator feature per feature that has missing values, the
[missing indicator method](https://arxiv.org/pdf/2211.09259). A model then learns the effect of the
missingness as the effect of a feature. Fit it on the training data, apply it before the model, and
build the model with `num_output_features` features. `features` restricts the indicators to some
features, for example those whose missingness is associated with the target.

```pycon
>>> import torch
>>> from xainam.data import MissingIndicatorImputer
>>> nan = float("nan")
>>> train = torch.tensor([[1.0, 4.0], [nan, 8.0], [3.0, 6.0]])
>>> missing = torch.isnan(train)
>>> imputer = MissingIndicatorImputer(2).fit(train, missing=missing)
>>> imputer(train, missing=missing)
tensor([[1., 4., 0.],
        [2., 8., 1.],
        [3., 6., 0.]])

```

**Dedicated handling.** Building a model with `missing_values=True` lets it take missing values
directly, with `model(x, missing=mask)`: a term with a missing feature has a learned contribution, and the shape functions only
learn from the observed values. The mask is also given to `initialize`, which fits the scaling on
the observed values only, to `fit` and to the other functions that read data.

```pycon
>>> from xainam.models import NAM
>>> from xainam.tasks import Regression
>>> model = NAM(schema=Schema.numeric(2), task=Regression(), hidden_sizes=(4,), missing_values=True)
>>> model.initialize(train, missing=torch.isnan(train))
>>> missing = torch.isnan(train)
>>> bool(torch.isfinite(model(train, missing=missing).outputs).all())
True

```

`model(x, missing=mask)` ignores the values of `x` where `mask` is `True`. The two names say
different things: `missing_values=True` makes the model learn an effect of missingness, and
`missing` says which values of an input are missing. A model that does not handle missing values
raises a `ValueError` when it receives a mask.

A NaN that is not marked is not a missing value. The functions that read data, such as `fit`,
`initialize` or the explanations, raise a `ValueError`. The forward pass does not read the values, so
that it can be compiled: it gives NaN contributions to the terms of the feature, and so a NaN
prediction.

```pycon
>>> missing = torch.tensor([[False, True]])
>>> output = model(torch.tensor([[0.5, 0.0]]), missing=missing)
>>> bool(torch.isfinite(output.outputs).all())
True

```

The contribution of a term when a feature is missing is the one of
`model(x, missing=mask).contributions` on a row where the feature is marked, and `local_contributions` centers it like any other. A pair has one such
value, whichever of its features is missing.

[`DNAMite`](models.md#dnamite) and the categorical features of [`NATT`](models.md#natt) handle
missing values themselves: a missing category is the unknown category. The model has no learned
contribution for these terms, even with `missing_values=True`. A `NATT` still needs
`missing_values=True` to accept a mask, because of its numerical features.

## Survival data

For right-censored data, a sample has the time at which its follow-up stops and an event indicator:
`1` if the event happened at that time, `0` if the sample is censored. `kaplan_meier` estimates the
survival function, and `sample_risk_sets` builds the inputs, targets and, with `missing`, the mask of
missing values of a `TimeNAM` (see [Survival analysis](models.md#survival-analysis)).

```pycon
>>> import torch
>>> from xainam.data import kaplan_meier
>>> times, survival = kaplan_meier(torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.tensor([1, 0, 1, 1]))
>>> survival
tensor([0.7500, 0.7500, 0.3750, 0.0000])

```

## Synthetic data

`make_additive_data` creates a regression dataset whose target is a sum of known functions of the
features plus Gaussian noise. It can be used to check that a model recovers these functions. The
features are uniform in `[-1, 1)`. `names` chooses the function of each feature, `noise_std` the
standard deviation of the noise, and `generator` makes the data reproducible. The synthetic
functions return a [`TabularData`](#from-a-dataframe-to-tensors), which also has the noiseless
`contributions`, of shape `(num_examples, num_features, num_outputs)`. It is `None` for data
without a known truth.

```pycon
>>> import torch
>>> from xainam.data.synthetic import SHAPE_FUNCTIONS, make_additive_data
>>> sorted(SHAPE_FUNCTIONS)
['jagged', 'linear', 'quadratic', 'sine', 'zero']
>>> data = make_additive_data(100, generator=torch.Generator().manual_seed(0))
>>> data.feature_names
('linear', 'quadratic', 'sine', 'jagged', 'zero')
>>> data.features.shape, data.target.shape
(torch.Size([100, 5]), torch.Size([100, 1]))

```

The `summary` method of a `TabularData` returns a string with the number of examples, features
and outputs, the names of the targets and classes, and the data type and device of the features.

```pycon
>>> print(data.summary())
TabularData(
  (num_examples): 100
  (num_features): 5
  (num_outputs): 1
  (target_names): ('target',)
  (class_names): ()
  (dtype): torch.float32
  (device): cpu
)

```

`make_seasonal_data` creates the hourly time series of Figure 1 of
[Siems et al. (2023)](https://proceedings.neurips.cc/paper_files/paper/2023/file/3c6696d70d364337cf98dcb7c652a770-Paper-Conference.pdf):
a daily step function (from 09:00 to 17:00) plus a weekly one (the weekend), standardized. Its two
features are the position in the day and in the week, in `[-1, 1)`. The second feature determines
the first one, so it can be used to study concurvity. The samples are in chronological order and
have no noise by default.

```pycon
>>> from xainam.data.synthetic import make_seasonal_data
>>> data = make_seasonal_data(5000)
>>> data.feature_names
('daily', 'weekly')
>>> data.features.shape, data.contributions.shape
(torch.Size([5000, 2]), torch.Size([5000, 2, 1]))

```

`make_sensitivity_data` creates the regression dataset of the simulation of
[Sensitivity based Neural Networks Explanations](https://arxiv.org/abs/1812.01029) (section 3).
The five features are independent standard Gaussian variables, and the target is
`cos(x1) + sin(x2) + 2 * x3 + x4 + x5 / 100` plus Gaussian noise of standard deviation 0.1.

```pycon
>>> from xainam.data import split_data
>>> from xainam.data.synthetic import make_sensitivity_data
>>> sensitivity = make_sensitivity_data(10000, generator=torch.Generator().manual_seed(0))
>>> train, test = split_data(sensitivity, [8500, 1500])
>>> train.features.shape
torch.Size([8500, 5])

```

`split_data` splits a `TabularData` into consecutive parts, for example training, validation and
test sets. The samples are not shuffled.

```pycon
>>> from xainam.data import split_data
>>> from xainam.data.synthetic import make_additive_data
>>> train, val, test = split_data(make_additive_data(100), [80, 10, 10])
>>> val.features.shape
torch.Size([10, 5])

```

`add_noise_features` adds random features that have no effect on the target to a `TabularData`,
to check that a model learns that they are not important. They are named `noise_0`, `noise_1`,
..., and their contributions, if the data have them, are zero.

```pycon
>>> from xainam.data.synthetic import add_noise_features
>>> noisy = add_noise_features(data, 3, generator=torch.Generator().manual_seed(0))
>>> noisy.feature_names
('daily', 'weekly', 'noise_0', 'noise_1', 'noise_2')
>>> noisy.features.shape
torch.Size([5000, 5])

```

### Schema and table data

A `Schema` describes the features: their names, their kinds (`Numeric` or `Categorical`, with its
categories) and whether they are nullable. A `TableData` holds the tensors of a dataset with its
schema. A category is its position in the categories, and a missing value is NaN, which only a
nullable feature can have. No model or training function reads a `TableData` yet: they take the
tensors described in the next sections.

`Schema.infer` builds the schema of a `polars` DataFrame, on the training data. `TableData.from_frame`
reads a DataFrame with a schema, so the codes of the categories are those of the training data. A
category that is not in the schema is read as missing.

```pycon
>>> from coola.utils.imports import is_polars_available
>>> from xainam.data import Schema, TableData
>>> if is_polars_available():
...     import polars as pl
...
...     frame = pl.DataFrame({"age": [20, 30, None], "city": ["b", "a", "b"], "churn": [0, 1, 1]})
...     schema = Schema.infer(frame, features=["age", "city"])
...     table = TableData.from_frame(frame, schema, target="churn")
...     first, second = table.split([2, 1])
...     print(schema.names, len(first), len(second))
('age', 'city') 2 1

```

## Missing values

`add_missing_values` removes feature values completely at random from a `TabularData`: they are NaN
and marked in `missing`. The targets and contributions still come from the true values, so a
comparison of a model with the ground truth must skip the missing positions.

```pycon
>>> from xainam.data.synthetic import add_missing_values
>>> incomplete = add_missing_values(data, rate=0.2, generator=torch.Generator().manual_seed(0))
>>> bool((incomplete.features.isnan() == incomplete.missing).all())
True

```

### Multitask data

`make_multitask_data` creates the synthetic dataset of the multitask experiments of the Neural
Additive Models paper ([sections 4.2.1 and A.8.1](https://arxiv.org/pdf/2004.13912)). It has 3
features and 6 regression tasks, which share the functions of the first two features and differ in
the function of the third one. The paper trains on 2500 samples and tests on 10000 samples.

```pycon
>>> import torch
>>> from xainam.data import split_data
>>> from xainam.data.synthetic import make_multitask_data
>>> data = make_multitask_data(12500, generator=torch.Generator().manual_seed(0))
>>> train, test = split_data(data, [2500, 10000])
>>> train.target.shape
torch.Size([2500, 6])

```

## From a DataFrame to tensors

`to_tensors` converts the columns of a [`polars`](https://pola.rs) DataFrame to the tensors of a
`TabularData`. It needs the `datasets` extra.

The tensors are `float32`, or the floating point `dtype` given. `float32` rounds large values, such as
integers above `2**24`: `dtype=torch.float64` keeps them. A target cannot be missing, so a target
column with a null, a NaN or an infinite value raises a `ValueError`.

```shell
uv pip install "xainam[datasets] @ git+https://github.com/durandtibo/xai-nam.git"
```

| Column              | Tensor                                                    |
| ------------------- | --------------------------------------------------------- |
| integer, float      | the value as `float32`                                    |
| enum                | the position of the value in the enum                     |
| boolean             | 0 for false, 1 for true                                   |
| string, categorical | an error, unless its categories are given by `categories` |
| null, in any column | NaN, and marked in `missing` for a feature                |
| NaN, in a feature   | an error                                                  |

```pycon
>>> from xainam.data import to_tensors
>>> from coola.utils.imports import is_polars_available
>>> if is_polars_available():
...     import polars as pl
...
...     frame = pl.DataFrame({"age": [20, 30], "sex": ["Male", "Female"], "label": [0, 1]})
...     data = to_tensors(frame, target=("label",), categories={"sex": ("Female", "Male")})
...     print(data.categorical_features, data.numerical_features)
{1: 2} (0,)

```

Only a null is a missing value. A float NaN in a feature column raises a `ValueError`, because it
is more likely the result of a bug than a value that was not recorded. A frame that uses NaN for
missing values, for example one converted from `numpy` or `pandas`, is converted first with
`frame.fill_nan(None)`.

`missing` is a `bool` tensor of the shape of `features`, `True` where a value is missing, and
`features` is NaN at these positions. It is `None` if no feature has a null. A `TabularData` built
directly follows the same rule: its features are NaN exactly where `missing` is `True`.
`split_data` and `add_noise_features` keep the mask.

```pycon
>>> from xainam.data import to_tensors
>>> from coola.utils.imports import is_polars_available
>>> if is_polars_available():
...     import polars as pl
...
...     frame = pl.DataFrame({"age": [20, None], "label": [0, 1]})
...     print(to_tensors(frame, target=("label",)).missing.tolist())
[[False], [True]]

```

`NATT` reads the categorical features from its schema, and `numerical_features` is the
`features` argument of `MinMaxScaler`. The other models treat a code as a number, so the order of the
categories matters to them. One-hot encode such a column on the frame (`to_dummies`) if it has no
order.
