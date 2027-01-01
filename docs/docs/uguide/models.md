# Models

:book: This page describes the `xainam.models` package.

The [model catalog](../models/index.md) presents each model: its paper and how it computes a
prediction.

## The output of a model

The models take a batch of features of shape `(batch_size, num_features)` and return an
`AdditiveOutput`:

- `outputs`, of shape `(batch_size, num_outputs)`: the intercept of the model plus the sum of
  the contributions. They are on the scale of the link function (a logit for a binary
  classification). The intercept is `model.intercept`, which is `model.bias` for most tasks.
- `contributions`, of shape `(batch_size, num_terms, num_outputs)`: the value of each term.

```pycon
>>> from xainam.data import Schema
>>> import torch
>>> from xainam.models import NAM
>>> from xainam.tasks import Regression
>>> model = NAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(16, 8)).eval()
>>> output = model(torch.ones(4, 3))
>>> torch.allclose(output.outputs, model.bias + output.contributions.sum(dim=1))
True

```

Every model is built with its [task](training.md#tasks), such as `Regression()` or `Binary()`, which
gives the number of outputs and the loss. It is also built with the
[schema](data.md#schema-and-table-data) of its features, which it keeps as `model.schema`: the
position of a feature in the schema is its column in the input. For data without names,
`Schema.numeric(n)` describes `n` numerical features. `model.predict` reads the outputs with the task and gives
the mean of the target.

## NAM

`NAM` has one subnetwork per feature. It takes the features in their raw units and scales them
itself (see [Data](data.md#scaling-the-features)).

| Argument       | Meaning                                                | Default        |
| -------------- | ------------------------------------------------------ | -------------- |
| `schema`       | schema of the features                                 | required       |
| `task`         | the task, which gives the number of outputs            | required       |
| `hidden_sizes` | number of units of each hidden layer                   | `(64, 64, 32)` |
| `activation`   | type of the first hidden layer: `"relu"` or `"exu"`    | `"relu"`       |
| `dropout`      | dropout probability inside the subnetworks             | `0.0`          |
| `term_dropout` | probability to drop a whole subnetwork during training | `0.0`          |

ExU layers let a subnetwork fit jagged functions:

```pycon
>>> from xainam.models import NAM
>>> from xainam.tasks import Regression
>>> model = NAM(schema=Schema.numeric(8), task=Regression(), hidden_sizes=(16, 8), activation="exu")
>>> model.num_terms
8

```

## Switching terms off

`switch_off` replaces terms by a constant, the mean of their contribution on the data it receives, so
the mean prediction does not change and nothing else is modified. `switch_on` restores them. The
switched-off terms and their constants are saved in the `state_dict`.

```pycon
>>> import torch
>>> from xainam.data import TableData
>>> from xainam.models import NAM
>>> from xainam.tasks import Regression
>>> model = NAM(schema=Schema.numeric(3), task=Regression()).eval()
>>> data = torch.rand(20, 3, generator=torch.Generator().manual_seed(0))
>>> before = model(data).outputs.mean()
>>> model.switch_off([1], TableData(model.schema, data))
>>> model.active_terms
(0, 2)
>>> torch.allclose(model(data).outputs.mean(), before, atol=1e-5)
True
>>> model.switch_on([1])
>>> model.active_terms
(0, 1, 2)

```

## NBM

`NBM` is the Neural Basis Model. Instead of one subnetwork per feature, a single network computes
`num_bases` basis functions shared by all the features, and the function of a feature is a linear
combination of them. The number of parameters grows much more slowly with the number of features
than with a `NAM`.

| Argument        | Meaning                                             | Default           |
| --------------- | --------------------------------------------------- | ----------------- |
| `num_bases`     | number of basis functions                           | `100`             |
| `hidden_sizes`  | number of units of each hidden layer of the network | `(256, 128, 128)` |
| `dropout`       | dropout probability inside the basis network        | `0.0`             |
| `basis_dropout` | probability to drop a basis value during training   | `0.0`             |
| `batch_norm`    | batch normalization in the basis network            | `True`            |
| `term_dropout`  | probability to drop a whole term during training    | `0.0`             |

```pycon
>>> import torch
>>> from xainam.models import NBM
>>> from xainam.tasks import Regression
>>> model = NBM(schema=Schema.numeric(20), task=Regression(), num_bases=10, hidden_sizes=(16,)).eval()
>>> model(torch.zeros(5, 20)).contributions.shape
torch.Size([5, 20, 1])

```

## Pairwise interactions

The `pairs` argument of `NAM` and `NBM` adds an interaction term for each given pair of features,
after the main effects. It is `"all"` for all the pairs, whose number grows quadratically with the
number of features, or a list of pairs. It is empty by default.

```pycon
>>> import torch
>>> from xainam.models import NAM
>>> from xainam.tasks import Regression
>>> model = NAM(
...     schema=Schema.numeric(4), task=Regression(), pairs=[(0, 1), (2, 3)], hidden_sizes=(8,)
... ).eval()
>>> model.terms
((0,), (1,), (2,), (3,), (0, 1), (2, 3))
>>> model(torch.zeros(5, 4)).contributions.shape
torch.Size([5, 6, 1])

```

A `NAM` has one subnetwork per pair. An `NBM` computes its main effects from a basis of one variable
and its pairs from a basis of two variables.

```pycon
>>> from xainam.models import NBM
>>> from xainam.tasks import Regression
>>> model = NBM(
...     schema=Schema.numeric(3), task=Regression(), pairs=[(0, 2)], num_bases=5, hidden_sizes=(8,)
... )
>>> model.terms
((0,), (1,), (2,), (0, 2))

```

The split between a pair and the main effects of its features is not unique: the pair can absorb a
part of them.

## Choosing the pairs

The number of pairs grows quadratically, so they are usually chosen after fitting the main effects.
`interaction_strength` scores each pair with FAST on the residuals of the main effects, and
`select_pairs` keeps the strongest ones, optionally under a heredity constraint: `"strong"` only
allows a pair if the main effects of both features are in the model, `"weak"` if at least one is.

```pycon
>>> import torch
>>> from xainam.data import TableData
>>> from xainam.interactions import interaction_strength, select_pairs
>>> from xainam.models import NAM
>>> from xainam.utils.pairs import resolve_pairs
>>> from xainam.tasks import Regression
>>> features = torch.rand(200, 4, generator=torch.Generator().manual_seed(0)) - 0.5
>>> residuals = features[:, 1:2] * features[:, 3:]  # target - prediction of a main effects model
>>> candidates = resolve_pairs(4)
>>> data = TableData(Schema.numeric(4), features)
>>> strengths = interaction_strength(data, residuals, pairs=candidates)
>>> pairs = select_pairs(candidates, strengths, num_pairs=1, main_effects={1}, heredity="weak")
>>> pairs
((1, 3),)
>>> model = NAM(schema=Schema.numeric(4), task=Regression(), pairs=pairs)

```

## Selecting terms with gates: GrandSlamin

`GrandSlamin` is a `NAM` with all the pairs by default and one gate per term, between 0 and 1,
learned with the model. With `hierarchy="weak"` a pair also needs the gate of one of its main
effects, and with `"strong"` of both. Train it with `GateSelectionPenalty`, which switches terms
off, and `GateEntropyPenalty`, which makes the gates binary. `gates` returns the gate of each term,
and `effective_gates` the factor that multiplies each contribution once the hierarchy is applied.

`GrandSlamin` takes the arguments of `NAM`, plus:

| Argument    | Meaning                                               | Default  |
| ----------- | ----------------------------------------------------- | -------- |
| `hierarchy` | `"none"`, `"weak"` or `"strong"`                      | `"none"` |
| `gamma`     | width of the interval where a gate is between 0 and 1 | `1.0`    |

```pycon
>>> import torch
>>> from xainam.models import GrandSlamin
>>> from xainam.penalties import GateEntropyPenalty, GateSelectionPenalty
>>> from xainam.tasks import Regression
>>> model = GrandSlamin(
...     schema=Schema.numeric(3), task=Regression(), hierarchy="weak", hidden_sizes=(8,)
... )
>>> penalties = [GateSelectionPenalty(weight=0.01), GateEntropyPenalty(weight=0.001)]
>>> model.effective_gates().shape
torch.Size([6])

```

## Low-rank polynomials: SPAM

`SPAM` is a linear model plus pairwise interactions of low rank: the matrix of the interactions is
the sum of `rank` rank-one matrices, so the number of parameters grows linearly with the number of
features. It has no subnetwork. With `geometric_rescaling=True` (the default), a pair is a multiple
of `sign(x_i x_j) sqrt(|x_i x_j|)`, and of `x_i x_j` with `False`, where the features are those
scaled by the model to `[-1, 1]`.

| Argument              | Meaning                                          | Default  |
| --------------------- | ------------------------------------------------ | -------- |
| `schema`              | schema of the features                           | required |
| `task`                | the task, which gives the number of outputs      | required |
| `rank`                | number of rank-one matrices                      | `8`      |
| `geometric_rescaling` | use `sign(x) sqrt(\|x\|)` in the interactions    | `True`   |
| `basis_dropout`       | probability to drop a direction during training  | `0.0`    |
| `term_dropout`        | probability to drop a whole term during training | `0.0`    |

```pycon
>>> import torch
>>> from xainam.models import SPAM
>>> from xainam.tasks import Regression
>>> model = SPAM(schema=Schema.numeric(4), task=Regression(), rank=2, geometric_rescaling=False).eval()
>>> model(torch.ones(5, 4)).contributions.shape  # 4 main effects and 6 pairs
torch.Size([5, 10, 1])

```

## MultitaskNAM

`MultitaskNAM` predicts several tasks. Each feature has `num_subnets` subnetworks shared by the
tasks, and the shape function of a feature for a task is a weighted sum of their outputs, with
weights specific to the task. `num_subnets` defaults to the number of outputs of the task, such as `Regression(3)` for three
targets. The other arguments
(`hidden_sizes`, `activation`, `dropout` and `term_dropout`) are those of `NAM`.

```pycon
>>> import torch
>>> from xainam.models import MultitaskNAM
>>> from xainam.tasks import Regression
>>> model = MultitaskNAM(schema=Schema.numeric(4), task=Regression(3), hidden_sizes=(8,))
>>> model(torch.zeros(5, 4)).outputs.shape
torch.Size([5, 3])

```

## BayesNAM

`BayesNAM` is a NAM whose subnetworks have a Gaussian distribution over their weights, trained with
Bayes by Backprop and feature dropout ([Kim et al., 2024](https://arxiv.org/pdf/2411.06367)).
Each draw of the weights is another explanation, so the spread of the shape functions shows where
they are not reliable: regions with little data, or correlated features.

Train it with `KLDivergencePenalty(weight=1 / num_samples)`; the weight has no default, as a weight
that is too large removes the model. In training mode each forward pass
draws new weights. In evaluation mode the means of the weights are used, so predictions and
explanations are deterministic. `sample_contributions` draws weights, with the `generator` it is
given, or with the global one (`torch.manual_seed`):

```pycon
>>> import torch
>>> from xainam.models import BayesNAM
>>> from xainam.penalties import KLDivergencePenalty
>>> from xainam.tasks import Regression
>>> model = BayesNAM(schema=Schema.numeric(4), task=Regression(), hidden_sizes=(8,), term_dropout=0.2)
>>> penalty = KLDivergencePenalty(weight=1 / 1000)
>>> generator = torch.Generator().manual_seed(0)
>>> samples = model.sample_contributions(torch.zeros(5, 4), num_samples=20, generator=generator)
>>> samples.shape  # (num_samples, batch_size, num_terms, num_outputs)
torch.Size([20, 5, 4, 1])
>>> samples.mean(dim=0).shape, samples.std(dim=0).shape
(torch.Size([5, 4, 1]), torch.Size([5, 4, 1]))

```

A sample is one draw of the weights applied to all the rows, which are evaluated `batch_size` at a
time (default `4096`). It takes the arguments of `NAM` except `activation`, including `pairs`, plus `initial_std` (default `1e-4`) and
`prior_std` (default `1.0`). The paper uses residual convolutional subnetworks; this model uses the
multilayer perceptrons of `NAM`.

## Evidential models

With an evidential task, a model predicts the parameters of an evidential distribution in one
forward pass ([Schleibaum et al., 2026](https://arxiv.org/pdf/2601.08556)), as in
[EviNAM](../models/evinam.md). The task applies `softplus` to each term and to the intercept of the
parameters that must be positive, and gives the aleatoric and epistemic uncertainties:

```pycon
>>> import torch
>>> from xainam.models import NAM
>>> from xainam.tasks import EvidentialRegression
>>> model = NAM(schema=Schema.numeric(4), task=EvidentialRegression(), hidden_sizes=(8,)).eval()
>>> outputs = model(torch.zeros(5, 4)).outputs  # (gamma, nu, alpha, beta)
>>> model.task.loss(outputs, torch.zeros(5, 1)).shape
torch.Size([5])
>>> uncertainty = model.task.uncertainty(outputs)
>>> uncertainty["aleatoric"].shape, uncertainty["epistemic"].shape
(torch.Size([5, 1]), torch.Size([5, 1]))

```

For a classification with exclusive classes, the outputs are the parameters of a Dirichlet
distribution, and the targets are class indices:

```pycon
>>> import torch
>>> from xainam.data import TableData
>>> from xainam.models import NAM
>>> from xainam.tasks import EvidentialClassification
>>> model = NAM(schema=Schema.numeric(4), task=EvidentialClassification(3), hidden_sizes=(8,)).eval()
>>> features = torch.zeros(5, 4)
>>> data = TableData(model.schema, features)
>>> model.predict(data).shape  # the probabilities
torch.Size([5, 3])
>>> model.task.uncertainty(model.compute_outputs(data))["epistemic"].shape
torch.Size([5, 1])

```

The intercept of the model is `model.intercept`, not `model.bias`, which holds the values before
the activations.

## SplineNAM

`SplineNAM` replaces each subnetwork with a cubic regression spline whose knot positions are learned
([Luber et al., 2023](https://arxiv.org/pdf/2302.09275), where it is called SNAM). A function is a
natural cubic spline, parametrized by its values at the knots, and linear outside of them. It has
far fewer parameters than a subnetwork.

| Argument          | Meaning                                          | Default       |
| ----------------- | ------------------------------------------------ | ------------- |
| `num_knots`       | number of knots of each function                 | `10`          |
| `domain`          | interval over which the knots are first placed   | `(-1.0, 1.0)` |
| `learnable_knots` | train the positions of the knots                 | `True`        |
| `term_dropout`    | probability to drop a whole term during training | `0.0`         |

Train it with `SmoothnessPenalty`, the integral of the squared second derivative of the functions. The
penalty also works on any model with a `SplineShapeModule` block.
`initialize` places the knots at quantiles of the training data.

```pycon
>>> import torch
>>> from xainam.data import TableData
>>> from xainam.models import SplineNAM
>>> from xainam.penalties import SmoothnessPenalty
>>> from xainam.tasks import Regression
>>> model = SplineNAM(schema=Schema.numeric(3), task=Regression(), num_knots=8)
>>> data = torch.rand(100, 3, generator=torch.Generator().manual_seed(0))
>>> model.initialize(TableData(model.schema, data))
>>> output = model(data)
>>> SmoothnessPenalty(weight=1e-4)(model, output.contributions).shape
torch.Size([])

```

The paper also fits the splines with penalized iteratively reweighted least squares, chooses one
smoothing weight per feature and uses tensor-product splines for a spatial interaction. This model
is trained by gradient descent with one weight, and has main effects only.

## GPNAM

`GPNAM` models each shape function with a Gaussian process with an RBF kernel, approximated by
random Fourier features ([Zhang et al., 2024](https://arxiv.org/pdf/2402.12518)). The frequencies
and phases are fixed and shared by the features, so only one linear layer per feature is learned and
the training is convex.

| Argument          | Meaning                                               | Default |
| ----------------- | ----------------------------------------------------- | ------- |
| `num_frequencies` | number of Fourier features per feature                | `100`   |
| `kernel_width`    | width of the RBF kernel, one value or one per feature | `1.0`   |
| `term_dropout`    | probability to drop a whole term during training      | `0.0`   |

For a regression, `xainam.training.fit_ridge` computes the solution in closed form. It regularizes
the weights, not the intercept. It only fits the
active terms and needs finite targets. NaN values of nullable features
are missing values, whose effects are fitted too. It only works on
`GPNAM`:

```pycon
>>> import torch
>>> from xainam.data import TableData
>>> from xainam.models import GPNAM
>>> from xainam.training import fit_ridge
>>> from xainam.tasks import Regression
>>> model = GPNAM(schema=Schema.numeric(3), task=Regression(), num_frequencies=20, kernel_width=0.5)
>>> data = torch.rand(100, 3, generator=torch.Generator().manual_seed(0))
>>> fit_ridge(model, TableData(model.schema, data, data.sum(dim=1, keepdim=True)))
>>> model(data).outputs.shape
torch.Size([100, 1])
>>> model = GPNAM(schema=Schema.numeric(3, nullable=True), task=Regression(), num_frequencies=20)
>>> missing = data < 0.1
>>> incomplete = data.masked_fill(missing, torch.nan)
>>> fit_ridge(model, TableData(model.schema, incomplete, data.sum(dim=1, keepdim=True)))

```

For a classification, train it by gradient descent like the other models. The pairwise GP-NA2M of
the paper is not implemented.

## DNAMite

`DNAMite` discretizes each feature into bins and applies a small network to the embedding of the bin
of a value, averaged with the embeddings of the neighbouring bins with Gaussian weights
([Van Ness et al., 2024](https://arxiv.org/pdf/2411.05923)). It can fit jagged functions, and
`gamma` controls their smoothness. A missing value gets the constant of the
term, like in the other models.

| Argument        | Meaning                                          | Default    |
| --------------- | ------------------------------------------------ | ---------- |
| `num_bins`      | maximum number of bins of each feature           | `32`       |
| `embedding_dim` | size of the embedding of a bin                   | `32`       |
| `hidden_sizes`  | number of units of each hidden layer             | `(32, 32)` |
| `kernel_size`   | number of neighbouring bins used on each side    | `3`        |
| `gamma`         | strength of the smoothing, `0` for none          | `1.0`      |
| `term_dropout`  | probability to drop a whole term during training | `0.0`      |

`initialize` places the bins at quantiles of the training data. Call it before training.

```pycon
>>> import torch
>>> from xainam.data import TableData
>>> from xainam.models import DNAMite
>>> from xainam.tasks import Regression
>>> model = DNAMite(
...     schema=Schema.numeric(3, nullable=True), task=Regression(), num_bins=16, embedding_dim=8
... )
>>> data = torch.rand(100, 3, generator=torch.Generator().manual_seed(0))
>>> data[0, 0] = float("nan")
>>> model.initialize(TableData(model.schema, data))
>>> bool(torch.isfinite(model(data).outputs).all())
True

```

The pairwise interactions, the two-stage training and the feature selection of the paper are not
implemented.

## NATT

`NATT` is the Neural Additive Tabular Transformer Network
([Thielmann et al., 2024](https://openreview.net/forum?id=TdJ7lpzAkD)). Each numerical feature has
its own subnetwork, and all the categorical features form one term, computed by a transformer over
the embeddings of their categories.

A categorical feature is a column of the input with the codes `0`, `1`, ... of its categories. A code
out of range has the embedding of the unknown category. A missing value (NaN) of a nullable
categorical feature gives the categorical term its learned constant.

```pycon
>>> import torch
>>> from xainam.data import Categorical, Numeric, Schema, TableData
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
>>> model.terms
((0,), (2,), (1, 3))
>>> x = torch.tensor([[0.5, 2.0, -0.5, 4.0], [0.1, 0.0, 0.3, 1.0]])
>>> model(x).contributions.shape
torch.Size([2, 3, 1])
>>> model.categorical_importance(TableData(schema, x)).shape
torch.Size([2])

```

`categorical_importance` is the mean attention of the `[cls]` token to each categorical feature. The
term of the categorical features is not decomposed: use a `NAM` on one-hot features if each of them
needs its own effect. The variant with pairwise interactions of the numerical features (NA2TT) is not
implemented.

## HONAM

`HONAM` models interactions of any order ([Kim et al., 2022](https://arxiv.org/pdf/2209.15409)). A
subnetwork maps each feature to a vector, the interaction of distinct features is the elementwise
product of their vectors, and a linear layer per order maps it to the outputs. No feature interacts
with itself.

| Argument        | Meaning                                          | Default        |
| --------------- | ------------------------------------------------ | -------------- |
| `order`         | largest number of features of a term             | `2`            |
| `embedding_dim` | size of the representation of a feature          | `32`           |
| `hidden_sizes`  | number of units of each hidden layer             | `(32, 64, 32)` |
| `activation`    | first hidden layer: `"relu"` or `"exu"`          | `"relu"`       |
| `dropout`       | dropout probability inside the subnetworks       | `0.0`          |
| `term_dropout`  | probability to drop a whole term during training | `0.0`          |

There is one term per subset of at most `order` features, so keep `order` small with many features.

```pycon
>>> import torch
>>> from xainam.models import HONAM
>>> from xainam.tasks import Regression
>>> model = HONAM(
...     schema=Schema.numeric(4), task=Regression(), order=3, embedding_dim=8, hidden_sizes=(16,)
... )
>>> model.num_terms
14
>>> model(torch.zeros(5, 4)).contributions.shape
torch.Size([5, 14, 1])

```

The subnetworks are those of `NAM` (ReLU or ExU, linear output); the ExpDive units of the paper are
not implemented.

## Survival analysis

For right-censored data, the target of a sample is `(time, event)`, where `event` is `1` if the event
happened at `time` and `0` if the sample is censored.

The `Cox` task uses the negative log partial likelihood of the Cox model with the Breslow handling
of ties: a `NAM` with it is a CoxNAM, whose prediction is a log relative hazard.

```pycon
>>> import torch
>>> from xainam.models import NAM
>>> from xainam.tasks import Cox
>>> model = NAM(schema=Schema.numeric(3), task=Cox(), hidden_sizes=(8,))
>>> features = torch.rand(20, 3, generator=torch.Generator().manual_seed(0))
>>> times, events = torch.arange(1.0, 21.0), torch.ones(20)
>>> model.task.loss(model(features).outputs, torch.stack([times, events], dim=1)).shape
torch.Size([20])

```

`TimeNAM` drops the proportional hazards assumption: each term is a function of a feature and of the
time ([TimeNAM](https://arxiv.org/pdf/2211.07814)). `sample_risk_sets` builds its inputs, a case
followed by controls still at risk, with a target that holds the group of each row and whether it is
the case, and the `CoxTime` task compares their risks. The rows of a batch can be in any order, but
each group must be complete, which [`fit`](training.md#batches) guarantees. Its terms depend on two
inputs: `shape_surfaces` and `plot_shape_surfaces` show them.

```pycon
>>> from xainam.data import sample_risk_sets
>>> from xainam.models import TimeNAM
>>> from xainam.tasks import CoxTime
>>> task = CoxTime(num_controls=4)
>>> model = TimeNAM(schema=Schema.numeric(4), task=task, hidden_sizes=(8,))  # 3 features and the time
>>> rows, target = sample_risk_sets(features, times / 20, events, num_controls=4)
>>> rows.shape
torch.Size([100, 4])
>>> model.task.loss(model(rows).outputs, target).shape
torch.Size([100])

```

The `DiscreteTime` task fits the probability of an event before several evaluation times with the
Brier score, weighted by the inverse probability of censoring, as in
[DNAMite](https://arxiv.org/pdf/2411.05923). The model has one output per evaluation time, and
`predict` gives the probabilities. The evaluation times and the censoring distribution are set from
the training targets, by `fit` or by `task.initialize`.

```pycon
>>> from xainam.data import TableData
>>> from xainam.models import DNAMite
>>> from xainam.tasks import DiscreteTime
>>> model = DNAMite(Schema.numeric(3), DiscreteTime(num_eval_times=3), num_bins=8, embedding_dim=4)
>>> data = TableData(model.schema, features, torch.stack([times, events], dim=1))
>>> model.initialize(data)
>>> model.task.eval_times
tensor([ 5.7500, 10.5000, 15.2500])
>>> model.predict(data).shape
torch.Size([20, 3])

```

The estimate of the survival function for a `NAM` trained with `Cox` (the baseline hazard), the
pairwise TimeNA2M and survival metrics such as the concordance index are not implemented.

## ANOVATPNN

`ANOVATPNN` has main effects and pairs that are identifiable by construction
([Park et al., 2025](https://arxiv.org/pdf/2502.15215)). Each basis function of a feature has a zero
mean on reference values of the feature, and a basis function of a pair is the product of two of
them. So the mean of a main effect is zero, the mean of a pair is zero along each of its features,
and no [purification](explain.md) is needed after training.

| Argument        | Meaning                                          | Default |
| --------------- | ------------------------------------------------ | ------- |
| `pairs`         | pairs of features, or `"all"`                    | `"all"` |
| `num_bases`     | number of basis functions of each term           | `30`    |
| `num_reference` | number of reference values of each feature       | `1000`  |
| `term_dropout`  | probability to drop a whole term during training | `0.0`   |

`initialize` sets the reference values to quantiles of the training data. Call it before
training. The paper recommends mapping each feature to its quantiles first, so that outliers do not
give large basis functions.

```pycon
>>> import torch
>>> from xainam.data import TableData
>>> from xainam.models import ANOVATPNN
>>> from xainam.tasks import Regression
>>> model = ANOVATPNN(
...     schema=Schema.numeric(3), task=Regression(), num_bases=10, num_reference=200
... ).eval()
>>> data = torch.rand(200, 3, generator=torch.Generator().manual_seed(0))
>>> model.initialize(TableData(model.schema, data))
>>> bool((model(data).contributions[:, :3].mean(dim=0).abs() < 1e-5).all())
True

```

The interactions of order three or more, the shared-basis variant and the monotonicity constraint of
the paper are not implemented.

## NODEGAM

`NODEGAM` replaces the subnetworks with layers of differentiable oblivious decision trees where each
tree uses one feature ([Chang et al., 2022](https://arxiv.org/pdf/2106.01613)). A tree also reads the
outputs of the trees of the previous layers that use the same feature, and the contribution of a
feature is the part of its trees in the output.

| Argument          | Meaning                                                   | Default |
| ----------------- | --------------------------------------------------------- | ------- |
| `num_layers`      | number of layers                                          | `3`     |
| `num_trees`       | number of trees of each layer                             | `500`   |
| `depth`           | number of splits of each tree                             | `4`     |
| `attention_dim`   | size of the attention between the layers, `None` for none | `None`  |
| `min_temperature` | temperature at which the choice of the features is hard   | `0.01`  |
| `anneal_steps`    | number of training forward passes to reach it             | `4000`  |
| `output_dropout`  | dropout probability of the outputs of the trees           | `0.0`   |
| `last_dropout`    | dropout probability of the weights of the output          | `0.0`   |
| `term_dropout`    | probability to drop a whole term during training          | `0.0`   |

During training, the choice of the feature of a tree is soft and becomes hard: the temperature
decreases with the number of forward passes in training mode. The terms only depend on their own
feature in evaluation mode, and in training mode once the annealing is over, so train for more than
`anneal_steps` steps. `initialize` sets the splits from a batch of training data; call it before
training. It draws random quantiles of the data, with its `generator` argument if it is given. A
missing value of this batch is replaced by an observed value of the same feature, drawn at random.

```pycon
>>> import torch
>>> from xainam.data import TableData
>>> from xainam.models import NODEGAM
>>> from xainam.tasks import Regression
>>> model = NODEGAM(
...     schema=Schema.numeric(3),
...     task=Regression(),
...     num_layers=2,
...     num_trees=16,
...     depth=3,
...     anneal_steps=100,
... )
>>> data = torch.rand(100, 3, generator=torch.Generator().manual_seed(0))
>>> model.initialize(TableData(model.schema, data))
>>> model(data).contributions.shape
torch.Size([100, 3, 1])
>>> model.get_buffer("blocks.0.num_steps").item()
1

```

The pairwise variant (NODE-GA2M), the QHAdam optimizer, the learning rate warmup and the
preprocessing of the paper are not implemented.

## Fitting a model to the data

Some models read the distribution of the data before training: the knots of `SplineNAM`, the bins of
`DNAMite`, the reference values of `ANOVATPNN` and the thresholds of `NODEGAM`. All the models
also scale the features, from their range in the training data. `initialize(data)` does both:
`fit` and `fit_ridge` call it for a model that is not `initialized`, and a training loop of your own
calls it before the first step. It can only be called once: a second call would change the function
of a trained model, so it raises a `RuntimeError`. A fit on other data is a new model.

```pycon
>>> import torch
>>> from xainam.data import TableData
>>> from xainam.models import NAM, SplineNAM
>>> from xainam.tasks import Regression
>>> data = torch.rand(50, 2, generator=torch.Generator().manual_seed(0))
>>> for model in (
...     NAM(schema=Schema.numeric(2), task=Regression()),
...     SplineNAM(schema=Schema.numeric(2), task=Regression()),
... ):
...     model.initialize(TableData(model.schema, data))

```

## Custom models

`AdditiveModel` builds a model from blocks of terms, without subclassing. `FeatureTerms` applies a
[shape module](../refs/shapes.md) to the features of each of its terms, which all have the same
order. The bias, feature dropout, the switching off of terms and the [missing
values](data.md#missing-values) are provided.

```pycon
>>> import torch
>>> from xainam.models import AdditiveModel, FeatureTerms
>>> from xainam.shapes import MLPShapeModule, SplineShapeModule
>>> from xainam.tasks import Regression
>>> model = AdditiveModel(
...     schema=Schema.numeric(3),
...     blocks=[
...         FeatureTerms([(0,), (1,)], SplineShapeModule(2, 1)),
...         FeatureTerms([(0, 2)], MLPShapeModule(1, 2, 1, hidden_sizes=(8,))),
...     ],
...     task=Regression(),
... )
>>> model.terms
((0,), (1,), (0, 2))
>>> model(torch.zeros(5, 3)).contributions.shape
torch.Size([5, 3, 1])

```

All the blocks are given to the constructor, which checks that each one is a `Block` with the
number of outputs of the model, and that no two terms have the same features. The terms cannot
change afterwards: to add pairs to a trained model, build a new one and use `copy_terms`.
`model.pairs` lists its terms of two features. Every model with pairs takes `pairs=`, a list of
pairs or `"all"`.

The tools that take a dataset, such as `feature_importance`, `shape_curves`, `purify` or
`switch_off`, evaluate the model `batch_size` rows at a time (4096 by default), so the memory of
this evaluation does not grow with the number of rows. `model.compute_contributions(data)`
gives the contributions of a whole dataset, and `model.compute_mean_contributions(data)` their
means.

The `state_dict` of a model stores its terms: it only loads into a model built with the same terms,
in the same order, and a task of the same class. In the same way, `NATT` stores the numbers of
categories. The arguments that change the meaning of the weights without changing a shape are stored
too: `geometric_rescaling` of `SPAM`, `hierarchy` and `gamma` of `GrandSlamin`, `gamma` and
`kernel_size` of `DNAMite`, and `num_heads` of `NATT`. State dicts saved before these values were
stored do not load.

For another kind of term, derive a block from `Block`: give it the terms and implement
`forward`, which returns a tensor of shape `(batch_size, len(terms), num_outputs)`.

```pycon
>>> from torch import nn
>>> from xainam.models import Block
>>> from xainam.tasks import Regression
>>> class LinearTerms(Block):
...     def __init__(self, num_features):
...         super().__init__([(i,) for i in range(num_features)])
...         self.weight = nn.Parameter(torch.ones(num_features, 1))
...
...     def forward(self, input):
...         return input.unsqueeze(-1) * self.weight
>>> AdditiveModel(Schema.numeric(2), [LinearTerms(2)], Regression())(torch.tensor([[1.0, 2.0]])).outputs
tensor([[3.]], grad_fn=<AddBackward0>)

```

A model that transforms the contributions of its terms, as `GrandSlamin` (gates) does, overrides
`transform_contributions`, which is applied after the activation of the task. It is the only hook of
the pipeline:
the contributions of `model(x)` are the only public way to get them.

The value added to the sum of the contributions is the `intercept` property, which is `bias` unless
the task constrains it.

## Centering

A term and the intercept are only defined up to a constant. The model does not store any centering:
`model(x).contributions` are the raw values of the terms. Each explanation receives data and shows a
contribution relative to its mean on them, for example `local_contributions` for given rows. So an
explanation never goes stale when a model is trained further.

```pycon
>>> import torch
>>> from xainam.data import TableData
>>> from xainam.explain import local_contributions
>>> from xainam.models import NAM
>>> from xainam.tasks import Regression
>>> model = NAM(schema=Schema.numeric(3), task=Regression()).eval()
>>> data = torch.rand(20, 3, generator=torch.Generator().manual_seed(0))
>>> table = TableData(model.schema, data)
>>> output = local_contributions(model, table, table)
>>> mean = output.contributions.mean(dim=0)
>>> torch.allclose(mean, torch.zeros_like(mean), atol=1e-6)
True

```
