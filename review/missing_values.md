# Dealing with missing features in additive models

Many real datasets have missing values. This document describes the ways a Neural Additive Model
(NAM) and related models can deal with them, with their pros and cons, and compares them at the end.
It is a brainstorm: it presents approaches and compares them, and leaves the implementation for
later.

## 1. The problem

A NAM predicts with

```text
g(E[y | x]) = bias + f_1(x_1) + f_2(x_2) + ... + f_n(x_n)
```

Let `m_j = 1` if `x_j` is missing and `m_j = 0` otherwise. The mask `m` is explicit (an extra
input) or implicit (missing values are encoded as `NaN`). When `m_2 = 1`, `f_2(x_2)` cannot be
computed, so something must take its place.

### 1.1 Why values are missing

| Mechanism                           | Missingness depends on      | Example                                  |
| ----------------------------------- | --------------------------- | ---------------------------------------- |
| MCAR (completely at random)         | nothing                     | a sample is lost in the lab              |
| MAR (at random)                     | observed values only        | a test is ordered more for older people  |
| MNAR (not at random)                | unobserved values or causes | high earners do not report their income  |

In prediction, the practical question is often whether missingness is **informative**: whether `m`
helps to predict `y` once the observed values are known. It cannot be settled from the mechanism
name alone, and MAR cannot be distinguished from MNAR using the observed data only.

Two forms of MNAR are worth separating: the missingness can depend on the unobserved value itself
(**self-masking**), or on the target.

A common pattern in clinical data is **missing assumed normal**: a test is not ordered because the
patient looks well. Data can also record **several reasons** for a missing value: the FICO credit
data set uses three codes (no information, no usable information, report not found).

### 1.2 Questions that change the answer

- **When are values missing?** In training, at prediction time, or both. A method that learns
  something about missing values learns nothing if the training data have none.
- **Will the missingness process stay the same?** A model that uses `m` as a signal can degrade
  when data collection changes (new protocol, new device, or the model itself changing what people
  measure).
- **What should the explanation say?** "What is the effect of the value of `x_2`?" and "what is the
  effect of not knowing `x_2`?" are different questions.

- **Is the goal prediction or description?** To estimate the effect of a variable as if the data
  were complete, the usual advice is multiple imputation and no missing indicators, which can bias
  the effects. To predict on incomplete data, using the missingness often helps
  ([Sperrin et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7371469/) and related work).

### 1.3 What additivity changes

If the true function is additive and `x_2` is missing, the best prediction of a regression with an
identity link, when missingness is not informative, is

```text
E[y | x_observed] = bias + sum over observed j of f_j(x_j) + E[f_2(x_2) | x_observed]
```

The last term is a function of **all the observed features** if they are correlated with `x_2`. So
the best predictor with missing values is in general **not additive**, even when the model of the
complete data is. Every method below that keeps additivity approximates this term, usually by a
constant. It also means that general consistency results for "impute, then predict" (section 2.1),
which assume a very flexible predictor, do not carry over directly to a NAM. With a non-identity
link, the expectation also does not pass through `g`.

Theory makes this precise:

- Even for a **linear** model with Gaussian features, the best predictor with missing values is a
  different linear model for each of the up to `2^n` patterns
  ([Le Morvan et al.](https://proceedings.mlr.press/v108/morvan20a.html)).
- "Impute, then predict" is optimal for almost any deterministic imputation if the predictor is
  universally consistent ([Le Morvan et al.](https://arxiv.org/abs/2106.00311)). The optimal
  function on the imputed data is generally discontinuous, which a smooth additive model cannot fit.
- When missingness is informative, even **perfect imputation** can be worse than keeping the
  missingness, because it erases the signal
  ([McTavish et al.](https://arxiv.org/abs/2412.02646)).

### 1.4 A common formulation

Many approaches can be written by giving each shape function the value **and** the mask:

```text
g(E[y | x]) = bias + f_1(x_1, m_1) + f_2(x_2, m_2) + ... + f_n(x_n, m_n)
```

`m_i` indicates whether feature `i` is present (`m_i = 0`) or missing (`m_i = 1`). When it is
missing, `x_i` has no value, so `f_i(x_i, 1)` cannot depend on it. A main effect is then a curve for
the observed values and one number for "missing":

```text
f_i(x_i, m_i) = (1 - m_i) * h_i(x_i) + m_i * c_i
```

The approaches differ in how `c_i` is obtained:

| Approach                            | `c_i`                                   | How it is obtained                |
| ----------------------------------- | --------------------------------------- | --------------------------------- |
| Ignore the term                     | `0` (meaningful if `h_i` is centered)   | fixed                             |
| Marginalize the shape function      | `E[h_i(x_i)]`                           | computed from the observed values |
| Constant imputation with `v_i`      | `h_i(v_i)`                              | follows from the choice of `v_i`  |
| Sentinel value `s_i`                | `h_i(s_i)`                              | learned through `h_i`             |
| Learned contribution or missing bin | a free parameter                        | learned                           |
| Missing indicator                   | `h_i(v_i)` plus the indicator effect    | learned                           |
| Learned embedding `e_i`             | the output of the subnetwork at `e_i`   | learned                           |

**Several reasons of missingness.** The mask does not have to be binary. With
`m_i` in `{0, 1, ..., K}`, where `0` means observed, a term has one value `c_i(k)` per reason `k`.

- With imputation and sentinels, the same function produces the curve and `c_i`, so they constrain
  each other. With a learned contribution they are separate.
- `f_i(x_i, m_i)` is the contribution of feature `i`, whether it is observed or not. Centering it
  over all the samples, missing ones included, gives it a common reference.

#### A more general formulation: the full mask

Each shape function can receive the mask of **all** the features, `m = (m_1, ..., m_n)`:

```text
g(E[y | x]) = bias + f_1(x_1, m) + f_2(x_2, m) + ... + f_n(x_n, m)
```

`f_i` can use the whole mask, part of it, or only `m_i`, which gives back the formulation above. It
still receives no value but `x_i`, and `f_i(x_i, m)` cannot depend on `x_i` when `m_i = 1`:

```text
f_i(x_i, m) = (1 - m_i) * h_i(x_i, m) + m_i * c_i(m)
```

So both the curve of an observed feature and the value of a missing one can change with what else is
missing. This covers two more approaches:

| Approach                 | Shape function                                                       |
| ------------------------ | -------------------------------------------------------------------- |
| Missingness interactions | `f_3(x_3, m) = h_3(x_3) + m_2 * d_32(x_3)` when `x_3` is observed    |
| Pattern submodels        | `f_i(x_i, m)`, one function per pattern, or shared parts plus deltas |

McTavish et al. show that for a step-function GAM applied after an affine imputation, there is a
model with missingness interactions, and no imputation, that gives the same expected score. So
terms that depend on the mask can express what some imputation pipelines do.

- **Pros:** one formulation for more approaches; a term can adapt when correlated features are
  missing, which gets closer to the `E[f_2(x_2) | x_observed]` of section 1.3 when `x_2` is missing
  and `x_3` is observed.
- **Cons:** there are up to `2^n` masks, so the dependence on `m` has to be restricted (only a few
  other features, a sum of one correction per missing feature, or sharing between patterns). The
  contribution of `x_i` depends on which other features are missing, so there is one curve per
  pattern to read.
- **Attribution:** `d_32(x_3)` is caused by the missing `x_2` but is counted in the term of `x_3`.
  The split between the term of `x_2` and the corrections of the other terms is not unique, and
  needs a convention.

**What it does not cover.** Some approaches need the **values** of other features:

| Approach                                             | What is needed                            |
| ---------------------------------------------------- | ----------------------------------------- |
| Model-based or multiple imputation, joint imputation | the other features, when `x_i` is missing |
| Conditional marginalization                          | the other features, when `x_i` is missing |
| Pair terms of the model                              | `f_ij(x_i, x_j, m)`                       |

Pair terms keep the model a GAM with interactions. With the first two rows, the term of feature `i`
no longer depends only on the value of feature `i`.

### 1.5 Our setting

- Values can be missing in training and at prediction time.
- The missingness process is the same in both, so informative missingness can be used.
- The explanation gives the contribution of `x_2` to the decision, also when `x_2` is missing.

## 2. Approaches

The approaches are grouped by what replaces the missing term: a value of the input (2.1 to 2.3),
something in the additive sum (2.4 to 2.7), or a different model (2.8 to 2.10).

### 2.0 Baseline: drop rows or features

Remove the rows with a missing value (complete-case analysis), or the features that are often
missing.

- **Pros:** trivial; the shape functions are fitted on real values only.
- **Cons:** loses data, quickly when there are many features; can bias the model unless the data
  are MCAR; dropping rows does not help at prediction time.

**Weighting variants.** For description rather than prediction, the complete rows can be weighted
by the inverse of their probability of being complete (inverse probability weighting), possibly
combined with an outcome model (doubly robust estimators). This reduces the bias under MAR, but does
not help to predict an incomplete example.

### 2.1 Constant imputation

Replace the missing value with a constant: mean, median, mode, zero, or a value outside the observed
range (a sentinel such as `-1` for a non-negative feature). The contribution is then `f_2(c_2)`.

- **Pros:** trivial; works with any model; the model stays additive in the inputs it receives.
  With a flexible predictor and enough data, constant imputation can be consistent for prediction
  ([Josse et al.](https://arxiv.org/abs/1902.06931)). Simple zero imputation is a strong baseline
  for tabular networks (Van Ness and Udell, "In defense of zero imputation for tabular deep
  learning").
- **Cons:** with the mean or median, missing and observed samples share one point of `f_2`, so the
  curve can show a spike or a dip that is an artifact. In the MIMIC-II study of the
  [NAM paper](https://arxiv.org/abs/2004.13912), a drop of the risk at the mean of `PFratio` comes
  from imputing the values of patients for whom it was not measured. The effect of missingness and
  the effect of the value `c_2` cannot be separated.
- **Sentinel variant:** replace the missing value with a value that no observed sample takes, so
  that the two populations stay apart and `f_2(sentinel)` can be read as the effect of missingness
  ([Chen et al., CHIL 2023](https://proceedings.mlr.press/v209/chen23a.html)). It is less simple
  than it looks, see below.

#### Choosing a sentinel

**There is no universal value.** `-1` is outside the range of a count or an age, but it is an
ordinary temperature variation or account balance. Each feature has its own range, unit and
distribution, so the sentinel is a choice per feature.

| Way to choose it                                | Advantage               | Problem                                           |
| ----------------------------------------------- | ----------------------- | ------------------------------------------------- |
| By hand, from domain knowledge (`-1` for a count) | meaningful and safe   | does not scale to many features                   |
| From the data: `min - delta * (max - min)`      | automatic               | depends on outliers, and adds `delta` to choose   |
| Scale the features first, then one common value | one value for all       | the scaling must ignore missing values            |
| A very large value (`-1000`)                    | outside almost any data | hard to train a network, unreadable plots         |
| A learned value `c_2`                           | nothing to choose       | may land inside the range and mix the populations |

**The distance to the data matters.** For a smooth shape function:

- if the sentinel is close to the observed range, `f_2` has to change over a short interval, and
  the value of `f_2(sentinel)` leaks into the curve of the smallest observed values;
- if it is far, the inputs have a large magnitude, which can slow down or destabilize training, and
  most of the input range of `f_2` holds no data.

The best distance can differ between features, and with the kind of shape function. Binned and
tree-based shape functions are much less sensitive: any value beyond the range gets its own bin or
split.

**Other difficulties:**

- **Values outside the training range.** A range computed on the training data does not bound
  future data: an observed value can reach the sentinel and be read as missing.
- **Skewed features and outliers.** One extreme value stretches the range, so the sentinel is far
  from most of the data. A transformation of the feature (such as a logarithm) may not be defined
  at the sentinel.
- **Statistics of the data.** The sentinel is a point mass. Scaling, quantiles, bins or knots
  computed after the replacement are distorted by it, more so when missingness is frequent.
- **Constraints on the shape.** Smoothness penalties act across the gap, and a monotonic `f_2`
  forces the contribution of "missing" to one end of the curve, which may be wrong.
- **Features never missing in training.** `f_2(sentinel)` is then an extrapolation, with no meaning.
- **Plots.** The curve between the sentinel and the smallest observed value means nothing. The
  missing value is better shown as a separate point.
- **Categorical features** do not need a sentinel: "missing" is one more category.

A separate bin or a learned contribution (sections 2.5 and 3) keeps "missing" apart without any
value to choose. The advantage of a sentinel is that it changes only the data, and works with any
model.

### 2.2 Model-based (single) imputation

Predict the missing value from the other features: k-nearest neighbours, regression, MICE,
MissForest, or a neural imputer (autoencoder, GAN, ...).

- **Pros:** uses correlations between features; the imputed values are plausible; better when a
  downstream analysis needs completed data.
- **Cons:** the pipeline is no longer additive: `f_2(impute(x_observed))` depends on other features
  through a model that the shape plots do not show. The curve mixes real and imputed values. A
  deterministic imputer hides the uncertainty. It costs more to train, store and monitor. Better
  imputation does not necessarily give better predictions, in particular with a flexible predictor
  or with missingness indicators
  ([Le Morvan and Varoquaux](https://arxiv.org/abs/2407.19804)). If missingness is informative, the
  information is lost unless the indicators are kept.

### 2.3 Multiple imputation

Draw several plausible values from `p(x_missing | x_observed)`, predict with each, and average the
predictions (or the contributions).

- **Pros:** approximates the expectation of section 1.3; gives a spread that reflects the
  uncertainty due to missing values. It is the standard tool for statistical inference under MAR.
- **Cons:** needs a generative model of the features; slower at training and prediction; the
  explanation of an example becomes a distribution; usually assumes MAR.

**With spline GAMs.** The imputation model should allow for the nonlinear effects, or the curves
shrink towards linearity (substantive-model-compatible imputation). The knots must be the same
across imputed data sets to average the curves, and the usual rules to combine tests do not apply to
smooth terms ([Bolt et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9123297/)). A fully Bayesian
joint model of the outcome and the missing features is an alternative
([JointAI](https://www.jstatsoft.org/article/view/v100i20/4214)).

### 2.4 Ignore the missing term

```text
prediction = bias + f_1(x_1) + f_3(x_3) + ... + f_n(x_n)
```

Set the contribution of a missing feature to zero.

- **Pros:** no imputation and no new parameter; works at prediction time on a model trained on
  complete data; the explanation is clear ("this feature contributed nothing"); it also lets a user
  withdraw a feature on purpose.
- **Cons:** "zero" only means "average" if `f_2` is **centered** (its mean over the training data is
  zero). A shape function is otherwise defined up to a constant, so zero is arbitrary and biases
  the prediction. Even centered, it is `E[f_2(x_2)]`, not `E[f_2(x_2) | x_observed]`: with
  correlated features the information about `x_2` is not recovered. It cannot use informative
  missingness. If values are also missing in training, the other shape functions and the bias can
  absorb part of the effect, and centering must be computed on the observed values.
- **Variants:** centering after training makes the omission equal to the average effect.
  **Feature dropout** during training (dropping whole terms) may make the remaining terms more
  robust to an omission. Note that the usual rescaling of dropout must not be applied to the terms
  at prediction time.

### 2.5 Learn a contribution for "missing"

```text
prediction = bias + f_1(x_1) + f_2(MISSING) + ... + f_n(x_n)
```

`f_2(MISSING)` is a learned value: one parameter per term and output, a dedicated missing bin
([DNAMite](https://arxiv.org/abs/2503.07642)), a missing bin in tree-based models (Explainable
Boosting Machines), or a learned embedding given to the subnetwork.

- **Pros:** uses informative missingness; does not distort the curve of the observed values; cheap
  (one value per term and output); easy to read next to the shape plot.
- **Cons:** learns nothing for a feature that is never missing in training: the value stays at its
  initialization, which needs a sensible default (such as the mean contribution). Noisy when a
  feature is rarely missing (shrinkage helps). One constant per feature cannot express that the
  meaning of a missing value depends on other features. It inherits the sensitivity to changes of
  the missingness process. A large learned value is an association, not an effect.

**Routing variants from trees.** Instead of a separate value, "missing" can be grouped with the
low or the high end of the feature, or with the side that fits the data best at each split (Missing
Incorporated in Attributes, and the `missing` options of Explainable Boosting Machines). Then
`c_i` is shared with a part of the curve. A separate bin is easier to read, but can overfit when
missing values are rare.

### 2.6 Missing indicator method

Impute a constant **and** give `m_j` to the model as an extra feature, with its own term:

```text
prediction = bias + f_1(x_1) + f_2(c_2) + h_2(m_2) + ... + f_n(x_n)
```

For a main effect, `f_2(c_2) + h_2(1)` is one constant, so this predicts like 2.5. The differences
are in training and in the explanation. The indicator method needs no change of the model, and
`m_j` can take part in interactions. See
[Van Ness et al., KDD 2023](https://arxiv.org/abs/2211.09259).

- **Pros:** works with any model; uses informative missingness; theory for linear models says that
  uninformative indicators do not hurt asymptotically.
- **Cons:** up to twice as many terms; the effect of missingness is split between `f_2(c_2)` and
  `h_2`; uninformative indicators add variance in high dimensions with few samples.
- **Selective variant:** keep only the indicators of the features whose missingness is associated
  with the target. Fewer terms, at the price of a selection step on the training data.

**When indicators hurt.** If missingness depends on the target and values are complete at
prediction time, a model trained with indicators can be worse than one without
([Sisk et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10515473/)). Indicators also bias the
estimated effects, even under MCAR. The selective variant tests the association of each indicator
with the target, with a false discovery rate threshold.

### 2.7 Missingness interactions

The meaning of "missing" often depends on another feature: a test that was not ordered for a young
patient differs from one that was not ordered for an old patient. Add pair terms of the form
`m_2 * f_{2,3}(x_3)`: a correction of the effect of `x_3` when `x_2` is missing.
[M-GAM](https://arxiv.org/abs/2412.02646) does this for sparse additive models with step functions,
with an L0 penalty that keeps only the useful terms, and can encode several reasons of missingness.

- **Pros:** can approximate the `E[f_2(x_2) | x_observed]` of section 1.3 while staying a GAM with
  pairs; every correction can be plotted.
- **Cons:** the number of candidate terms grows as the square of the number of features, so it needs
  selection or sparsity; rare combinations are poorly estimated; more terms to read.

**Pair terms of the model itself.** If the model has `f_{23}(x_2, x_3)` and only `x_2` is missing,
the options are: drop the term (2.4), learn a constant (2.5), learn a one-dimensional function of
`x_3` for this case (as above), or average the pair over plausible values of `x_2`. The first two
discard the observed `x_3` from this term.

### 2.8 Marginalize the shape function

Replace the missing term by its expectation:

```text
E[f_2(x_2)]                  (empirical average over the training values: a constant)
E[f_2(x_2) | x_observed]     (needs a model of x_2 given the other features)
```

This applies to a trained model, without changing it. The unconditional version equals 2.4 on
centered functions. It differs from mean imputation, because `E[f_2(x_2)]` is not `f_2(E[x_2])` when
`f_2` is not linear.

- **Pros:** principled when missingness is not informative; no retraining; the unconditional
  version is as cheap as a constant.
- **Cons:** the conditional version needs a second model and is not additive; neither uses
  informative missingness.

The constant version is the best prediction only if `x_2` is independent of the other features and
missingness is completely at random. The conditional version can use flexible density models that
handle any subset of observed features, such as
[ACFlow](https://proceedings.mlr.press/v119/li20a.html), at the price of transparency and speed.

### 2.9 One model per missingness pattern

Fit a submodel on the observed features for each pattern of missing features
([pattern submodels](https://arxiv.org/abs/1704.08192)).
[Sharing pattern submodels](https://arxiv.org/abs/2206.11161) share the parameters between patterns
and only store the differences.

- **Pros:** no imputation and few assumptions on the mechanism; each submodel is additive and uses
  the observed features in the best way for its pattern.
- **Cons:** up to `2^n` patterns; rare patterns have little data; an unseen pattern has no model;
  several sets of shape functions to explain. Sharing reduces these problems, but does not remove
  them.

### 2.10 Change the architecture or the objective

- **Joint imputation and prediction.** Learn the imputer with the predictor, or build the mask into
  the network, as [NeuMiss](https://arxiv.org/abs/2007.01627) does. This can be accurate
  ([Le Morvan et al.](https://arxiv.org/abs/2106.00311)), but the interactions it creates between
  features break the additive explanation.
- **Masking augmentation.** Hide observed values at random during training, so that the rules of 2.4
  or 2.5 are trained for this case. It helps at prediction time even without missing training data,
  but the patterns it simulates may differ from the real ones.
- **Avoid needing the missing values.** Penalize a model for relying on features that are missing
  ([missingness-avoiding models](https://arxiv.org/abs/2505.03393), proposed for trees). The model
  prefers substitutes that are observed, possibly at some cost in accuracy. MINTY applies the idea
  to sparse rule models, where an observed variable can stand in for a missing one.
- **Tabular foundation models.** Models such as TabPFN accept missing values directly, and
  GAMformer produces additive shape functions from a data set in one forward pass. How they treat
  missing values is learned in pretraining, and is harder to audit.

## 3. Representing a missing value

Section 2 is about how the model deals with a missing value. A related choice is what the model
receives in place of `x_2`. Most of these ideas come from tabular and time series deep learning, not
from additive models, but each `f_j` can have its own input representation.

| Representation          | What `f_2` receives when `x_2` is missing    | Examples                                  |
| ----------------------- | -------------------------------------------- | ----------------------------------------- |
| Special value           | a constant in the input space                | sections 2.1 and 2.2                      |
| Separate bin            | the index of a "missing" bin                 | Explainable Boosting Machines, DNAMite    |
| Value and mask          | `(c_2, m_2)`                                 | Non-Parametric Transformers, GRU-D        |
| Learned embedding       | a learned vector for "missing"               | SAINT, MaskTab                            |
| Distribution            | possible values of `x_2` and their weights   | Śmieja et al.                             |
| Nothing                 | `f_2` is not evaluated                       | NAIM (attention), SeFT (set of values)    |

- **Special value.** The simplest, but "missing" has to share the input space of the values.
- **Separate bin.** Keeps "missing" apart from every value. It needs binned shape functions.
- **Value and mask.** `f_2` tells the two cases apart, and the input stays a small vector.
- **Learned embedding.** More general than a special value. For a main effect, a vector gives no
  output that a single learned contribution cannot give. It can matter in a pair term, where it
  interacts with the other feature.
- **Distribution.** Keeps the uncertainty: the first layer averages its activations over the
  possible values. The distribution has to be estimated.
- **Nothing.** No representation to choose, with the limits of section 2.4.

**Numerical features as vectors.**
[Piecewise linear encoding](https://arxiv.org/abs/2203.05556) turns a number into a vector over
bins. Adding a "missing" component to it is a possible extension that we suggest here: the paper was
not checked for how it treats missing values.

## 4. Explaining and auditing missingness

Additive models make problems with missing data visible. These ideas apply to several approaches.

- **Spike detection.** A sharp spike or dip exactly at the mean or median of a curve suggests
  harmful imputation ([Chen et al.](https://proceedings.mlr.press/v209/chen23a.html)).
- **A visual test of MCAR.** With a separate bin or a sentinel, and curves centered over all the
  samples, the value of "missing" should be close to zero under MCAR. A significant difference shows
  which missingness changes the risk (Chen et al.).
- **Predict the missingness.** An additive model of `m_i` from the other features shows what drives
  it.
- **Stratified importance.** Report the importance over all rows, over observed values only, and of
  "missing" alone. In a MIMIC-III mortality model, respiratory rate is first when missing values are
  included, and fourth on observed values, because sick patients are monitored more
  ([dnamite](https://arxiv.org/abs/2503.07642)).
- **Edit the curves.** An expert can correct an artifact, such as a "missing assumed normal" dip,
  without retraining.
- **Uncertainty.** Credible intervals show where a curve, or the value of "missing", rests on few
  samples. Conformal prediction with one calibration set per missingness pattern keeps the coverage
  closer to its target when the missingness changes.
- **Correlated features.** Missing values and indicators can add to concurvity: different models
  with the same accuracy then give different curves.
- **Missingness shift.** A model that uses `m` can fail when the way data are collected changes,
  including because of the model itself. Our setting assumes it does not.

## 5. Open questions

- Should a pair with one missing feature keep the effect of the observed one?
- How should plots and importances show missing values?
- Is a learned vector better than a learned contribution once there are pair terms?
- With several reasons of missingness, should rare reasons be grouped or regularized together?
- Categorical features: "missing" can simply be one more category. Is a different treatment needed?

## 6. Comparison

"Informative" means that the method can use informative missingness. "Test only" means that it can
handle values that are missing only at prediction time, without training data with missing values.

| Approach                     | Informative        | Test only    | Stays additive   | Cost     | Main risk                              |
| ---------------------------- | ------------------ | ------------ | ---------------- | -------- | -------------------------------------- |
| Drop rows or features        | no                 | no           | yes              | very low | lost data, bias                        |
| Mean or median imputation    | hardly             | yes          | yes              | very low | artifacts in the shape functions       |
| Sentinel imputation          | yes                | no           | yes              | low      | a value to choose per feature          |
| Model-based imputation       | no (without masks) | yes          | no               | high     | hidden dependencies                    |
| Multiple imputation          | no (without masks) | yes          | no               | high     | cost, MAR assumption                   |
| Ignore the term              | no                 | yes          | yes              | very low | bias if the terms are not centered     |
| Learned contribution         | yes                | no           | yes              | low      | rare or never missing features         |
| Missing indicators           | yes                | no           | yes              | low      | more terms, variance                   |
| Missingness interactions     | yes                | no           | yes, with pairs  | medium   | many candidate terms                   |
| Marginalization              | no                 | yes          | constant version | low/high | ignores informative missingness        |
| Pattern submodels            | yes                | no (1)       | per pattern      | high     | rare and unseen patterns               |
| Joint imputation, prediction | yes (with masks)   | no           | no               | high     | loses the explanation                  |

(1) A submodel for a pattern can be trained on complete data by hiding features (the reduced model),
but it then cannot use informative missingness.

### 6.1 Which one to use

These are starting points to check on validation data, not rules.

| Situation                                        | Start with                                                   |
| ------------------------------------------------ | ------------------------------------------------------------ |
| Missing only at prediction time                  | ignore the centered term (or marginalize it)                 |
| Missing in training, stable process              | learned contribution, or missing bin                         |
| Missingness process likely to change             | a method that does not use it: marginalization or imputation |
| The meaning of "missing" depends on other values | missingness interactions                                     |
| Missing features strongly correlated with others | interactions, or imputation if additivity is not essential   |
| Very high missing rate for a few features        | indicators or learned values, and compare with dropping them |

### 6.2 Fit with our setting

| Approach                  | Contribution of a missing `x_2`                                     |
| ------------------------- | ------------------------------------------------------------------- |
| Learned contribution      | yes: the learned value `f_2(MISSING)`                               |
| Missing indicators        | yes, if `f_2(c_2)` and `h_2(1)` are reported as one value           |
| Sentinel imputation       | yes: `f_2(sentinel)`                                                |
| Mean or median imputation | unclear: mixes the effects of "missing" and of the value `c_2`      |
| Ignore or marginalize     | fixed in advance, and does not use the missingness                  |
| Model-based imputation    | driven by the other features                                        |
| Missingness interactions  | partly: some of the effect is shared with pair terms                |
| Pattern submodels         | none for a feature that the submodel does not have                  |
| Joint imputation          | none per feature                                                    |

### 6.3 What the evidence says

- Constant or zero imputation, with indicators, is a strong baseline for tabular networks, often as
  good as deep imputation ([Van Ness and Udell](https://openreview.net/pdf?id=H0gENXL7F2)).
- On large health databases, handling missing values inside trees matched multiple imputation at a
  much lower cost, and indicators mattered when imputing
  ([benchmark](https://pmc.ncbi.nlm.nih.gov/articles/PMC9012100/)). Features were weakly
  correlated there, which limits what an imputer can recover.
- M-GAM is reported to be as accurate as impute-then-predict, with sparser models.
- No benchmark compares spline GAMs, tree-based GAMs, neural additive models and missingness
  interactions under the same missingness mechanisms and shifts.

### 6.4 How to evaluate

- Compare with a constant-imputation baseline.
- Report results per missingness pattern or per number of missing features, not only on average.
- With simulated missingness, try MCAR, MAR and MNAR: the ranking of the methods can differ.
- Evaluate with the missingness of the training data **and** with a different one.
- Report separately the importance of the observed values and of missingness: a feature can rank
  high only because of when it is measured.

## References

Check each method against its paper before implementing it. The summaries above are partly based on
[`knowledge/nam_tabular_review.md`](../knowledge/nam_tabular_review.md) and
[`knowledge/nam_missing_data.md`](../knowledge/nam_missing_data.md), two secondary sources.

- Agarwal et al. [Neural Additive Models](https://arxiv.org/abs/2004.13912). 2021.
- Chen et al. [Missing values and imputation in healthcare data: can interpretable machine learning
  help?](https://proceedings.mlr.press/v209/chen23a.html) CHIL 2023.
- Fletcher Mercaldo and Blume. [Missing data and prediction](https://arxiv.org/abs/1704.08192).
- Josse et al. [On the consistency of supervised learning with missing
  values](https://arxiv.org/abs/1902.06931).
- Le Morvan et al. [NeuMiss networks](https://arxiv.org/abs/2007.01627). NeurIPS 2020.
- Le Morvan et al. [What's a good imputation to predict with missing
  values?](https://arxiv.org/abs/2106.00311) NeurIPS 2021.
- Le Morvan and Varoquaux. [Imputation for prediction: beware of diminishing
  returns](https://arxiv.org/abs/2407.19804).
- McTavish et al. [Interpretable generalized additive models for datasets with missing
  values](https://arxiv.org/abs/2412.02646). NeurIPS 2024.
- [Prediction models that learn to avoid missing values](https://arxiv.org/abs/2505.03393). 2025.
- Stempfle et al. [Sharing pattern submodels for prediction with missing
  values](https://arxiv.org/abs/2206.11161). AAAI 2023.
- Van Ness et al. [The missing indicator method: from low to high
  dimensions](https://arxiv.org/abs/2211.09259). KDD 2023.
- Che et al. [Recurrent neural networks for multivariate time series with missing
  values](https://arxiv.org/abs/1606.01865) (GRU-D).
- Gorishniy et al. [On embeddings for numerical features in tabular deep
  learning](https://arxiv.org/abs/2203.05556). NeurIPS 2022.
- Horn et al. [Set functions for time series](https://arxiv.org/abs/1909.12064) (SeFT).
- InterpretML. [Explainable Boosting Machine
  documentation](https://interpret.ml/docs/python/api/ExplainableBoostingRegressor.html).
- Kossen et al. [Self-attention between datapoints](https://arxiv.org/abs/2106.02584)
  (Non-Parametric Transformers).
- [MaskTab](https://arxiv.org/abs/2605.11408).
- [Not another imputation method](https://arxiv.org/abs/2407.11540) (NAIM).
- Śmieja et al. [Processing of missing data by neural
  networks](https://arxiv.org/abs/1805.07405).
- Somepalli et al. [SAINT](https://arxiv.org/abs/2106.01342).
- Van Ness and Udell. [dnamite: a Python package for neural additive
  models](https://arxiv.org/abs/2503.07642).
- M-GAM code: [jdonnelly36/M-GAM](https://github.com/jdonnelly36/m-gam).
- Bolt et al. [Inference following multiple imputation for generalized additive
  models](https://pmc.ncbi.nlm.nih.gov/articles/PMC9123297/).
- Erler et al. [JointAI](https://www.jstatsoft.org/article/view/v100i20/4214).
- Le Morvan et al. [Linear predictor on linearly-generated data with missing
  values](https://proceedings.mlr.press/v108/morvan20a.html). AISTATS 2020.
- Li et al. [ACFlow](https://proceedings.mlr.press/v119/li20a.html). ICML 2020.
- Perez-Lebel et al. [Benchmarking missing-values approaches for predictive models on health
  databases](https://pmc.ncbi.nlm.nih.gov/articles/PMC9012100/).
- Sisk et al. [Imputation and missing indicators for handling missing data in clinical prediction
  models](https://pmc.ncbi.nlm.nih.gov/articles/PMC10515473/).
- Sperrin et al. [Informative missingness in electronic health record
  systems](https://pmc.ncbi.nlm.nih.gov/articles/PMC7371469/).
- Van Ness and Udell. [In defense of zero imputation for tabular deep
  learning](https://openreview.net/pdf?id=H0gENXL7F2).
