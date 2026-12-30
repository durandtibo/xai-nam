# Representing features with numerical values and special values

> **Work in progress.** This document is a draft brainstorm and no decision is final. Do not use it to
> make decisions yet. The recommendations and the proposed direction can still change.

This document explores how to represent a feature that holds both continuous values and a few
special codes that have their own meaning. It states what an additive model can express for such a
feature, reviews what different fields do, and proposes a direction. The implementation is left for
later.

## 1. The problem

A numerical feature can also hold special codes, each with its own meaning. The number of codes, their
values and their meanings differ from one feature and one data set to another. In general, a feature
takes a value in

```text
a numerical domain D (an interval, or the whole real line)
or one of K >= 1 special codes s_1, ..., s_K, possibly including NaN
```

For example, `D = [0, 10]` with the codes `-9`, `-8` and `-7`. This document uses that example, but
nothing below depends on these values or on `K = 3`.

The number of a code is only a label: `-9` is not "smaller" than the values of `D`, nor closer to
`-8` than to `7`. The column really holds two variables:

```text
state z in {observed, s_1, ..., s_K}    categorical, always known
value v in D                            numerical, defined only when z = observed
```

For an additive model, the natural shape function of such a feature is

```text
f(x) = h(v)    if z = observed    (a curve)
       c_k     if z = s_k         (one number per code and output)
```

Every approach below is a way to get this function, or an approximation of it. A feature without
code (`K = 0`) is an ordinary numerical feature, and a categorical feature is the case where `D` is
empty.

### 1.1 Not all codes mean the same

| Kind of code        | Example                          | Meaning                             |
| ------------------- | -------------------------------- | ----------------------------------- |
| Missing, one reason | `-9`: no record                  | the value is unknown, and why       |
| Not applicable      | age of the last loan, no loan    | there is no value                   |
| Never happened      | time since an event, no event    | close to an infinitely large value  |
| Censored or clipped | `-1`: below the detection limit  | the value is in a known interval    |
| Exact special point | `0` income among positive values | a real value with its own behaviour |

The kind matters. A "never" code has a place in the order (beyond the largest value), so tying it to
the end of the curve can be reasonable. A "no record" code has none. A point such as `0` income
belongs to the curve **and** may need a jump.

### 1.2 What a good representation should do

1. No order or distance between a code and a number is implied.
2. The curve over `[0, 10]` is not distorted by the codes.
3. Each code has its own contribution, which can be read and plotted.
4. The feature stays **one** feature: one importance, one plot.
5. Data statistics (scaling, bins, knots) use the observed values only.
6. Constraints (monotonicity, smoothness) apply to the curve, not to the codes.
7. A code that is rare or absent in training has a defined behaviour.

## 2. What additivity implies

The domain of the feature is a disjoint union of `D` and the codes. A function on a disjoint union
is one independent function per part, so **a curve on `D` plus one number per code is the most
general main effect**. No encoding can express more. The approaches differ only in:

- what the curve and the codes **share** (parameters, smoothness, scaling);
- how the parameters are **estimated** (penalties, shrinkage, constraints);
- whether the result stays **one term** that can be read.

### 2.1 Centering and reading the effect

Let `p_0` be the share of observed values and `p_k` the share of code `s_k`. As any shape function,
`f` is centered over all the samples. It then splits into two questions:

```text
m = E[h(v) | observed]

which state?          m - E[f] for an observed value, c_k - E[f] for code s_k
where in the range?   h(v) - m, only for an observed value
```

The two parts are orthogonal, so the variance of the contribution is their sum:

```text
Var(f) = p_0 (m - E[f])^2 + sum_k p_k (c_k - E[f])^2   (between the states)
       + p_0 Var(h(v) | observed)                      (within the observed values)
```

An importance can therefore say whether a feature matters because of its value or because of the
code. This is the "qualitative" and "quantitative" split used in epidemiology (section 3.2).

### 2.2 Constraints

Monotonicity and smoothness are statements about an order, which exists on `D` only. By default the
codes are free. A code with a known place in the order (a "never" code) can add an inequality, such
as `c_k >= h(max D)` for an increasing effect.

### 2.3 Rare codes

`c_k` is estimated from the samples of code `s_k` only. A penalty `lambda (c_k - mu)^2` towards a
common value `mu` shrinks it: with a squared loss and `n_k` samples, the estimate is the weighted
average of the unpenalized one (weight `n_k`) and of `mu` (weight `lambda`). A code absent from the
training data then gets `mu`.

### 2.4 Pair terms

Interactions are where the problem becomes hard. For two such features with `K_1` and `K_2` codes,
the full pair term is:

| Feature 1 | Feature 2 | Part of the term               |
| --------- | --------- | ------------------------------ |
| observed  | observed  | one surface                    |
| observed  | code      | `K_2` curves over feature 1    |
| code      | observed  | `K_1` curves over feature 2    |
| code      | code      | `K_1 K_2` numbers              |

Many parts have little or no data, so a pair needs sharing, shrinkage or selection.

## 3. State of the art

Several fields met this problem under different names.

### 3.1 Credit scoring: separate bins

Scorecards bin each variable and give the codes their own bins. In
[OptBinning](https://gnpalencia.org/optbinning/binning_binary.html) (optimal binning by
mathematical programming, [Navas-Palencia](https://arxiv.org/abs/2001.08025)), the `special_codes`
argument takes a list, grouped into one bin, or a dictionary with a bin per key, which can merge
some codes. Missing values have a separate bin. When transforming the data, a special bin maps to
zero by default, to its empirical weight of evidence, or to a given number.

- **Takeaway:** codes are declared, can be grouped by the user, and stay out of the numerical bins.

### 3.2 Statistics: indicator plus function

- **Spike at zero.** For a variable with many zeros and a continuous positive part (alcohol
  consumption), fractional polynomials are extended with a binary indicator, and the
  transformations apply to the positive part only. A two-step procedure then tests whether the
  indicator, the continuous function, or both are needed
  ([Sauerbrei et al.](https://arxiv.org/abs/1907.00786), section 4.3). The authors list the
  comparison with spline approaches as an open issue.
- **Limit of detection.** For a covariate censored below a limit, the missing indicator model is
  `b_0 + b_1 x (1 - d) + b_2 u + b_3 d`, where `d` flags a censored value and `u` is another
  covariate. In the simulations of
  [Chiou et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6812630/) it had among the smallest bias
  for logistic regression. Their theory covers linear regression only, and they note that it could
  be biased with other links.
- **Spline GAMs.** In `mgcv`, a numeric `by` variable multiplies a smooth, so
  `s(v, by = observed)` next to a factor of the state gives the function of section 1
  ([documentation](https://stat.ethz.ch/R-manual/R-devel/library/mgcv/html/gam.models.html)). Such a
  smooth is not centered automatically and can be confounded with the intercept.
- **Takeaway:** one indicator per state and a function restricted to the numerical part. Selecting
  the two parts separately is a useful idea.

### 3.3 Interpretable models

- **Two-layer additive risk model** ([Chen et al.](https://arxiv.org/abs/2106.02605)). Each feature
  is a step function with a binary feature per interval and one per code. Monotonicity is obtained
  by non-negative weights on one-sided intervals. The weights of the codes and of "not missing" are
  outside this constraint. This is exactly the function of section 1, for a linear model.
- **M-GAM** ([McTavish et al.](https://arxiv.org/abs/2412.02646)). Each shape function is
  `f_j(x_j) + sum_m b_{j,m} [reason = m]` for `c` distinct reasons of missingness, with sparse
  "missingness interactions" between the reason of a feature and the thresholds of another, selected
  by an L0 penalty. The paper reports accuracy comparable to multiple imputation followed by a
  model, with sparser models. This is the closest published answer for pair terms.
- **Explainable Boosting Machines** give NaN a
  [bin of its own](https://interpret.ml/docs/python/api/ExplainableBoostingClassifier.html), with a
  `missing` option to route it during boosting. There is one missing bin: other codes are ordinary
  values, isolated only if the cuts separate them.
- **Takeaway:** step functions make codes cheap. Nothing needs to be shared with the curve.

### 3.4 Calibration layers

The piecewise linear calibration of
[TensorFlow Lattice](https://github.com/tensorflow/lattice/blob/master/tensorflow_lattice/python/pwl_calibration_layer.py)
computes `is_missing * missing_output + (1 - is_missing) * curve(x)`, with a learned or fixed
`missing_output`. The monotonicity and smoothness of the curve do not apply to it. It supports **one**
code.

- **Takeaway:** the hybrid shape function exists for neural-style training, for `K = 1`.

### 3.5 Missing values with several reasons, and trees

The literature on missing values is reviewed in [missing_values.md](missing_values.md). A code is a
missing value only when the value exists and is unknown (section 1.1), but the tools carry over:
indicators, learned contributions, and pattern-dependent terms. Gradient boosted trees learn a side
for one missing value at each split, and can isolate other codes with more splits, which is why
codes left as numbers are less harmful for trees than for smooth functions.

### 3.6 Tabular deep learning and generative models

- **CTAB-GAN** ([Zhao et al.](https://arxiv.org/abs/2102.08369)) names this case a **mixed data
  type** variable: continuous values plus categorical values or missing values. Each value is
  encoded as a pair `(normalized value, one-hot mode)`: a continuous value is normalized within a
  mode of a Gaussian mixture, and a special value is a mode of its own. It was designed to generate
  data, but the encoding is a general representation.
- **TabSTAR** ([Arazi et al.](https://arxiv.org/abs/2505.18125)) gives each feature a pair of a text
  and a number. A missing numerical value has the text "Unknown Value" and the number zero.
- **Numerical embeddings.** Piecewise linear and periodic embeddings
  ([Gorishniy et al.](https://arxiv.org/abs/2203.05556)) improve the fit of numerical features. We
  found no treatment of codes in the paper.
- **Takeaway:** the common representation is a value and a state, concatenated.

### 3.7 Summary

| Work                   | Codes per feature | Curve on the values    | Codes constrained | Pair terms with codes |
| ---------------------- | ----------------- | ---------------------- | ----------------- | --------------------- |
| OptBinning             | many              | steps                  | no (separate bin) | no (1)                |
| Spike at zero          | one (zero)        | fractional polynomials | no                | no (1)                |
| Two-layer risk model   | several           | monotone steps         | no                | no                    |
| M-GAM                  | several           | steps                  | no                | yes, sparse           |
| EBM                    | one (NaN)         | steps                  | no (1)            | yes                   |
| Lattice calibration    | one               | piecewise linear       | only clipped      | no (1)                |
| CTAB-GAN encoding      | several           | not a predictive model | not applicable    | not applicable        |

(1) Not covered by the source that we read.

In the sources that we found:

- The models that treat several codes use **linear step functions**. We found no neural additive
  model that handles several codes per feature.
- None shrinks rare codes, or reports importance split between state and value.
- We found no benchmark that compares the representations of special codes.

This comes from a targeted search, not a systematic review. Only the parts of each source about codes
or missing values were read, and the gradient boosted trees of section 3.5 were not checked again.

## 4. What `xainam` does today with the raw column

As an illustration, checked on `main` with 1000 values in `[0, 10]` and 2 % of each of three codes:

| Step           | Behaviour                                                                                     |
| -------------- | --------------------------------------------------------------------------------------------- |
| `MinMaxScaler` | fits `[-9, 10]`: the values `[0, 10]` are squeezed into `[-0.05, 1]` of the range `[-1, 1]`   |
| `shape_curves` | draws a regular grid from `-9` to `10`, so almost half of the curve has no data               |
| `DNAMite` bins | 32 quantile bins put `-9` and `-8` in the **same** bin, because each code is rarer than 1/32  |
| `DNAMite`      | with `gamma > 0`, the bins of the codes are smoothed with each other and with the small values |
| `NAM`          | one network spans the codes and the values: the gap and the jumps bend the curve              |

`missing_values=True` handles NaN only, with **one** learned contribution per term. Mapping the
three codes to NaN therefore loses the difference between them.

## 5. Design options

### 5.1 Keep the codes as numbers (baseline)

Give the column to the model unchanged.

- **Pros:** nothing to do. Trees and fine bins can isolate the codes.
- **Cons:** fails goals 1, 2, 5 and 6, and the table of section 4 applies. A smooth network has to
  fit sharp jumps between codes that are close together.

### 5.2 Remap the codes to chosen positions

Move the codes to values that are easier to fit, for example `-1`, `-2`, `-3` in scaled units, or
beyond the maximum for a "never" code.

- **Pros:** data only, works with every model. Sensible for a "never" code.
- **Cons:** the positions are arbitrary hyperparameters that change the result. The same problems as
  5.1 remain in a milder form. See "Choosing a sentinel" in
  [missing_values.md](missing_values.md).

### 5.3 Treat the whole column as categorical

Bin `[0, 10]` and use each bin and each code as a category.

- **Pros:** no order or distance is assumed for the codes, one term, simple to read.
- **Cons:** the order of the numerical values is lost too, unless neighbouring bins are smoothed or
  constrained. The smoothing must then skip the codes. The number of bins is a hyperparameter and
  the curve is a step function.

This is what binned models do (sections 3.1 and 3.3). `DNAMite` only needs to be told the codes:
a bin per code, not smoothed.

### 5.4 Two columns: value and indicators

Split the column into the value (NaN when special) and one indicator per code. This is the missing
indicator method with several reasons, and it works **today**:

```python
codes = [-9.0, -8.0, -7.0]
raw = data[:, 0]
value = torch.where(torch.isin(raw, torch.tensor(codes)), float("nan"), raw)
features = torch.stack([value, *[(raw == code).float() for code in codes]], dim=1)

scaler = MinMaxScaler(4, features=[0]).fit(features, allow_missing=True)
model = NAM(4, missing_values=True)
group_importance(model, scaler(features), groups=[[0, 1, 2, 3]])
```

The contribution of the feature is the sum of the four terms.

- **Pros:** no library change. The curve and the scaling see observed values only.
- **Cons:** four terms and four plots for one feature. The split between the "missing" constant of
  the value term and the indicators is not unique, so only their sum can be read. The indicator
  curves are drawn over `[0, 1]`, where only the ends mean something. Feature dropout and sparsity
  penalties can drop one part of the feature and keep the others. Group lasso needs the four terms
  in one group.

**Variant, one categorical column.** Use the value plus one state column
`{observed, -9, -8, -7}`, with a categorical term. It gives two terms instead of four, but `NAM` has
no categorical shape function, and the overlap between the two terms remains.

### 5.5 One term with a hybrid shape function (recommended)

A shape module that implements the function of section 1 directly: a network (or spline, or bins)
for the observed values and a table of `K` learned contributions for the codes.

```python
module = SpecialValuesShapeModule(shape_module, special_values={0: (-9.0, -8.0, -7.0)})
```

The name and signature are only an illustration.

- **Pros:** meets goals 1 to 4 and 6. No overlap to resolve: exactly one branch is active. It is
  the existing "learned contribution for missing", generalized from one state to `K`.
- **Cons:** needs library support: the module, the data statistics that skip the codes, penalties
  that act on the curve only, and plots with the codes as separate points.
- **Codes unseen in training** (goal 7): the table entry stays at its initial value. Initialize it
  to the mean contribution of the term (zero once centered), and report the count of each code.

**Variant, shrinkage.** With rare codes, penalize `c_k` towards a common value, such as the mean
contribution, so that `-8` with 3 examples does not get a large effect.

### 5.6 Embedding of the state, given to the network

The network of the term receives `(v, e_z)`, where `e_z` is a learned embedding of the state and
`v = 0` for a code.

- **Pros:** one network, and the codes share parameters with the curve.
- **Cons:** for a main effect, it expresses nothing more than the table of 5.5, and the curve of the
  observed values is no longer independent of the codes. It only becomes useful in pair terms.

### 5.7 Encodings that keep one numeric vector

- **Value and state**, as in CTAB-GAN: `v` (zero for a code) concatenated with the one-hot state.
  A linear layer on a piecewise linear encoding of `v`
  ([Gorishniy et al.](https://arxiv.org/abs/2203.05556)), set to zero for a code, plus the one-hot
  state, is a piecewise linear curve plus one number per code: a compact way to implement 5.5.
- **Target or weight of evidence encoding** replaces every bin and code by a target statistic. It
  puts all of them on one axis, but the axis is no longer the feature, and the target can leak.

### 5.8 A mixture for exact special points

When the special point is a real value (`0` income), keep it on the curve and add a jump:

```text
f(x) = h(x) + [x = 0] * d
```

Here the curve is meaningful at `0` and `d` measures what is special about it. `d` is only
identified if `h` is smooth.

## 6. Comparison

| Approach                  | No false order | Clean curve | One effect per code | One term | Works today           |
| ------------------------- | -------------- | ----------- | ------------------- | -------- | --------------------- |
| 5.1 Raw codes             | no             | no          | hardly              | yes      | yes                   |
| 5.2 Remapped codes        | no             | partly      | partly              | yes      | yes                   |
| 5.3 All categorical       | yes            | step only   | yes                 | yes      | no (1)                |
| 5.4 Value and indicators  | yes            | yes         | as a sum            | no       | yes                   |
| 5.5 Hybrid shape function | yes            | yes         | yes                 | yes      | no                    |
| 5.6 State embedding       | yes            | partly      | yes                 | yes      | no                    |
| 5.8 Curve plus jump       | no (intended)  | yes         | the jump            | yes      | with an extra feature |

(1) `NATT` has categorical features, but puts all of them in one term.

## 7. Design questions for `xainam`

### 7.1 How the states reach the model

The models take one `float` tensor `(batch_size, num_features)`.

| Option                             | Pros                                   | Cons                                                                      |
| ---------------------------------- | -------------------------------------- | ------------------------------------------------------------------------- |
| Raw codes, declared to the module  | the data are unchanged, one column     | the scaler must skip the codes, exact comparison of floats                |
| Value column and state column      | explicit, no magic values in the model | a term reads two columns, which `terms` and the plots would call a pair   |
| NaN for the value, separate tensor | clean types                            | changes the signature of every model                                      |

Raw codes look like the smallest change. The codes are part of the structure of the model, so they
should be given at construction and saved with the `state_dict`, and never guessed from the data.
The comparison must be done before scaling, or the scaler must leave the codes unchanged (integer
codes are exact in `float32`).

### 7.2 What else has to know about the codes

- `MinMaxScaler`, `initialize` (bins, knots): fit on the observed values.
- `shape_curves` and plots: grid over the observed range, plus one point per code.
- `MonotonicityPenalty` and smoothness penalties: curve only.
- Pair terms: the grid of a side is the observed range plus the codes.
- `TabularData`: the codes of a column, with a label each. This fits the schema discussed in the
  pull request on data representation (#192, not merged).

## 8. Proposed direction

The representation should be generic: nothing is tied to a data set, to particular code values or to
a number of codes.

- **Declared per feature.** Each feature has its own set of codes, possibly empty, with any numerical
  values and NaN. The user declares them: they are never inferred from the data or from a convention
  such as "negative means special".
- **Independent of the shape function.** The handling of the codes wraps any shape function (MLP,
  spline, bins, shared basis), so each model does not implement it again.
- **Same contract everywhere.** Data fitting, penalties, plots and importances read the same
  declaration.

The design follows from the review:

| Choice                 | Proposal                                              | From           |
| ---------------------- | ----------------------------------------------------- | -------------- |
| Model of a term        | curve on the observed values, one number per code     | 2, 3.3, 3.4    |
| Codes                  | declared per feature, several codes can be grouped    | 3.1            |
| Constraints            | on the curve only, optional inequalities for a code   | 2.2, 3.3, 3.4  |
| Rare or unseen codes   | shrinkage towards the mean contribution               | 2.3 (our idea) |
| Importance and pruning | report the state and value parts, select them alone   | 2.1, 3.2       |
| Pair terms             | only selected parts, with sparsity                    | 2.4, 3.3       |

The steps are:

1. **Now:** document the recipe of 5.4 in the user guide, for any list of codes.
2. **Next:** generalize the handling of missing values from one state (NaN) to the `K` declared codes
   of each feature, with NaN as one of the states (5.5). Models with their own bins, such as
   `DNAMite`, get one unsmoothed bin per code.
3. **Then:** shrinkage of rare codes, and the split importance.
4. **Later:** pair terms, starting from the missingness interactions of M-GAM.

Before step 2, measure whether it is worth it, on synthetic data where `h` and `c_k` are known:

- **Methods:** 5.1, 5.2, 5.4, 5.5 and a binned model.
- **Factors:** number of codes, frequencies (common to very rare), numerical values of the codes,
  sample size, and whether the codes are informative.
- **Measures:** error of the recovered curve, error of each `c_k`, stability over seeds, and
  accuracy. Accuracy alone can hide a distorted curve.

## 9. Open questions

- Should a code be able to declare its kind (section 1.1), for example to tie it to an end of the curve?
- Should an undeclared value outside the observed range (`-6`) be an error?
- How should importance be reported: the whole feature, or observed values and codes separately?
- How should a pair term share parameters between its parts when codes are rare?
- Should a code be grouped with others automatically when it is too rare to be estimated?
