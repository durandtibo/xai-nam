# Representing features with numerical values and special values

This document explores how to represent a feature that holds both continuous values and a few
special codes that have their own meaning. It is a brainstorm: it compares approaches, proposes a
direction, and leaves the implementation for later.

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

## 2. What `xainam` does today with the raw column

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

## 3. Approaches

### 3.1 Keep the codes as numbers (baseline)

Give the column to the model unchanged.

- **Pros:** nothing to do. Trees and fine bins can isolate the codes.
- **Cons:** fails goals 1, 2, 5 and 6, and the table of section 2 applies. A smooth network has to
  fit sharp jumps between codes that are close together.

### 3.2 Remap the codes to chosen positions

Move the codes to values that are easier to fit, for example `-1`, `-2`, `-3` in scaled units, or
beyond the maximum for a "never" code.

- **Pros:** data only, works with every model. Sensible for a "never" code.
- **Cons:** the positions are arbitrary hyperparameters that change the result. The same problems as
  3.1 remain in a milder form. See "Choosing a sentinel" in
  [missing_values.md](missing_values.md).

### 3.3 Treat the whole column as categorical

Bin `[0, 10]` and use each bin and each code as a category.

- **Pros:** no order or distance is assumed for the codes, one term, simple to read.
- **Cons:** the order of the numerical values is lost too, unless neighbouring bins are smoothed or
  constrained. The smoothing must then skip the codes. The number of bins is a hyperparameter and
  the curve is a step function.

This is close to binning with weight of evidence, where special values get their own bins, and to
Explainable Boosting Machines and `DNAMite`, which give
NaN its own bin. `DNAMite` only needs to be told the codes: a bin per code, not smoothed.

### 3.4 Two columns: value and indicators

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

### 3.5 One term with a hybrid shape function (recommended)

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

### 3.6 Embedding of the state, given to the network

The network of the term receives `(v, e_z)`, where `e_z` is a learned embedding of the state and
`v = 0` for a code.

- **Pros:** one network, and the codes share parameters with the curve.
- **Cons:** for a main effect, it expresses nothing more than the table of 3.5, and the curve of the
  observed values is no longer independent of the codes. It only becomes useful in pair terms.

### 3.7 Encodings that keep one numeric vector

- **Piecewise linear encoding** ([Gorishniy et al.](https://arxiv.org/abs/2203.05556)) of `v`,
  concatenated with the one-hot state. With the vector set to zero for a code, a linear layer on it
  is a piecewise linear curve plus one number per code, so it is a compact way to implement 3.5.
- **Target or weight of evidence encoding** replaces every bin and code by a target statistic. It
  puts all of them on one axis, but the axis is no longer the feature, and the target can leak.

### 3.8 A mixture for exact special points

When the special point is a real value (`0` income), keep it on the curve and add a jump:

```text
f(x) = h(x) + [x = 0] * d
```

Here the curve is meaningful at `0` and `d` measures what is special about it. `d` is only
identified if `h` is smooth.

## 4. Comparison

| Approach                  | No false order | Clean curve | One effect per code | One term | Works today           |
| ------------------------- | -------------- | ----------- | ------------------- | -------- | --------------------- |
| 3.1 Raw codes             | no             | no          | hardly              | yes      | yes                   |
| 3.2 Remapped codes        | no             | partly      | partly              | yes      | yes                   |
| 3.3 All categorical       | yes            | step only   | yes                 | yes      | no (1)                |
| 3.4 Value and indicators  | yes            | yes         | as a sum            | no       | yes                   |
| 3.5 Hybrid shape function | yes            | yes         | yes                 | yes      | no                    |
| 3.6 State embedding       | yes            | partly      | yes                 | yes      | no                    |
| 3.8 Curve plus jump       | no (intended)  | yes         | the jump            | yes      | with an extra feature |

(1) `NATT` has categorical features, but puts all of them in one term.

## 5. Design questions for `xainam`

### 5.1 How the states reach the model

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

### 5.2 What else has to know about the codes

- `MinMaxScaler`, `initialize` (bins, knots): fit on the observed values.
- `shape_curves` and plots: grid over the observed range, plus one point per code.
- `MonotonicityPenalty` and smoothness penalties: curve only.
- Pair terms: the grid of a side is the observed range plus the codes.
- `TabularData`: the codes of a column, with a label each. This fits the schema discussed in the
  pull request on data representation (#192, not merged).

## 6. Proposed direction

The representation should be generic: nothing is tied to a data set, to particular code values or to
a number of codes.

- **Declared per feature.** Each feature has its own set of codes, possibly empty, with any numerical
  values and NaN. The user declares them: they are never inferred from the data or from a convention
  such as "negative means special".
- **Independent of the shape function.** The handling of the codes wraps any shape function (MLP,
  spline, bins, shared basis), so each model does not implement it again.
- **Same contract everywhere.** Data fitting, penalties, plots and importances read the same
  declaration.

The steps are:

1. **Now:** document the recipe of 3.4 in the user guide, for any list of codes.
2. **Next:** generalize the handling of missing values from one state (NaN) to the `K` declared codes
   of each feature, with NaN as one of the states (3.5). Models with their own bins, such as
   `DNAMite`, get one unsmoothed bin per code.
3. **Later:** shrinkage of rare codes, and pair terms.

Before step 2, measure whether it is worth it: compare 3.1, 3.4 and a prototype of 3.5 on synthetic
data where `h` and `c_k` are known, varying the number of codes, their frequencies, their values and
whether their effects differ. Compare the recovery of the curve and of the codes, not only the
accuracy.

## 7. Open questions

- Should a code be able to declare its kind (section 1.1), for example to tie it to an end of the curve?
- Should an undeclared value outside the observed range (`-6`) be an error?
- How should importance be reported: the whole feature, or observed values and codes separately?
