# Improving `TabularData`: ground truth and missing values

This is a brainstorm: it compares designs, recommends some, and changes no code.

It proposes how to evolve `TabularData` for **numerical (continuous) features only**:

1. Merge `AdditiveData` into `TabularData`, with an optional `contributions` field.
2. Represent missing values with a boolean mask, and support two scenarios:

| Scenario          | Inputs of a model                                |
| ----------------- | ------------------------------------------------ |
| No missing values | `features`, a tensor `(N, F)`                    |
| Missing values    | `features` `(N, F)` and a mask of the same shape |

[data_representation.md](data_representation.md) is the wider exploration, with categorical
features and a schema. It recommends NaN to mark missing values and leaves a mask open. This
document takes the mask as a requirement and works out what follows.
[missing_values.md](missing_values.md) reviews how a model can _use_ missingness, which is not
repeated here.

## 1. Where `main` stands

- `TabularData` has `features` (`float32`, `(N, F)`), `targets` `(N, O)`, `feature_names`,
  `target_names`, `class_names` and `categories`. `to_tensors` turns a null into NaN.
- `AdditiveData` has `features`, `targets`, `contributions` `(N, F, O)` and `names`. The synthetic
  generators, `split_data` and `add_noise_features` use it.
- A missing value is a NaN. A model built with `missing_values=True` replaces the contribution of a
  term with a NaN feature by a learned value, and feeds `0` to the shape functions. Some blocks
  (`handles_missing = True`, for example `DNAMite`) read NaN themselves.
- A model without missing value support returns NaN for a row with NaN, without an error.
- `MinMaxScaler` keeps NaN, and `fit` needs `allow_missing=True`. `MissingIndicatorImputer`
  replaces NaN by the mean and appends indicator columns.

What NaN does well: one tensor to pass around, and nothing to keep in step. What it does not do:

- a NaN produced by a bug (`0 / 0`, `log` of a negative number) is read as a missing value;
- the missingness is implicit: the data do not say which values are missing on purpose.

## 2. The mask

### 2.1 Name and convention

| Option     | `True` means | Pros                                             | Cons                                  |
| ---------- | ------------ | ------------------------------------------------ | ------------------------------------- |
| `missing`  | missing      | the name says it; matches `isnan` and the engine | opposite of `torch.masked`            |
| `observed` | observed     | convenient to multiply with the values           | needs a negation almost everywhere    |
| `mask`     | unclear      | short                                            | every reader must look up the meaning |

**Recommendation: `missing`**, of the shape of `features`, with `0` (`False`) for a present value
and `1` (`True`) for a missing one.

The type of the binary mask:

| Type      | Bytes per value | Pros                                           | Cons                                               |
| --------- | --------------- | ---------------------------------------------- | -------------------------------------------------- |
| `bool`    | 1               | direct condition of `torch.where` and indexing | a cast to use it as an input of a network          |
| `uint8`   | 1               | 0 and 1                                        | cast to `bool` to select; other values are allowed |
| `float32` | 4               | usable as an input without a cast              | cast to `bool` to select; `0.5` is allowed         |
| `int64`   | 8               | 0 and 1                                        | the largest; other values are allowed              |

**Decision: `bool`.** It is the smallest, it cannot hold anything but two values, so there is
nothing to check, and `torch.where` rejects a float condition. A model that wants the mask as an
input converts it with `missing.to(features.dtype)`.

An integer tensor with reasons of missingness (see [missing_values.md](missing_values.md)) would be
a separate extension.

### 2.2 What `features` holds where the mask is `True`

| Option                              | Pros                                             | Cons                                                |
| ----------------------------------- | ------------------------------------------------ | --------------------------------------------------- |
| V1. must be NaN                     | one convention; code that ignores the mask fails | imputed values cannot be kept next to the mask      |
| V2. anything, the mask is the truth | imputed or placeholder values are allowed        | code that ignores the mask gives a plausible answer |
| V3. always a fixed value, such as 0 | simple                                           | same risk as V2, and 0 is a common real value       |

**Decision: V1**, to avoid silent bugs. A function that forgets the mask gets NaN instead of a
plausible number. An imputation produces a new, complete dataset, with no mask.

### 2.3 NaN and the mask

| Option                                            | Pros                          | Cons                                                                               |
| ------------------------------------------------- | ----------------------------- | ---------------------------------------------------------------------------------- |
| N1. missing = mask **or** NaN                     | existing NaN code still works | a NaN from a bug is read as missing when the model handles missing values          |
| N2. the mask is the only source, NaN propagates   | a bug stays visible           | breaking change: a NaN input without a mask is no longer missing                   |
| N3. raise on NaN at a position that is not masked | a clear message               | reads the values in `forward`: device synchronization and `torch.compile` breakage |

**Decision: N2.** A NaN that is not masked is an error:

- in `forward`, it propagates to the output, without reading the data (section 4.2);
- where the data are read anyway (`TabularData`, `fit`, `initialize`, the explanations), it raises a
  `ValueError`, as in N3, which is cheap there.

## 3. `TabularData`

### 3.1 Proposed class

```python
@dataclass(frozen=True)
class TabularData:
    features: torch.Tensor  # (N, F)
    targets: torch.Tensor  # (N, O)
    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]
    class_names: tuple[str, ...] = ()
    categories: Mapping[int, tuple[str, ...]] = field(default_factory=dict)  # unchanged
    contributions: torch.Tensor | None = None  # (N, F, O), ground truth
    missing: torch.Tensor | None = None  # (N, F), bool, True (1) = missing
```

`categories` stays as it is: categorical features are out of scope here.

Checks at construction:

- `contributions`, if given, has shape `(num_examples, num_features, num_outputs)`;
- `missing`, if given, has the shape of `features` and the type `bool`;
- `features` is NaN exactly where `missing` is `True` (V1 and N2), and has no NaN when `missing` is
  `None`.

### 3.2 Optional mask or always a mask

| Option                                  | Pros                                                          | Cons                                                 |
| --------------------------------------- | ------------------------------------------------------------- | ---------------------------------------------------- |
| `missing: Tensor \| None` (recommended) | the two scenarios are explicit; no memory or cost without one | code that uses the mask handles `None`               |
| always a tensor, all `False` by default | one code path                                                 | `(N, F)` bytes and a `where` even with complete data |

With the optional mask, `None` means "nothing is marked as missing". A training set without missing
values has `None` while the test set may have a mask: a model must accept both.

### 3.3 Merging `AdditiveData`

| Option                                        | Pros                                       | Cons                                        |
| --------------------------------------------- | ------------------------------------------ | ------------------------------------------- |
| A. optional `contributions` (recommended)     | one type; every function works on all data | `None` check where the truth is needed      |
| B. subclass with required `contributions`     | the type says the truth is there           | two types; functions must keep the subclass |
| C. wrapper `GroundTruth(data, contributions)` | `TabularData` stays about real data        | two objects to split and transform together |

Consequences of A:

- `AdditiveData.names` becomes `feature_names`. It holds names of _functions_ today, and
  `add_noise_features` repeats `"noise"`; numbering them (`noise_0`, `noise_1`) is clearer.
- The synthetic generators must give `target_names`.
- `split_data` and `add_noise_features` must carry every field. With `dataclasses.replace`, a new
  field cannot be forgotten. The mask of the added noise features is all `False`.
- `contributions` are **per feature**, while a model returns one contribution per _term_. A
  synthetic dataset with a true interaction would need more; add it with the first such dataset.
- Removing `AdditiveData` is a breaking change. An alias would not keep the positional constructor
  or `names`, so a clean removal is simpler before the first release.

### 3.4 Ground truth with missing values

When a value is masked, `targets` and `contributions` still come from the **true** value: that is
what happens in reality, where the outcome depends on a value that was not recorded. A test that
compares the contributions of a model with the truth must therefore skip the masked positions, or
compare them with what a model can know (for example the mean contribution when values are missing
completely at random).

A helper to remove values from synthetic data would make this testable:

```python
data = add_missing_values(data, rate=0.2, generator=generator)  # sets missing, writes NaN
```

## 4. Giving the mask to the models

### 4.1 Signature

| Option                             | Call                              | Pros                                                | Cons                                              |
| ---------------------------------- | --------------------------------- | --------------------------------------------------- | ------------------------------------------------- |
| S1. keyword argument (recommended) | `model(x, missing=m)`             | existing calls unchanged; matches the two scenarios | `nn.Sequential` passes one tensor                 |
| S2. second positional argument     | `model(x, m)`                     | shorter                                             | against the keyword-only rule for new options     |
| S3. a batch object                 | `model(FeatureBatch(x, m))`       | the pair cannot be separated                        | every signature changes; harder to export         |
| S4. one tensor `(N, 2F)`           | `model(torch.cat([x, m], dim=1))` | one input                                           | column `j` is no longer feature `j`               |
| S5. no change, the user builds NaN | `model(data.to_nan())`            | no change to models or tools                        | the model inputs are not two tensors, as required |

### 4.2 Inside the model

Today the engine and some blocks read **every** NaN as missing. N2 needs them to tell a masked NaN
from another one.

| Option                                                    | Pros                                   | Cons                                                        |
| --------------------------------------------------------- | -------------------------------------- | ----------------------------------------------------------- |
| I1. write NaN at masked positions, nothing else           | smallest change                        | does not give N2: any NaN is still read as missing          |
| I2. I1, and the engine sets to NaN the terms of a bad NaN | blocks and shape modules are unchanged | NaN stays the internal marker of the blocks                 |
| I3. pass the mask to the blocks and shape modules         | no marker inside the model             | changes `TermBlock.forward` and every module that reads NaN |

**Recommendation: S1 with I2.** The engine finds the NaN that are not masked before anything else,
and overwrites the contributions of their terms with NaN, whatever the blocks computed:

```python
# in AdditiveModel
if missing is None:
    missing = torch.zeros_like(input, dtype=torch.bool)
invalid = torch.isnan(input) & ~missing
input = torch.where(missing, torch.nan, input)
contributions = ...  # as today, the blocks see NaN
invalid_terms = (invalid.unsqueeze(1) & self.term_features).any(dim=-1)
contributions = torch.where(invalid_terms.unsqueeze(-1), torch.nan, contributions)
```

This has no data-dependent branch. It applies to every model, including the blocks that handle
missing values themselves: `DNAMite` would otherwise put a bad NaN in its missing bin.
`term_features` is only computed with `missing_values=True` today, so it must always be. I3 can
replace I2 later without changing the public signature.

A probe on `main` shows that NaN inputs already give finite outputs and gradients for `NAM`,
`SplineNAM` and `NODEGAM` with `missing_values=True`, and for `DNAMite`, so the blocks can stay as
they are. The `purify` wrapper and `MissingIndicatorImputer` also read NaN, and need the same rule.

### 4.3 A mask for a model that cannot handle it

A model without `missing_values` whose terms do not all handle missing values would return NaN.
**Decision:** raise a `ValueError` when `missing` is given to such a model. The check only
reads the configuration of the model, not the data, so it works with `torch.compile`. It also
rejects an all-`False` mask, which is acceptable: the fix is to pass nothing.

## 5. Everything else that takes data

The mask is only useful if it is not lost on the way. These take features today:

| Code                                                      | Change                                                       |
| --------------------------------------------------------- | ------------------------------------------------------------ |
| `fit`                                                     | `missing=` and `val_missing=`, batched with the rows         |
| `initialize` of the models                                | `missing=`, so bins and knots ignore masked values           |
| `MinMaxScaler.fit` and `forward`                          | `missing=` in `fit`, instead of `allow_missing=True`         |
| `MissingIndicatorImputer`                                 | `missing=`; its output is complete, so no mask after it      |
| `feature_importance`, `shape_curves`, `shape_surfaces`    | `missing=`, so grids and ranges ignore masked values         |
| `local_contributions`                                     | a mask for the explained rows and one for the reference data |
| `switch_off`, pruning, screening, `purify`, `pattern_gam` | `missing=`                                                   |

With V1 and N2, a function that does not receive the mask fails instead of giving a wrong number.
The functions that read data share one check, in one public function:

```python
# xainam.utils.missing
def validate_missing_mask(features: torch.Tensor, missing: torch.Tensor | None) -> None: ...
```

It raises if the mask does not have the shape of `features` or the type `bool`, or if NaN and the
mask do not agree.

`MissingIndicatorImputer` also needs a decision: with a mask, it could keep `(N, F)` features and
let the indicators be computed from the mask. That is a change of the method, left out here.

## 6. From a DataFrame

`to_tensors` sets the mask from the nulls:

| Option                                            | Pros                                        | Cons                                           |
| ------------------------------------------------- | ------------------------------------------- | ---------------------------------------------- |
| a mask only if a feature is missing (recommended) | follows the two scenarios without an option | the presence of the mask depends on the values |
| always a mask                                     | predictable                                 | complete data do not use the simple scenario   |
| an option `return_mask=`                          | explicit                                    | one more argument to set correctly             |

**Decision:** only a null is a missing value. A float NaN in a feature column raises a
`ValueError`: it is more likely the result of a bug than a value that was not recorded. A frame that
uses NaN for missing values, for example one converted from `numpy` or `pandas`, is converted first
with `frame.fill_nan(None)`. `features` has NaN at the masked positions (section 2.2). This changes
the behaviour of `to_tensors`, which accepts a NaN today. Missing targets are out of scope and stay
as they are.

The two scenarios then read:

```python
# No missing values
data = to_tensors(complete_frame, targets=("price",))
model = NAM(num_features=data.features.shape[1])
output = model(data.features)

# Missing values
data = to_tensors(frame, targets=("price",))
model = NAM(num_features=data.features.shape[1], missing_values=True)
output = model(data.features, missing=data.missing)
```

In the second scenario `data.missing` may be `None` (a complete split), and the call still works.

The model argument `missing_values` (does the model learn an effect of missingness?) and the input
`missing` (which values are missing?) have close names. Their docstrings must say the difference.

## 7. Recommendation and steps

One `TabularData` with optional `contributions` and `missing`; a `bool` mask; NaN in `features` at
the masked positions (V1); `model(x, missing=None)`, where the mask is the only source of
missingness (N2).

Small stacked pull requests:

1. Merge `AdditiveData` into `TabularData` with `contributions` (breaking change, independent of
   the mask). Done in #195.
2. Add `missing` to `TabularData`, `split_data`, `add_noise_features` and `to_tensors`, with the
   checks of section 3.1. `to_tensors` raises on a NaN feature (breaking change). Done in #196.
3. Add `missing=` to the models. NaN without a mask still means missing at this stage. Done in #197.
4. Add `missing=` to `initialize`, `fit` and the preprocessing modules. Done in #198.
5. Add `missing=` to the explanations and the other tools of section 5. Done in #200.
6. Switch to N2 (breaking change): the engine rule of section 4.2 and the checks of section 5. Done in #201.
7. Add `add_missing_values` for synthetic data, with recovery tests. Done in #202.

N2 comes after step 5 so that data with missing values can be used at every step.
