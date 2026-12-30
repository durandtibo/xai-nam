# Improving `TabularData`: ground truth and missing values

> [!WARNING]
> **Work in progress.** This is a brainstorm: it compares designs, recommends some, and changes no
> code. None of the decisions is final.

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

- an imputed value can no longer be told apart from an observed one;
- a NaN produced by a bug (`0 / 0`, `log` of a negative number) is read as a missing value;
- integer or boolean features cannot hold NaN;
- the missingness is implicit: the data do not say whether they have missing values.

## 2. The mask

### 2.1 Name and convention

| Option     | `True` means | Pros                                             | Cons                                  |
| ---------- | ------------ | ------------------------------------------------ | ------------------------------------- |
| `missing`  | missing      | the name says it; matches `isnan` and the engine | opposite of `torch.masked`            |
| `observed` | observed     | convenient to multiply with the values           | needs a negation almost everywhere    |
| `mask`     | unclear      | short                                            | every reader must look up the meaning |

**Recommendation: `missing`**, a boolean tensor of the shape of `features`. An integer tensor with
reasons of missingness (see [missing_values.md](missing_values.md)) can be a later extension.

### 2.2 What `features` holds where the mask is `True`

| Option                              | Pros                                             | Cons                                                 |
| ----------------------------------- | ------------------------------------------------ | ---------------------------------------------------- |
| V1. must be NaN                     | one convention; code that ignores the mask fails | checking it reads the data; imputation is impossible |
| V2. anything, the mask is the truth | imputed or placeholder values are allowed        | code that ignores the mask gives a plausible answer  |
| V3. always a fixed value, such as 0 | simple                                           | same risk as V2, and 0 is a common real value        |

**Recommendation: V2**, with this contract: _outputs and gradients do not depend on the values at
masked positions_. It is easy to test (change those values, compare the results). To limit the risk,
the code of `xainam` that builds data writes NaN there, so a tool that forgets the mask fails
visibly. Only a user who imputes on purpose has other values.

### 2.3 When the mask and NaN disagree

| Option                                            | Pros                                         | Cons                                                                               |
| ------------------------------------------------- | -------------------------------------------- | ---------------------------------------------------------------------------------- |
| N1. missing = mask **or** NaN                     | no data check; existing NaN code still works | a NaN from a bug is still read as missing when the model handles missing values    |
| N2. the mask is the only source, NaN propagates   | strict: a bug stays visible                  | breaking change: a NaN input without a mask is no longer missing                   |
| N3. raise on NaN at a position that is not masked | strictest, with a clear message              | reads the values in `forward`: device synchronization and `torch.compile` breakage |

**Recommendation: N1** first. It breaks nothing and costs nothing at run time. N2 can be chosen
later if the NaN convention proves error-prone; it is easier to do before the first release.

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
    missing: torch.Tensor | None = None  # (N, F), bool, True = missing
```

`categories` stays as it is: categorical features are out of scope here.

Checks at construction, on shapes and types only:

- `contributions`, if given, has shape `(num_examples, num_features, num_outputs)`;
- `missing`, if given, has the shape of `features` and the type `bool`.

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

| Option                                            | Pros                                                       | Cons                                                              |
| ------------------------------------------------- | ---------------------------------------------------------- | ----------------------------------------------------------------- |
| I1. write NaN at masked positions on entry        | small change; blocks, shape modules and custom blocks keep | NaN stays the internal convention; one extra copy of the features |
| I2. pass the mask to the blocks and shape modules | no sentinel anywhere                                       | changes `TermBlock.forward` and every module that reads NaN       |

**Recommendation: S1 with I1.** The mask is the public interface, and NaN an internal detail:

```python
def forward(self, input, *, missing=None):
    if missing is not None:
        input = torch.where(missing, torch.nan, input)
    ...  # unchanged
```

A probe on `main` shows that NaN inputs already give finite outputs and gradients for `NAM`,
`SplineNAM` and `NODEGAM` with `missing_values=True`, and for `DNAMite`, which handles them itself.
I1 can be replaced by I2 later without changing the public signature.

The conversion belongs in one public function, used by the models and the tools:

```python
# xainam.utils.missing
def apply_missing_mask(features: torch.Tensor, missing: torch.Tensor | None) -> torch.Tensor: ...
```

It returns `features` itself when `missing` is `None`, checks the shape and type of the mask, and
never modifies its input.

### 4.3 A mask for a model that cannot handle it

A model without `missing_values` whose terms do not all handle missing values would return NaN.
**Recommendation:** raise a `ValueError` when `missing` is given to such a model. The check only
reads the configuration of the model, not the data, so it works with `torch.compile`. It also
rejects an all-`False` mask, which is acceptable: the fix is to pass nothing.

## 5. Everything else that takes data

The mask is only useful if it is not lost on the way. These take features today:

| Code                                                      | Change                                                       |
| --------------------------------------------------------- | ------------------------------------------------------------ |
| `fit`                                                     | `missing=` and `val_missing=`, batched with the rows         |
| `initialize` of the models                                | `missing=`, so bins and knots ignore masked values           |
| `MinMaxScaler.fit` and `forward`                          | `missing=` in `fit`; the mask is not changed by scaling      |
| `MissingIndicatorImputer`                                 | `missing=`; its output is complete, so no mask after it      |
| `feature_importance`, `shape_curves`, `shape_surfaces`    | `missing=`, so grids and ranges ignore masked values         |
| `local_contributions`                                     | a mask for the explained rows and one for the reference data |
| `switch_off`, pruning, screening, `purify`, `pattern_gam` | `missing=`                                                   |

Placeholder values make this the main risk of the design: a `0` at a masked position silently
shifts a minimum, a quantile or a mean if the function does not receive the mask. Two ways to
contain it:

- Each function applies `apply_missing_mask` first, then behaves as today.
- Every one of them gets the test of section 2.2: changing the masked values changes nothing.

`MissingIndicatorImputer` also needs a decision: with a mask, it could keep `(N, F)` features and
let the indicators be computed from the mask. That is a change of the method, left out here.

## 6. From a DataFrame

`to_tensors` sets the mask from the nulls:

| Option                                            | Pros                                        | Cons                                           |
| ------------------------------------------------- | ------------------------------------------- | ---------------------------------------------- |
| a mask only if a feature is missing (recommended) | follows the two scenarios without an option | the presence of the mask depends on the values |
| always a mask                                     | predictable                                 | complete data do not use the simple scenario   |
| an option `return_mask=`                          | explicit                                    | one more argument to set correctly             |

A null and a float NaN are both missing, as today. `features` keeps NaN at those positions
(section 2.2). Missing targets are out of scope and stay as they are.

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

One `TabularData` with optional `contributions` and `missing`; `model(x, missing=None)`; NaN written
at the model entry; missing means masked or NaN.

Small stacked pull requests:

1. Merge `AdditiveData` into `TabularData` with `contributions` (breaking change, independent of
   the mask).
2. Add `missing` to `TabularData`, `split_data`, `add_noise_features` and `to_tensors`.
3. Add `apply_missing_mask` and `missing=` to the models.
4. Add `missing=` to `initialize`, `fit` and the preprocessing modules.
5. Add `missing=` to the explanations and the other tools of section 5.
6. Add `add_missing_values` for synthetic data, with recovery tests.

Until step 5 is done, a user can call `apply_missing_mask` and give the result to the tools.

## 8. Open questions

- Is V2 (any value at masked positions) wanted, or should `features` always hold NaN there (V1)?
  It matters if imputed values should be stored next to the mask.
- Should NaN without a mask stay a missing value (N1), or should the mask be the only way (N2)?
- Should a model without missing value support reject a mask (section 4.3)?
- Is `missing` the right name?
