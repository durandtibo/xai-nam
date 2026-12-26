# Implementation plan: a family of NAMs in PyTorch

> **Historical.** This plan is not maintained: it describes files and tools that were never written,
> or that were removed since. The design of the package is in
> [`target_state.md`](target_state.md) and in `docs/docs/dev/`.

Date: 2026-12-24. Source: `knowledge/nam_tabular_review.md`.

## 1. Goal and scope

Implement the original Neural Additive Model (Agarwal et al.) and its main extensions in one
library where variants share the same building blocks, training loop and explanation tools.

In scope: additive models on tabular data, trained by gradient descent in PyTorch.

Out of scope for now: tabular foundation models (GAMformer, TabDistill), tree-based baselines
(EBM), formal verification, graph, image and time series variants. They either need a pre-trained
model or are a different kind of project.

The review is a secondary source. Check each method against its paper (and reference code when it
exists) before implementing it.

## 2. Design

### 2.1 One equation for every variant

```text
g(E[y | x]) = bias + sum over terms S of f_S(x_S)
```

A term `S` is a tuple of feature indices: `(3,)` is a main effect, `(1, 4)` is an interaction.
Every model returns the same output:

| Field           | Shape                                  | Meaning                        |
| --------------- | -------------------------------------- | ------------------------------ |
| `prediction`    | `(batch_size, num_outputs)`            | bias plus sum of contributions |
| `contributions` | `(batch_size, num_terms, num_outputs)` | one value per term             |

`num_outputs` covers regression and binary classification (1), multiclass, multitask and
distributional parameters. Penalties, importance, plots and purification only use
`contributions` and `terms`, so they work for every model without special cases.

### 2.2 Components

| Component     | Role                                        | Examples                                   |
| ------------- | ------------------------------------------- | ------------------------------------------ |
| Preprocessing | raw columns to model inputs                 | min-max scaling, category codes, missing   |
| Shape module  | `(batch, terms, order)` to contributions    | MLP, ExU, shared basis, spline, RFF, bins  |
| Model         | terms, shape modules, bias, feature dropout | `NAM`, `NBM`, `NA2M`                       |
| Loss          | fit the target                              | MSE, BCE, NLL, evidential, survival        |
| Penalty       | regularize contributions or parameters      | output, concurvity, group lasso, monotonic |
| Training      | optimization, early stopping, ensembles     | `AdditiveLightningModule`, `Ensemble`      |
| Explainer     | read the fitted model                       | shape curves, importance, purification     |

A new method should add one or two components, not a new pipeline.

### 2.3 Decisions

- **Vectorized subnetworks.** Independent per-feature MLPs are evaluated as one grouped operation
  (weights of shape `(num_terms, in, out)`), not as a Python loop. A loop version is kept only in
  the tests, as the reference for the equivalence check.
- **PyTorch Lightning for training, as an optional dependency.** `xainam.training` wraps a model,
  a loss and penalties in a `LightningModule`, used with `lightning.Trainer` and its callbacks.
  Models, losses, penalties and explanations never import Lightning, so they work in any loop.
- **No dependency on `sonnix` for now.** Layers such as `ExU` and grouped linear are implemented
  in `xainam.nn`. `sonnix` only inspires the testing approach (section 5).
- **Centering is explicit.** `model.center(data)` moves the mean of each term into the bias using
  the training data. Predictions do not change. Plots and importance require it.
- **Optional libraries.** `lightning`, `matplotlib`, `scikit-learn` and `pandas` are optional
  extras (section 2.4). `torch`, `coola` and `rich` stay the only required ones.
- **Names.** Two papers use "SNAM". Use `SparseNAM` (Xu et al.) and `SplineNAM` (Luber et al.).

### 2.4 Optional dependencies

Same approach as `coola`:

1. Declare one extra per library in `[project.optional-dependencies]`, for example
   `lightning = ["lightning>=2.5,<3.0"]`. The `hatchling-autoextras-hook` already configured
   builds the combined extra. Confirm the version bounds in the PR that adds each extra.
2. Add `is_<package>_available` and `check_<package>` in `xainam.utils.imports`, built on
   `availability_cache`, `module_available` and `raise_package_missing_error` from
   `coola.utils.imports`. Reuse the `coola` checks that exist (`numpy`, `pandas`); add the others.
3. Add a fake module per library in `xainam.utils.fallback`, built with
   `coola.utils.fallback.factory`.
4. Import conditionally:

   ```python
   if TYPE_CHECKING or is_lightning_available():
       import lightning
   else:  # pragma: no cover
       from xainam.utils.fallback.lightning import lightning
   ```

5. Call `check_<package>()` where the library is first needed (class constructor or function), so
   the user gets a `MissingPackageError`. A subclass of a fake class that defines `__init__` must
   make this call itself.
6. In tests, create the `lightning_available` / `lightning_not_available` marks with
   `coola.testing.marks.requires`.
7. In CI, run the tests with all extras, without any extra, and against each supported version of
   each extra (`ci-test-deps.yaml`, as in `coola`).

## 3. Repository structure

```text
xai-nam/
├── src/xainam/
│   ├── data/             # feature schema, preprocessing, synthetic and public datasets
│   │   ├── schema.py
│   │   ├── preprocessing.py
│   │   └── synthetic.py
│   ├── nn/               # low-level layers, no knowledge of NAMs
│   │   ├── grouped.py    # grouped linear layers
│   │   ├── exu.py        # ExU and ReLU-n
│   │   └── dropout.py    # feature and basis dropout
│   ├── shapes/           # shape modules
│   │   ├── base.py
│   │   ├── mlp.py
│   │   ├── basis.py
│   │   ├── spline.py
│   │   ├── fourier.py
│   │   └── binned.py
│   ├── models/
│   │   ├── base.py       # BaseAdditiveModel, AdditiveOutput
│   │   ├── nam.py        # NAM, multitask NAM
│   │   ├── nbm.py        # NBM, NB2M
│   │   ├── na2m.py       # pairwise interactions
│   │   └── ...           # one module per further variant
│   ├── interactions/     # screening, selection, heredity constraints
│   ├── losses/           # likelihoods: regression, classification, distributional, survival
│   ├── penalties/        # output, concurvity, sparsity, monotonicity
│   ├── training/         # trainer, callbacks, ensemble
│   ├── explain/          # shape curves, importance, centering, purification
│   ├── metrics/          # RMSE, AUROC, calibration, concurvity
│   ├── plot/             # matplotlib, imported lazily
│   └── utils/            # shared public helpers
│       ├── imports.py    # availability checks of optional libraries
│       └── fallback/     # fake modules used when a library is missing
├── tests/
│   ├── conftest.py
│   ├── helpers.py        # seeded generators and inputs
│   ├── registry.py       # one entry per layer, shape module and model
│   ├── package/          # smoke test of the installed package (checks.py)
│   ├── unit/             # mirrors src/xainam
│   ├── integration/      # contracts over the registry, training, real optional libraries
│   ├── properties/       # hypothesis tests
│   └── benchmark/        # speed (pytest-benchmark)
├── examples/             # one short script per model family
├── benchmarks/           # reproduction of published results, not run in CI
├── docs/                 # mkdocs site
├── knowledge/
└── review/
```

Folders are created by the PR that first needs them.

Import layering, from top to bottom, enforced by `import-linter`:

```text
plot
explain
training
models
interactions | losses | penalties | metrics
shapes
nn
data
utils
```

### 3.1 Target usage

```python
model = NAM(num_features=8, hidden_sizes=(64, 64, 32), activation="exu", feature_dropout=0.05)
module = AdditiveLightningModule(model, loss=MSELoss(), penalties=[OutputPenalty(weight=0.01)])
trainer = lightning.Trainer(max_epochs=100)
trainer.fit(module, train_loader, val_loader)
model.center(train_data)
curves = shape_curves(model, train_data)
```

This is a sketch: names and signatures are settled in the PRs.

## 4. Roadmap

Each line is one branch and one pull request. PRs inside a phase are stacked when they depend on
each other. Every PR includes unit tests (100% coverage of the new code), docstrings with a
`pycon` example, and integration tests for anything patched.

### Phase 0: project setup

| Step | Content                                                                                                                                                  | Status |
| ---- | -------------------------------------------------------------------------------------------------------------------------------------------------------- | ------ |
| 0.1  | Fix leftovers in `pyproject.toml`: description, keywords, project URLs (`xainams` or `xai-nam`), `import-linter` layers, `nemoguardrails` warning filter | #11    |
| 0.2  | Add `tests/`, `tests/conftest.py` and the CI workflows described in `CLAUDE.md`                                                                          | #12    |
| 0.3  | Optional dependency support: `xainam.utils.imports`, `xainam.utils.fallback`, marks                                                                      | #13    |

### Phase 1: original NAM (first usable release)

| Step | Content                                                                                        | Status |
| ---- | ---------------------------------------------------------------------------------------------- | ------ |
| 1.1  | Grouped linear layer, ExU, ReLU-n                                                              | #14    |
| 1.2  | MLP shape module                                                                               | #15    |
| 1.3  | `AdditiveOutput`, `BaseAdditiveModel`, `NAM` with feature dropout, test registry and contracts | #17    |
| 1.4  | Synthetic data with known shape functions, scaling to [-1, 1]                                  | #18    |
| 1.5  | Regression and binary losses, output penalty, weight decay                                     | #19    |
| 1.6  | `lightning` extra, `AdditiveLightningModule`, metrics                                          | #20    |
| 1.7  | Ensemble of NAMs                                                                               | #21    |
| 1.8  | Centering, shape curves, feature importance                                                    | #22    |
| 1.9  | Plots with data density, example script                                                        | #23    |
| 1.10 | Multitask NAM                                                                                  | #24    |
| 1.11 | `fit`, a training loop without `lightning`                                                     | #148   |

Done when: the NAM recovers the synthetic shape functions within a set tolerance, and the
California Housing test RMSE is close to the published 0.562 (same split protocol).

Status (2026-12-24): the recovery criterion is met. The California Housing one is not: 0.592 with a
tolerance of 0.02 (see `benchmarks/README.md`).

### Phase 2: scalability, interactions, sparsity

| Step | Content                                               | Status |
| ---- | ----------------------------------------------------- | ------ |
| 2.1  | NBM (shared basis, basis dropout)                     | #31    |
| 2.2  | Higher-order terms in the base model, NA2M and NB2M   | #32    |
| 2.3  | Pair screening and selection, heredity constraints    | #33    |
| 2.4  | GAMI-Net (staged training, pruning, marginal clarity) | #34    |
| 2.5  | Sparse NAM (group lasso)                              | #35    |
| 2.6  | GRAND-SLAMIN style binary gates                       | #36    |
| 2.7  | SPAM (low-rank polynomials)                           | #37    |

### Phase 3: trustworthy explanations

| Step | Content                                                           | Status |
| ---- | ----------------------------------------------------------------- | ------ |
| 3.1  | Concurvity metric and regularizer                                 | #52    |
| 3.2  | fANOVA purification of main effects and pairs                     | #55    |
| 3.3  | Missing values: indicator features and dedicated missing handling | #57    |
| 3.4  | Group importance for correlated features                          | #58    |
| 3.5  | Monotonicity penalty (MNAM)                                       | #59    |

### Phase 4: uncertainty and distributions

| Step | Content                            | Status |
| ---- | ---------------------------------- | ------ |
| 4.1  | NAMLSS (distributional regression) | #62    |
| 4.2  | Laplace approximation (LA-NAM)     | #63    |
| 4.3  | Variational NAM (BayesNAM)         | #65    |
| 4.4  | Evidential NAM (EviNAM)            | #66    |

### Phase 5: further variants, by interest

| Step | Content                                                    | Status |
| ---- | ---------------------------------------------------------- | ------ |
| 5.1  | Spline NAM (cubic regression splines with learnable knots) | #67    |
| 5.2  | GP-NAM (random Fourier features)                           | #68    |
| 5.3  | DNAMite (binned embeddings)                                | #69    |
| 5.4  | NATT (transformer for categorical features)                | #70    |
| 5.5  | HONAM (higher-order interactions)                          | #71    |
| 5.6  | Survival NAMs                                              | #72    |
| 5.7  | ANOVA-TPNN                                                 | #73    |
| 5.8  | PatternGAM                                                 | #74    |
| 5.9  | NODE-GAM                                                   | #75    |

Phases 2, 3 and 4 only depend on phase 1 (3.2 also needs 2.2), so their order can change.

## 5. Testing plan

The approach follows [sonnix](https://github.com/durandtibo/sonnix): focused unit tests per module,
plus contract tests that run automatically on everything listed in a registry. All tests also
follow the rules of `CLAUDE.md`.

### 5.1 Unit tests

One file per source module. For each layer, shape module and model:

- constructor: stored attributes, parameter shapes, dtype and device, invalid type or value
  (`pytest.raises` with `match`), `repr`;
- `reset_parameters`: the initialization has the documented distribution (seeded);
- `forward`: exact values for hand-set weights, output shape and dtype, batch of size 1, every
  option (`bias`, activation, dropout), every available device
  (`coola.utils.tensor.get_available_devices`);
- training and evaluation modes: dropout is active only in training.

### 5.2 Registry and contracts

`tests/registry.py` holds one case per layer, shape module and model: how to build it, seeded
inputs, a second build with other values, derived tensors, inputs with a wrong shape. A test
checks that every public module is registered or listed with a reason for the exemption. Adding
one entry then runs all the contracts below (`tests/integration/modules/`).

| Contract   | Check                                                                           |
| ---------- | ------------------------------------------------------------------------------- |
| Parity     | a module equals its functional form, when there is one                          |
| Gradients  | `torch.autograd.gradcheck` in `float64`, every parameter gets a gradient        |
| Purity     | `forward` does not mutate its inputs                                            |
| State      | `state_dict` round trip restores outputs, no missing, unexpected or derived key |
| Export     | `torch.export` (also with a dynamic batch size) and `torch.compile` match eager |
| Numerics   | finite outputs and gradients on edge inputs in `float16` and `bfloat16`         |
| Bad inputs | a wrong shape raises a `ValueError` that mentions the shape                     |
| Arguments  | only structural arguments are positional, scalar arguments are validated        |

Contracts specific to additive models, run on every model case:

| Contract     | Check                                                                   |
| ------------ | ----------------------------------------------------------------------- |
| Additivity   | `prediction` equals `bias` plus the sum of `contributions`              |
| Isolation    | changing feature `j` changes only the terms that contain `j`            |
| Batch        | the output of a row does not depend on the other rows (evaluation mode) |
| Centering    | predictions are unchanged and each term has zero mean on the data       |
| Purification | predictions are unchanged and pairs have zero marginal means            |

ExU can overflow in `float16` when its weights grow: record such cases as explicit exemptions.

### 5.3 Verification of each method

Contracts do not prove that a method is the one of the paper. Each model PR adds a test of its
defining property, with an independent reference written in the test.

| Method             | Reference check                                                          |
| ------------------ | ------------------------------------------------------------------------ |
| Grouped layers     | equal to a loop of `torch.nn.Linear` with the same weights               |
| ExU                | equal to `exp(W)(x - b)` computed by hand, then ReLU-n                   |
| NAM                | equal to separate per-feature MLPs built with plain PyTorch              |
| NBM                | equal to the weighted sum of the shared basis outputs                    |
| Feature dropout    | drops whole terms, rescaling as documented                               |
| Sparse penalties   | group lasso value by hand, useless features of synthetic data go to zero |
| Heredity           | a pair is never selected without the required parents                    |
| Concurvity         | 0 for independent terms, near 1 for two identical terms                  |
| Monotonicity       | the fitted curve is monotonic on a grid within a tolerance               |
| NAMLSS, evidential | loss equal to `torch.distributions` or to the closed form of the paper   |
| Laplace            | curvature equal to a brute-force computation on a tiny model             |

When authors publish code (for example `nbm-spam` for NBM and SPAM), compare outputs with copied
weights once, check its license, and save the expected values as small fixtures. CI does not
depend on external repositories.

### 5.4 Training, optional dependencies and packaging

- Recovery: train on seeded synthetic data with known shape functions, including a jagged one
  (ExU) and an interaction (NA2M). Compare centered curves with the truth on a grid, with a
  tolerance fixed in the test.
- Lightning: unit tests call the training and validation steps directly. Integration tests run
  `lightning.Trainer` for real on a tiny CPU dataset (loss decreases, checkpoint reload gives the
  same predictions). Lightning warnings need precise filters because warnings are errors.
- Missing libraries: tests marked `<package>_not_available`, and patched checks, verify the
  `MissingPackageError`. An integration test checks that `import xainam` loads no optional library.
- Package: `tests/package/checks.py` runs a small forward pass on the installed package.
- Doctests of all `pycon` examples, and the examples scripts in CI.

### 5.5 Properties, speed and published results

- `tests/properties/` uses hypothesis (its own dependency group) for additivity, isolation and
  centering on random shapes and values.
- `tests/benchmark/` compares grouped layers with loops, and NBM with NAM.
- `benchmarks/` reproduces published results with fixed splits, seeds and hyperparameters, run by
  hand. Datasets: California Housing and Credit Fraud first, then FICO and COMPAS. MIMIC-II needs
  credentialed access, so it is not a reference. Check license and availability before adding a
  loader. A result is accepted when it is within a tolerance written down before the run.

## 6. Risks

| Risk                                            | Mitigation                                                                       |
| ----------------------------------------------- | -------------------------------------------------------------------------------- |
| ExU is unstable and sensitive to initialization | ReLU is the default in tests, ExU has its own recovery test on a jagged function |
| Published numbers are hard to reproduce         | Record splits, seeds and hyperparameters in `benchmarks/`                        |
| Too many variants to maintain                   | A variant is added only if it reuses the base output and training module         |
| Recent papers may be imprecise in the review    | Read the paper before each PR                                                    |

## 7. Open questions

The plan assumes the answer in brackets. Change it if needed.

1. Should the library offer a scikit-learn style `fit` / `predict` wrapper? (later, after phase 1)
2. Are categorical features needed in the first release? (no: one-hot in preprocessing)
3. Which matters most after the original NAM: scalability, interactions, trustworthiness or
   uncertainty? (the phase order above)
4. Should the package name stay `xainam` while the repository is `xai-nam`? (yes)
