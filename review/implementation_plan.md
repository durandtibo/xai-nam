# Implementation plan: a family of NAMs in PyTorch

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

| Field           | Shape                              | Meaning                        |
|-----------------|------------------------------------|--------------------------------|
| `prediction`    | `(batch_size, num_outputs)`        | bias plus sum of contributions |
| `contributions` | `(batch_size, num_terms, num_outputs)` | one value per term         |

`num_outputs` covers regression and binary classification (1), multiclass, multitask and
distributional parameters. Penalties, importance, plots and purification only use
`contributions` and `terms`, so they work for every model without special cases.

### 2.2 Components

| Component     | Role                                       | Examples                                   |
|---------------|--------------------------------------------|--------------------------------------------|
| Preprocessing | raw columns to model inputs                | min-max scaling, category codes, missing   |
| Shape module  | `(batch, terms, order)` to contributions   | MLP, ExU, shared basis, spline, RFF, bins  |
| Model         | terms, shape modules, bias, feature dropout | `NAM`, `NBM`, `NA2M`                       |
| Loss          | fit the target                             | MSE, BCE, NLL, evidential, survival        |
| Penalty       | regularize contributions or parameters     | output, concurvity, group lasso, monotonic |
| Trainer       | optimization, early stopping, ensembles    | `Trainer`, `Ensemble`                      |
| Explainer     | read the fitted model                      | shape curves, importance, purification     |

A new method should add one or two components, not a new pipeline.

### 2.3 Decisions

- **Vectorized subnetworks.** Independent per-feature MLPs are evaluated as one grouped operation
  (weights of shape `(num_terms, in, out)`), not as a Python loop. A loop version is kept only in
  the tests, as the reference for the equivalence check.
- **No trainer framework.** A small in-house loop avoids a dependency such as Lightning. Models
  stay plain `nn.Module` objects, usable in any loop.
- **Centering is explicit.** `model.center(data)` moves the mean of each term into the bias using
  the training data. Predictions do not change. Plots and importance require it.
- **Optional libraries.** `matplotlib`, `scikit-learn` and `pandas` are optional extras, imported
  lazily, as `CLAUDE.md` requires. `torch`, `coola` and `rich` stay the only required ones.
- **Names.** Two papers use "SNAM". Use `SparseNAM` (Xu et al.) and `SplineNAM` (Luber et al.).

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
├── tests/
│   ├── conftest.py
│   ├── unit/             # mirrors src/xainam
│   └── integration/      # end-to-end training, checks against optional libraries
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
trainer = Trainer(loss=MSELoss(), penalties=[OutputPenalty(weight=0.01)])
trainer.fit(model, train_data, val_data)
model.center(train_data)
curves = shape_curves(model, train_data)
```

This is a sketch: names and signatures are settled in the PRs.

## 4. Roadmap

Each line is one branch and one pull request. PRs inside a phase are stacked when they depend on
each other. Every PR includes unit tests (100% coverage of the new code), docstrings with a
`pycon` example, and integration tests for anything patched.

### Phase 0: project setup

| PR | Content |
|----|---------|
| 0.1 | Fix leftovers in `pyproject.toml`: description, keywords, project URLs (`xainams` or `xai-nam`), `import-linter` layers, `nemoguardrails` warning filter |
| 0.2 | Add `tests/`, `tests/conftest.py` and the CI workflows described in `CLAUDE.md` |

`CLAUDE.md` also mentions `xainam.tensor` and `xainam.nested`, which this plan does not contain.
Update that section in 0.1.

### Phase 1: original NAM (first usable release)

| PR | Content |
|----|---------|
| 1.1 | Grouped linear layer, ExU, ReLU-n |
| 1.2 | MLP shape module |
| 1.3 | `AdditiveOutput`, `BaseAdditiveModel`, `NAM` with feature dropout |
| 1.4 | Synthetic data with known shape functions, scaling to [-1, 1] |
| 1.5 | Regression and binary losses, output penalty, weight decay |
| 1.6 | Trainer with early stopping, metrics |
| 1.7 | Ensemble of NAMs |
| 1.8 | Centering, shape curves, feature importance |
| 1.9 | Plots with data density, example script |
| 1.10 | Multitask NAM |

Done when: the NAM recovers the synthetic shape functions within a set tolerance, and the
California Housing test RMSE is close to the published 0.562 (same split protocol).

### Phase 2: scalability, interactions, sparsity

| PR | Content |
|----|---------|
| 2.1 | NBM (shared basis, basis dropout) |
| 2.2 | Higher-order terms in the base model, NA2M and NB2M |
| 2.3 | Pair screening and selection, heredity constraints |
| 2.4 | GAMI-Net (staged training, pruning, marginal clarity) |
| 2.5 | Sparse NAM (group lasso) |
| 2.6 | GRAND-SLAMIN style binary gates |
| 2.7 | SPAM (low-rank polynomials) |

### Phase 3: trustworthy explanations

| PR | Content |
|----|---------|
| 3.1 | Concurvity metric and regularizer |
| 3.2 | fANOVA purification of main effects and pairs |
| 3.3 | Missing values: indicator features and dedicated missing handling |
| 3.4 | Group importance for correlated features |
| 3.5 | Monotonicity penalty (MNAM) |

### Phase 4: uncertainty and distributions

| PR | Content |
|----|---------|
| 4.1 | NAMLSS (distributional regression) |
| 4.2 | Laplace approximation (LA-NAM) |
| 4.3 | Variational NAM (BayesNAM) |
| 4.4 | Evidential NAM (EviNAM) |

### Phase 5: further variants, by interest

Spline NAM, GP-NAM (random Fourier features), DNAMite (binned embeddings), NATT (transformer for
categorical features), HONAM, survival NAMs, ANOVA-TPNN, PatternGAM, NODE-GAM.

Phases 2, 3 and 4 only depend on phase 1 (3.2 also needs 2.2), so their order can change.

## 5. Testing and validation

- Unit tests: shapes and dtypes, additivity (`prediction == bias + contributions.sum(dim=1)`),
  isolation (changing feature `j` only changes the terms that contain `j`), grouped layers equal
  to the loop version, gradients flow to all used parameters, seeded determinism.
- Integration tests: short training on synthetic data recovers known functions.
- Benchmarks: California Housing and FICO-like regression, Credit Fraud and COMPAS
  classification. MIMIC-II needs credentialed access, so it is not a reference. Check the license
  and availability of each dataset before adding a loader.

## 6. Risks

| Risk | Mitigation |
|------|------------|
| ExU is unstable and sensitive to initialization | ReLU is the default in tests, ExU has its own recovery test on a jagged function |
| Published numbers are hard to reproduce | Record splits, seeds and hyperparameters in `benchmarks/` |
| Too many variants to maintain | A variant is added only if it reuses the base output and trainer |
| Recent papers may be imprecise in the review | Read the paper before each PR |

## 7. Open questions

The plan assumes the answer in brackets. Change it if needed.

1. Should the library offer a scikit-learn style `fit` / `predict` wrapper? (later, after phase 1)
2. Are categorical features needed in the first release? (no: one-hot in preprocessing)
3. Which matters most after the original NAM: scalability, interactions, trustworthiness or
   uncertainty? (the phase order above)
4. Should the package name stay `xainam` while the repository is `xai-nam`? (yes)
