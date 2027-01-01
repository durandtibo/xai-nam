# Development Guide

## Prerequisites

- Python 3.11 or higher
- [`uv`](https://docs.astral.sh/uv/) for dependency management
- Git

## Setup

```shell
git clone https://github.com/durandtibo/xai-nam.git
cd xai-nam
uv venv
source .venv/bin/activate
uv sync --all-extras --group dev
pre-commit install
```

`inv env.install` does the same installation with the `dev`, `docs` and `property` groups (see
`invoke.yaml`). The `property` group is needed by the property-based tests of `tests/properties`. Use
`--groups` to choose other groups:

```shell
inv env.install --groups dev
```

## Tasks

The tasks are predefined by [`invoke-tasklib`](https://github.com/durandtibo/invoke-tasklib).
`inv --list` shows all of them.

| Task                     | Command                     |
| ------------------------ | --------------------------- |
| Unit tests               | `inv test.unit --cov`       |
| Integration tests        | `inv test.integration`      |
| Doctests (code and docs) | `inv test.doctest`          |
| Property-based tests     | `pytest tests/properties`   |
| Benchmarks               | `inv test.benchmark`        |
| Import time benchmarks   | `inv test.benchmark-import` |
| Lint                     | `inv lint.check-python`     |
| Format                   | `inv format.fix-python`     |
| Type check               | `ty check`                  |
| Import layering          | `lint-imports`              |
| Serve the documentation  | `inv doc.serve`             |
| Build the documentation  | `inv doc.build`             |

## Tests

| Folder              | Content                                                             |
| ------------------- | ------------------------------------------------------------------- |
| `tests/unit`        | one file per module of `src`, mirroring the source tree             |
| `tests/integration` | tests of several modules together and contracts of `tests/registry` |
| `tests/properties`  | property-based tests with `hypothesis`                              |
| `tests/examples`    | tests that run the scripts of `examples/`                           |
| `tests/benchmarks`  | performance benchmarks, skipped by a plain `pytest`                 |
| `tests/package`     | checks of the installed package                                     |

## Documentation

The documentation is in `docs/`. The `pycon` blocks of the Markdown files are run by
`inv test.doctest`. `inv doc.build` fails on any warning, for example a broken link.

The CI builds the documentation on every pull request. The development version is published on every
push to `main`, and the stable one on a version tag.

## Testing that a module trains

`xainam.testing` checks that the loss of a module decreases after some optimization steps. It takes
a layer that returns a tensor or an additive model, whose prediction is compared to the target.

```pycon
>>> from xainam.data import Schema
>>> import torch
>>> from torch import nn
>>> from xainam.models import NAM
>>> from xainam.testing import is_loss_decreasing_with_adam
>>> from xainam.tasks import Regression
>>> _ = torch.manual_seed(0)
>>> is_loss_decreasing_with_adam(
...     module=NAM(schema=Schema.numeric(3), task=Regression(), hidden_sizes=(8,)),
...     criterion=nn.MSELoss(),
...     features=torch.rand(16, 3),
...     target=torch.rand(16, 1),
...     lr=0.01,
...     n_iterations=10,
... )
True

```

`tests/integration/modules/test_training.py` applies this check to every case of `tests/registry.py`,
so a new layer or model is covered once it is registered.
