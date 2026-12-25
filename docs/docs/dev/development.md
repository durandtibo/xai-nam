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

`inv env.install` does the same installation with the `dev` and `docs` groups. The property-based
tests also need the `property` group:

```shell
inv env.install --groups dev,docs,property
```

## Tasks

The tasks are predefined by [`invoke-tasklib`](https://github.com/durandtibo/invoke-tasklib).
`inv --list` shows all of them.

| Task                     | Command                 |
| ------------------------ | ----------------------- |
| Unit tests               | `inv test.unit --cov`   |
| Integration tests        | `inv test.integration`  |
| Doctests (code and docs) | `inv test.doctest`      |
| Lint                     | `inv lint.check-python` |
| Format                   | `inv format.fix-python` |
| Type check               | `ty check`              |
| Import layering          | `lint-imports`          |
| Serve the documentation  | `inv doc.serve`         |
| Build the documentation  | `inv doc.build`         |

## Documentation

The documentation is in `docs/`. The `pycon` blocks of the Markdown files are run by
`inv test.doctest`. `inv doc.build` fails on any warning, for example a broken link.

The CI builds the documentation on every pull request. The development version is published on every
push to `main`, and the stable one on a version tag.
