# Get Started

`xainam` requires Python 3.11 or higher and PyTorch 2.10 or higher. We recommend installing it in a
[virtual environment](https://packaging.python.org/guides/installing-using-pip-and-virtual-environments/).

## Installation

`xainam` is not published on PyPI yet, so install it from the GitHub repository with
[`uv`](https://docs.astral.sh/uv/) or `pip`:

```shell
uv pip install "xainam @ git+https://github.com/durandtibo/xai-nam.git"
```

The optional dependencies are installed with extras:

| Extra        | Needed for    |
| ------------ | ------------- |
| `datasets`   | `TableData.from_frame` |
| `matplotlib` | `xainam.plot` |

```shell
uv pip install "xainam[matplotlib] @ git+https://github.com/durandtibo/xai-nam.git"
```

`polars`, a dependency of the `datasets` extra, has no wheel for the free-threaded Python.

## First steps

Read the importance of each feature on the data. The model below is
not trained: see [Training](uguide/training.md).

```pycon
>>> from xainam.data import Schema, TableData
>>> import torch
>>> from xainam.explain import feature_importance
>>> from xainam.models import NAM
>>> from xainam.tasks import Regression
>>> features = torch.rand(100, 3, generator=torch.Generator().manual_seed(0))
>>> data = TableData(Schema.numeric(3), features)
>>> model = NAM(schema=Schema.numeric(3), task=Regression())
>>> feature_importance(model, data).shape  # (num_terms, num_outputs)
torch.Size([3, 1])

```

The script
[`examples/nam_synthetic.py`](https://github.com/durandtibo/xai-nam/blob/main/examples/nam_synthetic.py)
trains a NAM on synthetic data and plots its shape curves.

The script
[`examples/nam_quickstart.py`](https://github.com/durandtibo/xai-nam/blob/main/examples/nam_quickstart.py)
is a quick check that the installation works: it trains a small NAM in a few seconds on the CPU and
fails if the NAM does not recover the shape functions of the data.

## Installing from source

```shell
git clone https://github.com/durandtibo/xai-nam.git
cd xai-nam
uv venv
source .venv/bin/activate
uv sync --all-extras --group dev
inv test.unit
```
