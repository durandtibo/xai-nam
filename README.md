# xai-nam

<p align="center">
    <a href="https://github.com/durandtibo/xai-nam/actions/workflows/ci.yaml">
        <img alt="CI" src="https://img.shields.io/github/actions/workflow/status/durandtibo/xai-nam/ci.yaml?branch=main&label=CI&logo=github"></a>
    <a href="https://github.com/durandtibo/xai-nam/actions/workflows/nightly-package.yaml">
        <img alt="Nightly Package Tests" src="https://img.shields.io/github/actions/workflow/status/durandtibo/xai-nam/nightly-package.yaml?label=nightly&logo=github"></a>
    <a href="https://codecov.io/gh/durandtibo/xai-nam">
        <img alt="Codecov" src="https://img.shields.io/codecov/c/github/durandtibo/xai-nam?logo=codecov"></a>
    <a href="https://durandtibo.github.io/xai-nam/">
        <img alt="Documentation (stable)" src="https://img.shields.io/badge/docs-stable-blue?logo=readthedocs&logoColor=white"></a>
    <br/>
    <a href="https://pypi.org/project/xainam/">
        <img alt="PyPI version" src="https://img.shields.io/pypi/v/xainam?logo=pypi&logoColor=white"></a>
    <a href="https://pypi.org/project/xainam/">
        <img alt="Python" src="https://img.shields.io/pypi/pyversions/xainam?logo=python&logoColor=white"></a>
    <a href="https://opensource.org/licenses/BSD-3-Clause">
        <img alt="BSD-3-Clause" src="https://img.shields.io/pypi/l/xainam"></a>
    <br/>
    <a href="https://github.com/astral-sh/ruff">
        <img alt="Ruff" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json"></a>
    <a href="https://google.github.io/styleguide/pyguide.html#s3.8-comments-and-docstrings">
        <img alt="Doc style: google" src="https://img.shields.io/badge/docstyle-google-3666d6"></a>
    <a href="https://scorecard.dev/viewer/?uri=github.com/durandtibo/xai-nam">
        <img alt="OpenSSF Scorecard" src="https://img.shields.io/ossf-scorecard/github.com/durandtibo/xai-nam?label=openssf%20scorecard"></a>
    <br/>
    <a href="https://pepy.tech/project/xainam">
        <img alt="Downloads" src="https://img.shields.io/pepy/dt/xainam"></a>
    <a href="https://pepy.tech/project/xainam">
        <img alt="Monthly downloads" src="https://img.shields.io/pepy/dm/xainam"></a>
    <a href="https://github.com/durandtibo/xai-nam/stargazers">
        <img alt="GitHub stars" src="https://img.shields.io/github/stars/durandtibo/xai-nam?logo=github"></a>
</p>

## Overview

`xainam` is a PyTorch implementation of [Neural Additive Models](https://arxiv.org/pdf/2004.13912)
(NAMs, Agarwal et al., NeurIPS 2021). A NAM predicts with a sum of one small neural network per
feature, so the learned effect of each feature can be read and plotted:

```text
prediction = bias + f_1(x_1) + f_2(x_2) + ... + f_n(x_n)
```

**Quick links:**

- [Documentation](https://durandtibo.github.io/xai-nam/)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Features](#features)
- [Contributing](#contributing)
- [License](#license)

## Features

| What                  | Tools                                                                                                         |
| --------------------- | ------------------------------------------------------------------------------------------------------------- |
| Main effects          | `NAM` (ReLU or ExU), `NBM` (shared basis), `SplineNAM`, `GPNAM`, `DNAMite`, `NATT`, `NODEGAM`, `MultitaskNAM` |
| Pairwise interactions | `NAM` and `NBM` with `pairs=`, `SPAM` (low rank), `HONAM` (any order), `GrandSlamin` (gates on the terms)     |
| Choosing the terms    | FAST screening with heredity, pruning, group lasso, GAMI-Net training                                         |
| Training              | `fit` loop, losses, penalties, metrics, ensembles                                                             |
| Correlated features   | concurvity metric and penalty, group importance                                                               |
| Identifiability       | functional ANOVA purification of the pairs, `ANOVATPNN`                                                       |
| Shape constraints     | monotonicity penalty                                                                                          |
| Uncertainty           | distributional regression (NAMLSS), LA-NAM, `BayesNAM`, `EviNAM`                                              |
| Data                  | `MinMaxScaler`, synthetic data with known shape functions                                                     |
| Survival              | Cox partial likelihood (CoxNAM), `TimeNAM`, IPCW Brier loss                                                   |
| Missing values        | indicator features, or a learned contribution per term                                                        |
| Explanations          | shape curves and surfaces in raw units, feature importance, PatternGAM, plots, `rich` reports                 |

## Installation

`xainam` requires Python 3.11 or higher and PyTorch 2.10 or higher. It is not published on PyPI yet,
so install it from the repository:

```shell
uv pip install "xainam @ git+https://github.com/durandtibo/xai-nam.git"
```

The `matplotlib` extra adds the plots:

```shell
uv pip install "xainam[matplotlib] @ git+https://github.com/durandtibo/xai-nam.git"
```

See [Get Started](https://durandtibo.github.io/xai-nam/get_started/) for more details.

## Quick start

Train a NAM, then explain it on the training data:

```pycon
>>> import torch
>>> from xainam.data import make_additive_data
>>> from xainam.explain import feature_importance, shape_curves
>>> from xainam.losses import MSELoss
>>> from xainam.models import NAM
>>> data = make_additive_data(256, generator=torch.Generator().manual_seed(0))
>>> model = NAM(num_features=5, hidden_sizes=(16, 16))
>>> loss = MSELoss()
>>> optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
>>> for _ in range(20):
...     optimizer.zero_grad()
...     loss(model(data.features).prediction, data.targets).backward()
...     optimizer.step()
>>> feature_importance(model, data.features).shape  # (num_terms, num_outputs)
torch.Size([5, 1])
>>> curves = shape_curves(model, data.features, num_points=50)
>>> curves[0].y.shape  # (num_points, num_outputs)
torch.Size([50, 1])

```

`xainam.plot.plot_shape_curves` draws the curves (it needs the `matplotlib` extra). The script
[`examples/nam_synthetic.py`](examples/nam_synthetic.py) trains a NAM with `fit` and saves the plot.

The user guides cover the [models](https://durandtibo.github.io/xai-nam/uguide/models/), the
[data](https://durandtibo.github.io/xai-nam/uguide/data/), the
[training](https://durandtibo.github.io/xai-nam/uguide/training/) and the
[explanations](https://durandtibo.github.io/xai-nam/uguide/explain/).

## Datasets

:warning: The information that `xainam` gives about a dataset (its license, source, terms of use and
description) is provided for convenience only. It may be inaccurate, incomplete or out of date, and
it is not legal advice. The original source is the reference: before you use a dataset, read its
current license, terms and documentation, and make sure that they allow your use case. The datasets
belong to their respective owners and are not covered by the license of `xainam`.

The [datasets guide](https://durandtibo.github.io/xai-nam/uguide/datasets/) lists the
datasets and their sources.

## API stability

:warning: `xainam` is under active development and its API may change between releases.

## Contributing

The [development guide](https://durandtibo.github.io/xai-nam/dev/development/) explains how to set
up the project and run the tests, and the
[architecture page](https://durandtibo.github.io/xai-nam/dev/architecture/) how it is organized.

## License

`xainam` is licensed under the BSD 3-Clause license, see [LICENSE](LICENSE).
