# Home

<p align="center">
    <a href="https://github.com/durandtibo/xai-nam/actions/workflows/ci.yaml">
        <img alt="CI" src="https://img.shields.io/github/actions/workflow/status/durandtibo/xai-nam/ci.yaml?branch=main&label=CI&logo=github"></a>
    <a href="https://codecov.io/gh/durandtibo/xai-nam">
        <img alt="Codecov" src="https://img.shields.io/codecov/c/github/durandtibo/xai-nam?logo=codecov"></a>
    <a href="https://opensource.org/licenses/BSD-3-Clause">
        <img alt="BSD-3-Clause" src="https://img.shields.io/badge/license-BSD--3--Clause-blue"></a>
</p>

## Overview

`xainam` is a PyTorch implementation of
[Neural Additive Models](https://arxiv.org/pdf/2004.13912) (NAMs, Agarwal et al., NeurIPS 2021).
A NAM predicts with a sum of one small neural network per feature, so the learned effect of each
feature can be read and plotted:

```text
prediction = bias + f_1(x_1) + f_2(x_2) + ... + f_n(x_n)
```

For a binary classification the prediction is a logit.

```pycon
>>> import torch
>>> from xainam.models import NAM
>>> model = NAM(num_features=3)
>>> output = model(torch.zeros(5, 3))
>>> output.prediction.shape  # (batch_size, num_outputs)
torch.Size([5, 1])
>>> output.contributions.shape  # (batch_size, num_terms, num_outputs)
torch.Size([5, 3, 1])

```

## Features

- **Models**: ensembles of models; main effects with `NAM`, `MultitaskNAM`, `NBM`, `SplineNAM`,
  `GPNAM`, `DNAMite`, `NATT` and `NODEGAM`; interactions with `NAM` and `NBM` (`pairs=`), `SPAM`,
  `HONAM`, `GrandSlamin` and `ANOVATPNN`; uncertainty with `BayesNAM` and `EviNAM`; survival
  analysis with `TimeNAM`. [Learn more](uguide/models.md)
- **Data**: `MinMaxScaler`, missing values, survival data and synthetic data with known shape
  functions.
  [Learn more](uguide/data.md)
- **Training**: a `fit` loop with losses, penalties and metrics, pair screening,
  pruning and the staged training of GAMI-Net.
  [Learn more](uguide/training.md)
- **Explanations**: shape curves and surfaces, in the units of the raw features, feature and group
  importance, purification of the pairs, PatternGAM, a Laplace approximation, plots and reports.
  [Learn more](uguide/explain.md)

## Datasets

:warning: The information that `xainam` gives about a dataset (its license, source, terms of use and
description) is provided for convenience only. It may be inaccurate, incomplete or out of date, and
it is not legal advice. The original source is the reference: before you use a dataset, read its
current license, terms and documentation, and make sure that they allow your use case. The datasets
belong to their respective owners and are not covered by the license of `xainam`.

The [datasets guide](uguide/datasets.md) lists the datasets and their sources.

## API stability

:warning: `xainam` is under active development and its API may change between releases.

## License

`xainam` is licensed under the BSD 3-Clause license, see
[LICENSE](https://github.com/durandtibo/xai-nam/blob/main/LICENSE).
