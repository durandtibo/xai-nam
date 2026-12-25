# xai-nam

<p align="center">
    <a href="https://github.com/durandtibo/xai-nam/actions/workflows/ci.yaml">
        <img alt="CI" src="https://img.shields.io/github/actions/workflow/status/durandtibo/xai-nam/ci.yaml?branch=main&label=CI&logo=github"></a>
    <a href="https://codecov.io/gh/durandtibo/xai-nam">
        <img alt="Codecov" src="https://img.shields.io/codecov/c/github/durandtibo/xai-nam?logo=codecov"></a>
    <a href="https://opensource.org/licenses/BSD-3-Clause">
        <img alt="BSD-3-Clause" src="https://img.shields.io/badge/license-BSD--3--Clause-blue"></a>
</p>

PyTorch implementation of Neural Additive Models (NAMs).

A NAM predicts with a sum of one small neural network per feature, so the learned effect of each
feature can be read and plotted.

- [Documentation](https://durandtibo.github.io/xai-nam/)
- [Installation](https://durandtibo.github.io/xai-nam/get_started/)
- [License](LICENSE)

## Quick start

```pycon
>>> import torch
>>> from xainam.models import NAM
>>> model = NAM(num_features=3)
>>> model(torch.zeros(5, 3)).contributions.shape
torch.Size([5, 3, 1])

```

`xainam` is not published on PyPI yet:

```shell
uv pip install "xainam @ git+https://github.com/durandtibo/xai-nam.git"
```
