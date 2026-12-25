# Data

:book: This page describes the `xainam.data` package.

## Scaling the features

`MinMaxScaler` scales each feature linearly to `[-1, 1]` by default, as in the paper. Fit it on the
training data. It is a `torch.nn.Module`, so its statistics are saved in the `state_dict`.

```pycon
>>> import torch
>>> from xainam.data import MinMaxScaler
>>> scaler = MinMaxScaler(2).fit(torch.tensor([[0.0, 10.0], [4.0, 30.0]]))
>>> scaled = scaler(torch.tensor([[2.0, 10.0]]))
>>> scaled
tensor([[ 0., -1.]])
>>> scaler.inverse_transform(scaled)
tensor([[ 2., 10.]])

```

## Synthetic data

`make_additive_data` creates a regression dataset whose target is a sum of known functions of the
features plus Gaussian noise. It can be used to check that a model recovers these functions.

```pycon
>>> import torch
>>> from xainam.data import SHAPE_FUNCTIONS, make_additive_data
>>> sorted(SHAPE_FUNCTIONS)
['jagged', 'linear', 'quadratic', 'sine', 'zero']
>>> data = make_additive_data(100, generator=torch.Generator().manual_seed(0))
>>> data.names
('linear', 'quadratic', 'sine', 'jagged', 'zero')
>>> data.features.shape, data.targets.shape
(torch.Size([100, 5]), torch.Size([100, 1]))

```
