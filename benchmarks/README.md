# Benchmarks

Scripts that reproduce published results. They are run by hand, not in CI.

## California Housing

```shell
python benchmarks/california_housing.py
```

It needs the `benchmarks` dependency group and the `datasets` extra
(`uv sync --group benchmarks --extra datasets`). The protocol and hyperparameters are in the
docstring of the script. The tolerance (test RMSE within 0.02 of the published value) was fixed
before the first run.

| Source                       | Test RMSE     |
| ---------------------------- | ------------- |
| Paper (Table 1)              | 0.562 ± 0.007 |
| This library, run 2026-12-24 | 0.592 ± 0.018 |

**Result: not reproduced.** The mean is 0.030 above the published value. Per fold: 0.607, 0.602,
0.600, 0.563 and 0.588 (CPU, each fold in its own process, `torch` 2.16.0).

Known differences from the reference code, none of them tested as the cause:

- the layers use the initialization of `torch.nn.Linear`, not Glorot uniform, and the first layer
  is a standard linear layer instead of `relu(w * (x - c))`;
- the features are scaled with the statistics of the training folds only, not of the whole data;
- the intercept is not included in the weight decay.
