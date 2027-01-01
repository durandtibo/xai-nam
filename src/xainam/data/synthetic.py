r"""Contain synthetic data with known shape functions, used to check
that a model recovers them."""

from __future__ import annotations

__all__ = [
    "SHAPE_FUNCTIONS",
    "add_missing_values",
    "add_noise_features",
    "make_additive_data",
    "make_multitask_data",
    "make_seasonal_data",
    "make_sensitivity_data",
]

import itertools
import math
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_ge, validate_in

from xainam.data.schema import Numeric, Schema
from xainam.data.table import TableData
from xainam.utils.validation import validate_positive_int, validate_probability

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence


def _linear(x: torch.Tensor) -> torch.Tensor:
    r"""Return ``x``.

    Args:
        x: The values of the feature.

    Returns:
        The values of the function.
    """
    return x.clone()


def _quadratic(x: torch.Tensor) -> torch.Tensor:
    r"""Return ``x ** 2``.

    Args:
        x: The values of the feature.

    Returns:
        The values of the function.
    """
    return x.square()


def _sine(x: torch.Tensor) -> torch.Tensor:
    r"""Return ``sin(pi * x)``.

    Args:
        x: The values of the feature.

    Returns:
        The values of the function.
    """
    return torch.sin(math.pi * x)


def _jagged(x: torch.Tensor) -> torch.Tensor:
    r"""Return a square wave that jumps between -1 and 1 every 0.25.

    Args:
        x: The values of the feature.

    Returns:
        The values of the function.
    """
    return torch.floor(4.0 * x).remainder(2.0) * 2.0 - 1.0


def _zero(x: torch.Tensor) -> torch.Tensor:
    r"""Return zero, for a feature that has no effect on the target.

    Args:
        x: The values of the feature.

    Returns:
        The values of the function.
    """
    return torch.zeros_like(x)


SHAPE_FUNCTIONS: Mapping[str, Callable[[torch.Tensor], torch.Tensor]] = MappingProxyType(
    {
        "linear": _linear,
        "quadratic": _quadratic,
        "sine": _sine,
        "jagged": _jagged,
        "zero": _zero,
    }
)
r"""The known shape functions, by name."""


def _numeric_schema(names: Sequence[str]) -> Schema:
    r"""Build the schema of numerical features with some names.

    Args:
        names: The names of the features. A repeated name gets the
            number of its repetition, for example ``zero_1``.

    Returns:
        The schema.

    Raises:
        ValueError: if ``names`` is empty.
    """
    counts: dict[str, int] = {}
    unique = []
    for name in names:
        count = counts.get(name, 0)
        counts[name] = count + 1
        unique.append(f"{name}_{count}" if count else name)
    return Schema(tuple(Numeric(name) for name in unique))


def make_additive_data(
    num_samples: int,
    *,
    names: Sequence[str] = ("linear", "quadratic", "sine", "jagged", "zero"),
    noise_std: float = 0.1,
    generator: torch.Generator | None = None,
) -> TableData:
    r"""Create a regression dataset whose target is a sum of known
    functions of the features, plus Gaussian noise.

    Args:
        num_samples: The number of samples.
        names: The name of the shape function of each feature, among the
            keys of ``SHAPE_FUNCTIONS``. It is the name of the feature in
            the schema, with a number for a repetition (``zero_1``).
        noise_std: The standard deviation of the noise.
        generator: The random number generator.

    Returns:
        The dataset, with the ground truth ``contributions``. The
            features are named after their shape functions.

    Raises:
        TypeError: if ``num_samples`` is not an integer.
        ValueError: if ``num_samples`` is lower than 1, if ``names`` is
            empty or has an unknown name, or if ``noise_std`` is
            negative or not finite.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.data.synthetic import make_additive_data
        >>> data = make_additive_data(100, generator=torch.Generator().manual_seed(0))
        >>> data.features.shape, data.target.shape
        (torch.Size([100, 5]), torch.Size([100, 1]))

        ```
    """
    validate_positive_int(num_samples, name="num_samples")
    if not names:
        msg = "names must not be empty"
        raise ValueError(msg)
    for name in names:
        validate_in(name, tuple(SHAPE_FUNCTIONS), name="names")
    validate_finite(noise_std, name="noise_std")
    validate_ge(noise_std, 0.0, name="noise_std")

    features = torch.rand(num_samples, len(names), generator=generator) * 2.0 - 1.0
    contributions = torch.stack(
        [SHAPE_FUNCTIONS[name](features[:, i]) for i, name in enumerate(names)], dim=1
    ).unsqueeze(-1)
    noise = torch.randn(num_samples, 1, generator=generator) * noise_std
    return TableData(
        schema=_numeric_schema(names),
        features=features,
        target=contributions.sum(dim=1) + noise,
        contributions=contributions,
    )


def make_seasonal_data(
    num_samples: int,
    *,
    noise_std: float = 0.0,
    generator: torch.Generator | None = None,
) -> TableData:
    r"""Create an hourly time series that is the sum of a daily and a
    weekly step function, plus Gaussian noise.

    This is the series of Figure 1 of "Curve your Enthusiasm: Concurvity
    Regularization in Differentiable Generalized Additive Models"
    (Siems et al., NeurIPS 2023). Sample ``i`` is the hour ``i``, and
    sample 0 is a Monday at 00:00. The series is 1 on the weekend, plus
    0.5 from 09:00 to 17:00 included, standardized with its mean and
    standard deviation over a whole week. Each contribution has a mean
    of 0 over a whole week.

    The two features are the position in the day and in the week, both
    mapped to ``[-1, 1)``. The second one determines the first one, so
    a model can move a daily effect from one term to the other without
    changing its predictions (concurvity).

    Args:
        num_samples: The number of hours. The paper uses 5000.
        noise_std: The standard deviation of the noise. The paper uses
            no noise.
        generator: The random number generator of the noise.

    Returns:
        The dataset, with the samples in chronological order and the
            ground truth ``contributions``. The features are named
            ``"daily"`` and ``"weekly"``.

    Raises:
        TypeError: if ``num_samples`` is not an integer.
        ValueError: if ``num_samples`` is lower than 1, or if
            ``noise_std`` is negative or not finite.

    Example:
        ```pycon
        >>> from xainam.data.synthetic import make_seasonal_data
        >>> data = make_seasonal_data(168)
        >>> data.features.shape, data.target.shape
        (torch.Size([168, 2]), torch.Size([168, 1]))
        >>> data.schema.names
        ('daily', 'weekly')

        ```
    """
    validate_positive_int(num_samples, name="num_samples")
    validate_finite(noise_std, name="noise_std")
    validate_ge(noise_std, 0.0, name="noise_std")

    hour_of_week = torch.arange(num_samples) % 168
    hour_of_day = hour_of_week % 24
    features = torch.stack([hour_of_day / 12.0 - 1.0, hour_of_week / 84.0 - 1.0], dim=1)

    daytime = ((hour_of_day >= 9) & (hour_of_day <= 17)).float()
    weekend = (hour_of_week >= 5 * 24).float()
    # 9 of the 24 hours are in the daytime, and 2 of the 7 days are in the weekend.
    std = math.sqrt(0.5**2 * (9 / 24) * (15 / 24) + (2 / 7) * (5 / 7))
    daily = (0.5 * daytime - 0.5 * 9 / 24) / std
    weekly = (weekend - 2 / 7) / std
    contributions = torch.stack([daily, weekly], dim=1).unsqueeze(-1)
    noise = torch.randn(num_samples, 1, generator=generator) * noise_std
    return TableData(
        schema=_numeric_schema(("daily", "weekly")),
        features=features,
        target=contributions.sum(dim=1) + noise,
        contributions=contributions,
    )


def make_sensitivity_data(
    num_samples: int,
    *,
    noise_std: float = 0.1,
    generator: torch.Generator | None = None,
) -> TableData:
    r"""Create the regression dataset of the simulation of "Sensitivity
    based Neural Networks Explanations" (Horel et al., 2018, section 3).

    The five features are independent standard Gaussian variables, and
    the target is ``cos(x1) + sin(x2) + 2 * x3 + x4 + x5 / 100`` plus
    Gaussian noise. ``x3`` is twice as important as ``x4``, and ``x5``
    has almost no effect. The contributions are the five terms of the
    sum, which are not centered: the mean of ``cos(x1)`` is not 0.

    Args:
        num_samples: The number of samples. The paper uses 10000, and
            trains on 85% of them.
        noise_std: The standard deviation of the noise. The paper uses
            a noise of variance 0.01.
        generator: The random number generator.

    Returns:
        The dataset, with the ground truth ``contributions``. The
            features are named after their terms.

    Raises:
        TypeError: if ``num_samples`` is not an integer.
        ValueError: if ``num_samples`` is lower than 1, or if
            ``noise_std`` is negative or not finite.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.data.synthetic import make_sensitivity_data
        >>> data = make_sensitivity_data(100, generator=torch.Generator().manual_seed(0))
        >>> data.features.shape, data.target.shape
        (torch.Size([100, 5]), torch.Size([100, 1]))
        >>> data.schema.names
        ('cos', 'sin', '2x', 'x', 'x/100')

        ```
    """
    validate_positive_int(num_samples, name="num_samples")
    validate_finite(noise_std, name="noise_std")
    validate_ge(noise_std, 0.0, name="noise_std")

    features = torch.randn(num_samples, 5, generator=generator)
    x1, x2, x3, x4, x5 = features.unbind(dim=1)
    contributions = torch.stack(
        [torch.cos(x1), torch.sin(x2), 2.0 * x3, x4, x5 / 100.0], dim=1
    ).unsqueeze(-1)
    noise = torch.randn(num_samples, 1, generator=generator) * noise_std
    return TableData(
        schema=_numeric_schema(("cos", "sin", "2x", "x", "x/100")),
        features=features,
        target=contributions.sum(dim=1) + noise,
        contributions=contributions,
    )


def make_multitask_data(
    num_samples: int,
    *,
    noise_std: float = 5 / 6,
    generator: torch.Generator | None = None,
) -> TableData:
    r"""Create the synthetic multitask regression dataset of the Neural
    Additive Models paper (Agarwal et al., sections 4.2.1 and A.8.1 of
    https://arxiv.org/pdf/2004.13912).

    The three features are uniform in ``[-1, 1)``. The 6 tasks share
    the same functions of the first two features, and differ in the
    function of the third one:

    - task 0: ``f(x0) + g(x1) + h(x2)``
    - task 1: ``f(x0) + g(x1) + i(x2)``
    - task 2: ``f(x0) + g(x1) - h(x2)``
    - task 3: ``f(x0) + g(x1) - i(x2)``
    - task 4: ``f(x0) + g(x1) + (h(x2) + i(x2))``
    - task 5: ``f(x0) + g(x1) - (h(x2) + i(x2))``

    with ``f(x) = log(100 x + 101) / 3``,
    ``g(x) = -4 / 3 * exp(-4 |x|)``, ``h(x) = sin(10 x)`` and
    ``i(x) = cos(15 x)``. Independent Gaussian noise is added to each
    target.

    The order of the tasks is the one of the equations of section 4.2.1.
    The figures of the paper number tasks 2 to 4 differently.

    The paper trains on 2500 samples and tests on 10000 samples.

    Args:
        num_samples: The number of samples.
        noise_std: The standard deviation of the noise. The paper writes
            the noise ``N(0, 5/6)``. ``5 / 6`` is read as the standard
            deviation: a variance of ``5 / 6`` would be larger than the
            test errors reported in the paper.
        generator: The random number generator.

    Returns:
        The dataset, with 3 features and 6 outputs. The contributions are
            not centered. The features are named after their kind of
            function. The targets are the columns of the tasks 0 to 5.

    Raises:
        TypeError: if ``num_samples`` is not an integer.
        ValueError: if ``num_samples`` is lower than 1, or if
            ``noise_std`` is negative or not finite.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.data.synthetic import make_multitask_data
        >>> data = make_multitask_data(12500, generator=torch.Generator().manual_seed(0))
        >>> train, test = data.split([2500, 10000])
        >>> train.features.shape, train.target.shape
        (torch.Size([2500, 3]), torch.Size([2500, 6]))
        >>> train.contributions.shape
        torch.Size([2500, 3, 6])

        ```
    """
    validate_positive_int(num_samples, name="num_samples")
    validate_finite(noise_std, name="noise_std")
    validate_ge(noise_std, 0.0, name="noise_std")

    features = torch.rand(num_samples, 3, generator=generator) * 2.0 - 1.0
    x0, x1, x2 = features.unbind(dim=1)
    f = torch.log(100.0 * x0 + 101.0) / 3.0
    g = -4.0 / 3.0 * torch.exp(-4.0 * x1.abs())
    h = torch.sin(10.0 * x2)
    i = torch.cos(15.0 * x2)
    third = torch.stack([h, i, -h, -i, h + i, -(h + i)], dim=1)
    contributions = torch.stack(
        [f.unsqueeze(1).expand_as(third), g.unsqueeze(1).expand_as(third), third], dim=1
    )
    noise = torch.randn(num_samples, 6, generator=generator) * noise_std
    return TableData(
        schema=_numeric_schema(("log", "exp", "periodic")),
        features=features,
        target=contributions.sum(dim=1) + noise,
        contributions=contributions,
    )


def _noise_names(names: Sequence[str], num_names: int) -> tuple[str, ...]:
    r"""Return names for noise features that are not already used.

    Args:
        names: The names that are already used.
        num_names: The number of names to return.

    Returns:
        The first ``num_names`` names of ``noise_0``, ``noise_1``, ...
            that are not in ``names``.
    """
    used = set(names)
    candidates = (f"noise_{i}" for i in itertools.count())
    return tuple(itertools.islice((name for name in candidates if name not in used), num_names))


def add_noise_features(
    data: TableData,
    num_features: int,
    *,
    generator: torch.Generator | None = None,
) -> TableData:
    r"""Add random features that have no effect on the target, to check
    that a model learns that they are not important.

    The new features are uniform in ``[-1, 1)``, independent of the
    other features and of the targets. They are added after the existing
    features and are named ``"noise_0"``, ``"noise_1"``, ..., skipping
    the names that are already used. If ``data`` has ``contributions``,
    the ones of the new features are zero.

    Args:
        data: The dataset. It is not modified.
        num_features: The number of features to add.
        generator: The random number generator, on the CPU.

    Returns:
        A new dataset with the same targets, on the device of ``data``.

    Raises:
        TypeError: if ``num_features`` is not an integer.
        ValueError: if ``num_features`` is lower than 1.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.data.synthetic import add_noise_features, make_additive_data
        >>> data = make_additive_data(10, names=("linear",))
        >>> data = add_noise_features(data, 2, generator=torch.Generator().manual_seed(0))
        >>> data.schema.names
        ('linear', 'noise_0', 'noise_1')
        >>> data.features.shape, data.contributions.shape
        (torch.Size([10, 3]), torch.Size([10, 3, 1]))

        ```
    """
    validate_positive_int(num_features, name="num_features")
    num_samples = data.features.shape[0]
    noise = torch.rand(num_samples, num_features, generator=generator) * 2.0 - 1.0
    contributions = data.contributions
    if contributions is not None:
        zeros = contributions.new_zeros(num_samples, num_features, contributions.shape[2])
        contributions = torch.cat([contributions, zeros], dim=1)
    return replace(
        data,
        schema=Schema(
            tuple(data.schema)
            + tuple(Numeric(name) for name in _noise_names(data.schema.names, num_features))
        ),
        features=torch.cat([data.features, noise.to(data.features)], dim=1),
        target=None if data.target is None else data.target.clone(),
        weight=None if data.weight is None else data.weight.clone(),
        contributions=contributions,
    )


def add_missing_values(
    data: TableData,
    *,
    rate: float,
    generator: torch.Generator | None = None,
) -> TableData:
    r"""Remove feature values at random, to check how a model handles
    missing values.

    Each value is removed with probability ``rate``, independently of
    all the values: the values are missing completely at random. A
    removed value is NaN in the features. The values that are already
    missing stay missing.

    All the features of the new schema are nullable, whatever was
    removed, so the parts of a dataset have the same schema.

    The ``targets`` and ``contributions`` do not change: they come from
    the true values, as an outcome that depends on a value that was not
    recorded. A comparison of the contributions of a model with the true
    ones must therefore skip the missing positions.

    Args:
        data: The dataset. It is not modified.
        rate: The probability that a value is removed, in ``[0, 1)``.
        generator: The random number generator, on the CPU.

    Returns:
        A new dataset with NaN at the removed values, on the device of ``data``.

    Raises:
        ValueError: if ``rate`` is not in ``[0, 1)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.data.synthetic import add_missing_values, make_additive_data
        >>> generator = torch.Generator().manual_seed(0)
        >>> data = make_additive_data(100, generator=generator)
        >>> data = add_missing_values(data, rate=0.2, generator=generator)
        >>> bool(data.features.isnan().any())
        True

        ```
    """
    validate_probability(rate, name="rate")
    removed = torch.rand(data.features.shape, generator=generator) < rate
    removed = removed.to(data.features.device)
    contributions = data.contributions
    return replace(
        data,
        schema=Schema(tuple(replace(feature, nullable=True) for feature in data.schema)),
        features=torch.where(removed, torch.nan, data.features),
        target=None if data.target is None else data.target.clone(),
        weight=None if data.weight is None else data.weight.clone(),
        contributions=None if contributions is None else contributions.clone(),
    )
