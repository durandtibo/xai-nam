r"""Contain the shape curves and surfaces of an additive model."""

from __future__ import annotations

__all__ = ["ShapeCurve", "ShapeSurface", "shape_curves", "shape_surfaces"]

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_isinstance

from xainam.data import validate_table_data
from xainam.models import AdditiveModel
from xainam.utils.batching import evaluate_batches
from xainam.utils.missing import compute_observed_range
from xainam.utils.mode import module_mode
from xainam.utils.validation import validate_feature_shape, validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from xainam.data import TableData


@dataclass(frozen=True)
class ShapeCurve:
    r"""Define the learned function of one feature.

    Attributes:
        feature: The index of the feature.
        x: The values of the feature, increasing, of shape
            ``(num_points,)``.
        y: The centered contribution at each value, of shape
            ``(num_points, num_outputs)``.
        missing_effect: The centered contribution when the feature is missing,
            of shape ``(num_outputs,)``, or ``None`` if the model does
            not handle it.
        std: The standard deviation of ``y`` over some samples of the
            model, of shape ``(num_points, num_outputs)``, or ``None``
            without samples (see ``shape_curves``).

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.explain import ShapeCurve
        >>> curve = ShapeCurve(feature=0, x=torch.linspace(0, 1, 5), y=torch.zeros(5, 1))
        >>> curve.y.shape
        torch.Size([5, 1])

        ```
    """

    feature: int
    x: torch.Tensor
    y: torch.Tensor
    missing_effect: torch.Tensor | None = None
    std: torch.Tensor | None = None


@dataclass(frozen=True)
class ShapeSurface:
    r"""Define the learned function of a pair of features.

    Attributes:
        features: The indices of the two features.
        x: The values of the first feature, increasing, of shape
            ``(num_points,)``.
        y: The values of the second feature, increasing, of shape
            ``(num_points,)``.
        z: The centered contribution at each pair of values, of shape
            ``(num_points, num_points, num_outputs)``. ``z[i, j]`` is
            the contribution at ``(x[i], y[j])``.
        x_missing_effect: The centered contribution when the first feature is
            missing, at each value of the second one (``y``), of shape
            ``(num_points, num_outputs)``, or ``None`` if the model does
            not handle it.
        y_missing_effect: The centered contribution when the second feature is
            missing, at each value of the first one (``x``), of shape
            ``(num_points, num_outputs)``, or ``None``.
        missing_effect: The centered contribution when both features are
            missing, of shape ``(num_outputs,)``, or ``None``.
        std: The standard deviation of ``z`` over some samples of the
            model, of shape ``(num_points, num_points, num_outputs)``,
            or ``None`` without samples (see ``shape_surfaces``).

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.explain import ShapeSurface
        >>> values = torch.linspace(0, 1, 5)
        >>> surface = ShapeSurface(features=(0, 1), x=values, y=values, z=torch.zeros(5, 5, 1))
        >>> surface.z.shape
        torch.Size([5, 5, 1])

        ```
    """

    features: tuple[int, int]
    x: torch.Tensor
    y: torch.Tensor
    z: torch.Tensor
    x_missing_effect: torch.Tensor | None = None
    y_missing_effect: torch.Tensor | None = None
    missing_effect: torch.Tensor | None = None
    std: torch.Tensor | None = None


@torch.no_grad()
def shape_curves(
    model: AdditiveModel,
    data: TableData,
    *,
    num_points: int = 100,
    batch_size: int = 4096,
    samples: Callable[..., torch.Tensor] | None = None,
) -> list[ShapeCurve]:
    r"""Compute the learned function of each main effect on a regular
    grid.

    The interaction terms of the model are skipped: see
    ``shape_surfaces`` for the pairs.

    The grid of a feature goes from its minimum to its maximum in
    ``data``, in the raw units that the model takes. Missing values (NaN)
    are ignored. The model is
    evaluated without dropout, and each curve is centered on ``data``, without its weights.
    If a feature is nullable, its curve also has the
    contribution of a missing value, centered in the same way.

    Args:
        model: The model.
        data: The data, usually the training data, with the schema of
            the model and at least one row.
        num_points: The number of points of each grid.
        batch_size: The number of rows evaluated at once.
        samples: A function that returns samples of the contributions of
            some rows, of shape
            ``(num_samples, num_rows, num_terms, num_outputs)``, such as
            ``Ensemble.member_contributions``,
            ``BayesNAM.sample_contributions`` or
            ``LaplaceApproximation.sample_contributions`` with
            ``functools.partial``. It gives the ``std`` of the results.
            It is called with the tensor of the features of ``data``
            followed by the rows of a grid, so that each sample is
            centered by its own mean over ``data``. The model is in
            evaluation mode during the call. The samples of all the rows
            are held in memory, so a subset of a large dataset can be
            passed as ``data``.
            ``None`` gives no ``std``.

    Returns:
        One curve per main effect, in the order of ``model.terms``.

    Raises:
        TypeError: if the model is not an additive model, if ``data`` is
            not a ``TableData``, or if ``batch_size`` or ``num_points`` is
            not an integer.
        ValueError: if ``batch_size`` is lower than 1,
            or if ``data`` does not have the schema of the model or has
            no row, if a feature has no observed value, if
            ``num_points`` is lower than 1, or if ``samples`` does not
            return a tensor of the expected shape.

    Example:
        ```pycon
        >>> from xainam.data import Schema, TableData
        >>> import torch
        >>> from xainam.explain import shape_curves
        >>> from xainam.models import NAM
        >>> from xainam.tasks import Regression
        >>> x = torch.rand(10, 3, generator=torch.Generator().manual_seed(0))
        >>> model = NAM(schema=Schema.numeric(3), task=Regression())
        >>> data = TableData(model.schema, x)
        >>> curves = shape_curves(model, data, num_points=5)
        >>> len(curves), curves[0].x.shape, curves[0].y.shape
        (3, torch.Size([5]), torch.Size([5, 1]))
        >>> from xainam.models import Ensemble
        >>> ensemble = Ensemble([NAM(schema=Schema.numeric(3), task=Regression()) for _ in range(4)])
        >>> curves = shape_curves(
        ...     ensemble, data, num_points=5, samples=ensemble.member_contributions
        ... )
        >>> curves[0].std.shape
        torch.Size([5, 1])

        ```
    """
    validate_isinstance(model, AdditiveModel, name="model")
    validate_table_data(data, model.schema)
    features = data.features
    grid = _compute_grid(model, features, num_points=num_points)
    means = model.compute_mean_contributions(data, batch_size=batch_size)
    # A main effect only depends on its own feature, so all the curves come from one grid.
    contributions = _evaluate_contributions(model, grid, batch_size=batch_size)
    contributions = (contributions - means).to(contributions.dtype)
    missing_effects = _compute_missing_effects(model, grid, means)
    std = (
        None
        if samples is None
        else _compute_std(model, samples, grid, features).to(contributions.dtype)
    )
    return [
        ShapeCurve(
            feature=term[0],
            x=grid[:, term[0]],
            y=contributions[:, i],
            missing_effect=missing_effects[i],
            std=None if std is None else std[:, i],
        )
        for i, term in enumerate(model.terms)
        if len(term) == 1
    ]


@torch.no_grad()
def shape_surfaces(
    model: AdditiveModel,
    data: TableData,
    *,
    terms: Sequence[Sequence[int]] | None = None,
    num_points: int = 50,
    batch_size: int = 4096,
    samples: Callable[..., torch.Tensor] | None = None,
) -> list[ShapeSurface]:
    r"""Compute the learned function of each pair of features on a
    regular grid.

    The grid of a feature goes from its minimum to its maximum in
    ``data``, in the raw units that the model takes, and the surface of a
    pair is evaluated on all the combinations of the two grids. Missing
    values (NaN) are ignored. The model is evaluated without dropout,
    and each surface is centered on ``data``, without its weights. The terms of other orders
    are skipped. If the model handles missing values, each surface also
    has the contributions when one or both of its features are missing,
    centered in the same way.

    Args:
        model: The model.
        data: The data, usually the training data, with the schema of
            the model and at least one row.
        terms: The pairs to compute, as pairs of feature indices in any
            order. ``None`` computes all the pairs of the model.
        num_points: The number of points of the grid of each feature.
        batch_size: The number of rows evaluated at once.
        samples: A function that returns samples of the contributions of
            some rows, of shape
            ``(num_samples, num_rows, num_terms, num_outputs)``, such as
            ``Ensemble.member_contributions``,
            ``BayesNAM.sample_contributions`` or
            ``LaplaceApproximation.sample_contributions`` with
            ``functools.partial``. It gives the ``std`` of the results.
            It is called with the tensor of the features of ``data``
            followed by the rows of a grid, so that each sample is
            centered by its own mean over ``data``. The model is in
            evaluation mode during the call. The samples of all the rows
            are held in memory, so a subset of a large dataset can be
            passed as ``data``.
            ``None`` gives no ``std``.

    Returns:
        One surface per pair, in the order of ``terms``, or of
            ``model.terms`` when ``terms`` is ``None``. The features of
            a surface are in the order of the term of the model.

    Raises:
        TypeError: if the model is not an additive model, if ``data`` is
            not a ``TableData``, or if ``batch_size`` or ``num_points`` is
            not an integer.
        ValueError: if ``batch_size`` is lower than 1,
            or if a term of ``terms`` is not a pair of the model,
            if ``data`` does not have the schema of the model or has no
            row, if a feature has no observed value, if ``num_points`` is
            lower than 1, or if ``samples`` does not return a tensor of
            the expected shape.

    Example:
        ```pycon
        >>> from xainam.data import Schema, TableData
        >>> import torch
        >>> from xainam.explain import shape_surfaces
        >>> from xainam.models import NAM
        >>> from xainam.tasks import Regression
        >>> x = torch.rand(10, 3, generator=torch.Generator().manual_seed(0))
        >>> model = NAM(schema=Schema.numeric(3), task=Regression(), pairs=[(0, 2)])
        >>> data = TableData(model.schema, x)
        >>> surfaces = shape_surfaces(model, data, num_points=5)
        >>> [surface.features for surface in surfaces], surfaces[0].z.shape
        ([(0, 2)], torch.Size([5, 5, 1]))

        ```
    """
    validate_isinstance(model, AdditiveModel, name="model")
    indices = _find_pairs(model.terms, terms)
    validate_table_data(data, model.schema)
    features = data.features
    grid = _compute_grid(model, features, num_points=num_points)
    means = model.compute_mean_contributions(data, batch_size=batch_size)
    surfaces = []
    for index in indices:
        first, second = model.terms[index]
        # The other features do not change the term, so they stay at their first value.
        inputs = grid[:1].repeat(num_points * num_points, 1)
        inputs[:, first] = grid[:, first].repeat_interleave(num_points)
        inputs[:, second] = grid[:, second].repeat(num_points)
        contributions = _evaluate_contributions(model, inputs, batch_size=batch_size)[:, index]
        z = (contributions - means[index]).to(contributions.dtype)
        std = None
        if samples is not None:
            std = _compute_std(model, samples, inputs, features)[:, index]
            std = std.reshape(num_points, num_points, -1).to(z.dtype)
        x_missing = _compute_missing_line(
            model, grid, index, means[index], missing_features=(first,), batch_size=batch_size
        )
        y_missing = _compute_missing_line(
            model, grid, index, means[index], missing_features=(second,), batch_size=batch_size
        )
        both = _compute_missing_line(
            model,
            grid[:1],
            index,
            means[index],
            missing_features=(first, second),
            batch_size=batch_size,
        )
        surfaces.append(
            ShapeSurface(
                features=(first, second),
                x=grid[:, first],
                y=grid[:, second],
                z=z.reshape(num_points, num_points, -1),
                x_missing_effect=x_missing,
                y_missing_effect=y_missing,
                missing_effect=None if both is None else both[0],
                std=std,
            )
        )
    return surfaces


def _evaluate_contributions(
    model: AdditiveModel, inputs: torch.Tensor, *, batch_size: int = 4096
) -> torch.Tensor:
    r"""Compute the contributions of rows built by an explanation, such as
    a grid, which are not the values of a dataset.

    Args:
        model: The model.
        inputs: The rows, of shape ``(num_rows, num_features)``, with NaN
            only in nullable features.
        batch_size: The number of rows evaluated at once.

    Returns:
        The contributions, on the device of ``inputs``.
    """
    return evaluate_batches(
        model, inputs, lambda batch: model(batch).contributions, batch_size=batch_size
    )


def _compute_std(
    model: AdditiveModel,
    samples: Callable[..., torch.Tensor],
    inputs: torch.Tensor,
    features: torch.Tensor,
) -> torch.Tensor:
    r"""Compute the standard deviation over some samples of the
    contributions of some rows, centered on the data.

    The data and the rows are given to ``samples`` in one call, so a
    random function uses the same draws for both. Each sample is
    centered by its own mean over the data.

    Args:
        model: The model, put in evaluation mode during the call.
        samples: The function that returns the samples, of shape
            ``(num_samples, num_rows, num_terms, num_outputs)``.
        inputs: The rows to evaluate, without missing values.
        features: The data.

    Returns:
        The standard deviations over the samples, of shape
            ``(len(inputs), num_terms, num_outputs)``, in at least
            ``float32``, on the device of ``features``.

    Raises:
        ValueError: if ``samples`` does not return a tensor of the
            expected shape.
    """
    rows = torch.cat([features, inputs])
    with module_mode(model):
        model.eval()
        values = samples(rows)
    expected = (len(rows), model.num_terms, model.num_outputs)
    if values.ndim != 4 or values.shape[1:] != expected:
        msg = (
            f"Expected samples of shape (num_samples, {expected[0]}, {expected[1]}, "
            f"{expected[2]}) but received {tuple(values.shape)}"
        )
        raise ValueError(msg)
    values = values.to(features.device, torch.promote_types(values.dtype, torch.float32))
    means = values[:, : len(features)].mean(dim=1, keepdim=True)
    return (values[:, len(features) :] - means).std(dim=0, correction=0)


def _compute_grid(model: AdditiveModel, features: torch.Tensor, *, num_points: int) -> torch.Tensor:
    r"""Compute the grid of each feature, from its minimum to its
    maximum.

    Args:
        model: The model.
        features: The features.
        num_points: The number of points of each grid.

    Returns:
        The grids, of shape ``(num_points, num_features)``.

    Raises:
        TypeError: if ``num_points`` is not an integer.
        ValueError: if ``features`` does not have the shape
            ``(num_samples, num_features)`` or has no sample, if a
            feature has no observed value, or if ``num_points`` is lower
            than 1.
    """
    validate_positive_int(num_points, name="num_points")
    validate_feature_shape(features, model.num_features, min_samples=1)
    steps = torch.linspace(0.0, 1.0, num_points, dtype=features.dtype, device=features.device)
    low, high = compute_observed_range(features)
    return low + steps[:, None] * (high - low)


def _compute_missing_effects(
    model: AdditiveModel, grid: torch.Tensor, means: torch.Tensor
) -> list[torch.Tensor | None]:
    r"""Compute the centered contribution of each term when its nullable
    features are missing.

    Args:
        model: The model.
        grid: The grids of the features, used for the shape, dtype and
            device of the input.
        means: The mean contribution of each term, of shape
            ``(num_terms, num_outputs)``.

    Returns:
        One tensor of shape ``(num_outputs,)`` per term, or ``None`` for
            a term without nullable feature.
    """
    nullable = set(model.schema.nullable)
    if not nullable:
        return [None] * model.num_terms
    inputs = grid[:1].clone()
    inputs[:, sorted(nullable)] = float("nan")
    contributions = _evaluate_contributions(model, inputs)[0]
    effects = (contributions - means).to(contributions.dtype)
    return [
        effects[i] if nullable.intersection(term) else None for i, term in enumerate(model.terms)
    ]


def _compute_missing_line(
    model: AdditiveModel,
    grid: torch.Tensor,
    index: int,
    mean: torch.Tensor,
    *,
    missing_features: tuple[int, ...],
    batch_size: int,
) -> torch.Tensor | None:
    r"""Compute the centered contribution of a term along a grid when
    some features are missing.

    Args:
        model: The model.
        grid: The grids of the features, of shape
            ``(num_points, num_features)``. It is not modified.
        index: The index of the term.
        mean: The mean contribution of the term, of shape
            ``(num_outputs,)``.
        missing_features: The features that are missing on all the rows.
        batch_size: The number of rows evaluated at once.

    Returns:
        The contributions, of shape ``(num_points, num_outputs)``, or
            ``None`` if one of these features is not nullable.
    """
    if not set(missing_features) <= set(model.schema.nullable):
        return None
    inputs = grid.clone()
    inputs[:, list(missing_features)] = float("nan")
    contributions = _evaluate_contributions(model, inputs, batch_size=batch_size)[:, index]
    return (contributions - mean).to(contributions.dtype)


def _find_pairs(
    model_terms: Sequence[tuple[int, ...]], terms: Sequence[Sequence[int]] | None
) -> list[int]:
    r"""Find the indices of the pairs among the terms of a model.

    Args:
        model_terms: The terms of the model.
        terms: The requested pairs, in any order of their features, or
            ``None`` for all the pairs of the model.

    Returns:
        The index of each pair in ``model_terms``.

    Raises:
        ValueError: if a requested term is not a pair of the model.
    """
    if terms is None:
        return [i for i, term in enumerate(model_terms) if len(term) == 2]
    pairs = {tuple(sorted(term)): i for i, term in enumerate(model_terms) if len(term) == 2}
    indices = []
    for term in terms:
        key = tuple(sorted(term))
        if key not in pairs:
            msg = f"{tuple(term)} is not a pair of the model, whose terms are {model_terms}"
            raise ValueError(msg)
        indices.append(pairs[key])
    return indices
