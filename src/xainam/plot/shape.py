r"""Contain the plots of the shape curves and surfaces."""

from __future__ import annotations

__all__ = ["plot_shape_curves", "plot_shape_surfaces"]

import importlib
import math
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_isinstance

from xainam.explain import shape_curves, shape_surfaces
from xainam.models import AdditiveModel
from xainam.utils.imports import check_matplotlib
from xainam.utils.validation import (
    validate_feature_names,
    validate_positive_int,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from matplotlib.figure import Figure

    from xainam.utils.capabilities import HasInverseTransform

_NUM_COLUMNS = 3


def plot_shape_curves(
    model: AdditiveModel,
    features: torch.Tensor,
    *,
    feature_names: Sequence[str] | None = None,
    num_points: int = 100,
    num_bins: int = 25,
    scaler: HasInverseTransform | None = None,
    batch_size: int = 4096,
    missing: torch.Tensor | None = None,
    samples: Callable[..., torch.Tensor] | None = None,
) -> Figure:
    r"""Plot the learned function of each feature over the density of the
    data, as in the Neural Additive Models paper.

    Each panel shows the contribution, centered on ``features``, of a feature, one line
    per output. The red shading behind the curve is darker where the
    data are denser: a curve in a light region is supported by few
    samples. The figure is created with ``pyplot``: close it with
    ``matplotlib.pyplot.close`` when it is no longer needed.

    With ``samples``, a band around each curve covers two standard
    deviations of the samples on each side.

    If the model handles missing values, a dashed horizontal line shows,
    for each output, the contribution of a missing value of the feature.

    Args:
        model: The model. Only its main effects are plotted.
        features: The features, usually those of the training data, of
            shape ``(num_samples, num_features)``.
        feature_names: The names of the features, used as titles.
        num_points: The number of points of each curve.
        num_bins: The number of bins of the density.
        scaler: The scaler of the features, such as ``MinMaxScaler``,
            to label the axes in the original units. The ``features`` stay
            in the units of the model inputs.
        batch_size: The number of rows evaluated at once.
        missing: The mask of the missing values of ``features``, of the
            same shape and type ``bool``. ``features`` must be NaN exactly
            where it is ``True``. ``None`` gives no mask.
        samples: A function that returns samples of the contributions,
            as in ``shape_curves``, to show their uncertainty.
            ``None`` shows none.

    Returns:
        The figure.

    Raises:
        MissingPackageError: if ``matplotlib`` is not installed.
        TypeError: if the model is not an additive model,
            or if ``batch_size`` is not an integer,
            or if ``num_points`` or ``num_bins`` is not an integer,
            or if ``scaler`` has no ``inverse_transform`` method.
        ValueError: if ``batch_size`` is lower than 1,
            or if the model has no main effect, if ``features`` does
            not have the shape ``(num_samples, num_features)``, has no
            sample or has a feature without observed value, if
            ``num_points`` or ``num_bins`` is lower than 1, or if the
            number of ``feature_names`` is wrong.
        ValueError: if a mask does not match its features (see
            ``validate_features``), or is given to a model that does
            not handle the missing values.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import NAM
        >>> from xainam.plot import plot_shape_curves
        >>> from xainam.utils.imports import is_matplotlib_available
        >>> data = torch.rand(10, 3, generator=torch.Generator().manual_seed(0))
        >>> model = NAM(num_features=3)
        >>> if is_matplotlib_available():
        ...     import matplotlib.pyplot as plt
        ...     figure = plot_shape_curves(model, data)
        ...     plt.close(figure)
        ...

        ```
    """
    validate_isinstance(model, AdditiveModel, name="model")
    check_matplotlib()
    # ``pyplot`` is slow to import and selects a backend: import it only to draw.
    plt = importlib.import_module("matplotlib.pyplot")

    validate_positive_int(num_bins, name="num_bins")
    validate_feature_names(feature_names, model.num_features)
    curves = shape_curves(
        model,
        features,
        num_points=num_points,
        scaler=scaler,
        batch_size=batch_size,
        missing=missing,
        samples=samples,
    )
    if not curves:
        msg = f"There is no main effect to plot in the terms {model.terms}"
        raise ValueError(msg)

    num_columns = min(_NUM_COLUMNS, len(curves))
    num_rows = math.ceil(len(curves) / num_columns)
    values = features if scaler is None else scaler.inverse_transform(features)
    figure, axes = plt.subplots(
        num_rows,
        num_columns,
        figsize=(4 * num_columns, 3 * num_rows),
        squeeze=False,
        layout="constrained",
    )
    panels = axes.flatten()
    for panel, curve in zip(panels, curves, strict=False):
        edges, density = _compute_density(values[:, curve.feature], num_bins)
        for left, right, value in zip(edges[:-1], edges[1:], density, strict=True):
            panel.axvspan(left, right, color="tab:red", alpha=0.5 * value, linewidth=0)
        x = curve.x.cpu().float().tolist()
        for output in range(curve.y.shape[1]):
            y = curve.y[:, output].cpu().float()
            (line,) = panel.plot(x, y.tolist())
            if curve.std is not None:
                width = 2 * curve.std[:, output].cpu().float()
                panel.fill_between(
                    x,
                    (y - width).tolist(),
                    (y + width).tolist(),
                    color=line.get_color(),
                    alpha=0.2,
                    linewidth=0,
                )
            if curve.missing_effect is not None:
                panel.axhline(
                    curve.missing_effect[output].item(), color=line.get_color(), linestyle="--"
                )
        feature = curve.feature
        panel.set_title(f"feature {feature}" if feature_names is None else feature_names[feature])
    for panel in panels[len(curves) :]:
        figure.delaxes(panel)
    figure.supylabel("contribution")
    return figure


def plot_shape_surfaces(
    model: AdditiveModel,
    features: torch.Tensor,
    *,
    terms: Sequence[Sequence[int]] | None = None,
    feature_names: Sequence[str] | None = None,
    num_points: int = 50,
    scaler: HasInverseTransform | None = None,
    batch_size: int = 4096,
    missing: torch.Tensor | None = None,
    samples: Callable[..., torch.Tensor] | None = None,
) -> Figure:
    r"""Plot the learned function of each pair of features as a heatmap.

    Each panel shows the contribution, centered on ``features``, of a pair
    for one output, from blue (negative) to red (positive), with the same
    limit on both sides of zero. The figure is created with ``pyplot``:
    close it with ``matplotlib.pyplot.close`` when it is no longer
    needed.

    With ``samples``, each panel is followed by a panel with the
    standard deviation of the samples.

    Args:
        model: The model.
        features: The features, usually those of the training data, of
            shape ``(num_samples, num_features)``.
        terms: The pairs to plot, as pairs of feature indices. ``None``
            plots all the pairs of the model.
        feature_names: The names of the features, used as labels.
        num_points: The number of points of the grid of each feature.
        scaler: The scaler of the features, such as ``MinMaxScaler``,
            to label the axes in the original units. The ``features`` stay
            in the units of the model inputs.
        batch_size: The number of rows evaluated at once.
        missing: The mask of the missing values of ``features``, of the
            same shape and type ``bool``. ``features`` must be NaN exactly
            where it is ``True``. ``None`` gives no mask.
        samples: A function that returns samples of the contributions,
            as in ``shape_surfaces``, to show their uncertainty.
            ``None`` shows none.

    Returns:
        The figure.

    Raises:
        MissingPackageError: if ``matplotlib`` is not installed.
        TypeError: if the model is not an additive model,
            or if ``batch_size`` is not an integer,
            or if ``num_points`` is not an integer, or if ``scaler``
            has no ``inverse_transform`` method.
        ValueError: if ``batch_size`` is lower than 1,
            or if there is no pair to plot, if a term of ``terms``
            is not a pair of the model, if ``features`` does not have the
            shape ``(num_samples, num_features)``, has no sample or has a
            feature without observed value, if ``num_points`` is lower
            than 1, or if the number of ``feature_names`` is wrong.
        ValueError: if a mask does not match its features (see
            ``validate_features``), or is given to a model that does
            not handle the missing values.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import NAM
        >>> from xainam.plot import plot_shape_surfaces
        >>> from xainam.utils.imports import is_matplotlib_available
        >>> data = torch.rand(10, 3, generator=torch.Generator().manual_seed(0))
        >>> model = NAM(num_features=3, pairs=[(0, 1)])
        >>> if is_matplotlib_available():
        ...     import matplotlib.pyplot as plt
        ...     figure = plot_shape_surfaces(model, data)
        ...     plt.close(figure)
        ...

        ```
    """
    validate_isinstance(model, AdditiveModel, name="model")
    check_matplotlib()
    # ``pyplot`` is slow to import and selects a backend: import it only to draw.
    plt = importlib.import_module("matplotlib.pyplot")

    validate_feature_names(feature_names, model.num_features)
    surfaces = shape_surfaces(
        model,
        features,
        terms=terms,
        num_points=num_points,
        scaler=scaler,
        batch_size=batch_size,
        missing=missing,
        samples=samples,
    )
    if not surfaces:
        msg = f"There is no pair to plot in the terms {model.terms}"
        raise ValueError(msg)

    # Each entry is a surface, an output, and whether the panel shows the standard deviation.
    panels_to_draw = [
        (surface, output, is_std)
        for surface in surfaces
        for output in range(surface.z.shape[-1])
        for is_std in ([False] if surface.std is None else [False, True])
    ]
    num_columns = min(_NUM_COLUMNS, len(panels_to_draw))
    num_rows = math.ceil(len(panels_to_draw) / num_columns)
    figure, axes = plt.subplots(
        num_rows,
        num_columns,
        figsize=(4 * num_columns, 3 * num_rows),
        squeeze=False,
        layout="constrained",
    )
    panels = axes.flatten()
    for panel, (surface, output, is_std) in zip(panels, panels_to_draw, strict=False):
        first, second = surface.features
        names = (
            (f"feature {first}", f"feature {second}")
            if feature_names is None
            else (feature_names[first], feature_names[second])
        )
        grid = surface.std if is_std and surface.std is not None else surface.z
        z = grid[..., output].cpu().float()
        limit = z.abs().max().item() or 1.0
        mesh = panel.pcolormesh(
            surface.x.cpu().float().tolist(),
            surface.y.cpu().float().tolist(),
            z.T.tolist(),
            cmap="Reds" if is_std else "RdBu_r",
            vmin=0.0 if is_std else -limit,
            vmax=limit,
            shading="nearest",
        )
        figure.colorbar(mesh, ax=panel)
        panel.set_xlabel(names[0])
        panel.set_ylabel(names[1])
        title = [f"output {output}"] if surface.z.shape[-1] > 1 else []
        title += ["standard deviation"] if is_std else []
        if title:
            panel.set_title(", ".join(title))
    for panel in panels[len(panels_to_draw) :]:
        figure.delaxes(panel)
    return figure


def _compute_density(values: torch.Tensor, num_bins: int) -> tuple[list[float], list[float]]:
    r"""Compute a histogram relative to its largest bin.

    Args:
        values: The values of a feature. NaN values are ignored.
        num_bins: The number of bins.

    Returns:
        The edges of the bins, and the count of each bin divided by the
            largest count.
    """
    values = values.detach().cpu().float()
    counts, edges = torch.histogram(values[~values.isnan()], bins=num_bins)
    return edges.tolist(), (counts / counts.max()).tolist()
