r"""Contain the plot of the shape curves."""

from __future__ import annotations

__all__ = ["plot_shape_curves"]

import math
from typing import TYPE_CHECKING

import torch

from xainam.explain import shape_curves
from xainam.utils.imports import check_matplotlib, is_matplotlib_available
from xainam.utils.validation import validate_positive_int

if TYPE_CHECKING or is_matplotlib_available():
    from matplotlib import pyplot as plt
else:  # pragma: no cover
    from xainam.utils.fallback.matplotlib import matplotlib

    plt = matplotlib.pyplot

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.figure import Figure

    from xainam.models import BaseAdditiveModel
    from xainam.training import Ensemble

_NUM_COLUMNS = 3


def plot_shape_curves(
    model: BaseAdditiveModel | Ensemble,
    data: torch.Tensor,
    *,
    feature_names: Sequence[str] | None = None,
    num_points: int = 100,
    num_bins: int = 25,
) -> Figure:
    r"""Plot the learned function of each feature over the density of the
    data, as in the Neural Additive Models paper.

    Each panel shows the centered contribution of a feature, one line
    per output. The red shading behind the curve is darker where the
    data are denser: a curve in a light region is supported by few
    samples. The figure is created with ``pyplot``: close it with
    ``matplotlib.pyplot.close`` when it is no longer needed.

    Args:
        model: A centered model. Only its main effects are plotted.
        data: The features, usually those of the training data, of
            shape ``(num_samples, num_features)``.
        feature_names: The names of the features, used as titles.
        num_points: The number of points of each curve.
        num_bins: The number of bins of the density.

    Returns:
        The figure.

    Raises:
        MissingPackageError: if ``matplotlib`` is not installed.
        TypeError: if ``num_points`` or ``num_bins`` is not an integer.
        RuntimeError: if the model is not centered.
        ValueError: if the model has no main effect, if ``data`` does
            not have the shape ``(num_samples, num_features)``, has no
            sample or has a feature without observed value, if
            ``num_points`` or ``num_bins`` is lower than 1, or if the
            number of ``feature_names`` is wrong.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.models import NAM
        >>> from xainam.plot import plot_shape_curves
        >>> from xainam.utils.imports import is_matplotlib_available
        >>> data = torch.rand(10, 3, generator=torch.Generator().manual_seed(0))
        >>> model = NAM(num_features=3)
        >>> model.center(data)
        >>> if is_matplotlib_available():
        ...     import matplotlib.pyplot as plt
        ...     figure = plot_shape_curves(model, data)
        ...     plt.close(figure)
        ...

        ```
    """
    check_matplotlib()
    validate_positive_int(num_bins, name="num_bins")
    if feature_names is not None and len(feature_names) != model.num_features:
        msg = f"Expected {model.num_features} feature names but received {len(feature_names)}"
        raise ValueError(msg)
    curves = shape_curves(model, data, num_points=num_points)
    if not curves:
        msg = f"There is no main effect to plot in the terms {model.terms}"
        raise ValueError(msg)

    num_columns = min(_NUM_COLUMNS, len(curves))
    num_rows = math.ceil(len(curves) / num_columns)
    figure, axes = plt.subplots(
        num_rows,
        num_columns,
        figsize=(4 * num_columns, 3 * num_rows),
        squeeze=False,
        layout="constrained",
    )
    panels = axes.flatten()
    for panel, curve in zip(panels, curves, strict=False):
        edges, density = _compute_density(data[:, curve.feature], num_bins)
        for left, right, value in zip(edges[:-1], edges[1:], density, strict=True):
            panel.axvspan(left, right, color="tab:red", alpha=0.5 * value, linewidth=0)
        x = curve.x.cpu().float().tolist()
        for output in range(curve.y.shape[1]):
            panel.plot(x, curve.y[:, output].cpu().float().tolist())
        feature = curve.feature
        panel.set_title(f"feature {feature}" if feature_names is None else feature_names[feature])
    for panel in panels[len(curves) :]:
        figure.delaxes(panel)
    figure.supylabel("contribution")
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
