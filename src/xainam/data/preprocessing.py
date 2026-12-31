r"""Contain the preprocessing of the features."""

from __future__ import annotations

__all__ = ["MinMaxScaler"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_lt
from torch import nn

from xainam.utils.missing import compute_observed_range, validate_features
from xainam.utils.state import save_config
from xainam.utils.validation import (
    validate_feature_shape,
    validate_index,
    validate_input_shape,
    validate_positive_int,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


class MinMaxScaler(nn.Module):
    r"""Scale each feature linearly to a given range, ``[-1, 1]`` by
    default, as in the Neural Additive Models paper.

    The minimum and range of each feature are computed by ``fit``,
    usually on the training data, and are saved in the ``state_dict``.
    The features are scaled in the precision of the given tensor, so a
    large offset is not lost with ``float64`` features: the minimum is
    kept in two ``float32`` buffers, ``data_min`` (its rounded value) and
    ``data_min_residual`` (the remainder), with ``data_range``. The
    scaled features of ``float64`` features are ``float64``.
    Values outside the fitted range are mapped outside
    ``feature_range``. A constant feature is mapped to the lower bound,
    as ``sklearn.preprocessing.MinMaxScaler`` does.

    Missing values, encoded as NaN, stay NaN after scaling. ``fit``
    accepts them only when they are marked by its ``missing`` mask.

    The other features, for example categorical codes, are left
    unchanged in both directions when ``features`` is given.

    The ``state_dict`` stores ``feature_range`` and ``features``, so it
    only loads into a scaler that scales the same features to the same
    range.

    Args:
        num_features: The number of features.
        feature_range: The range of the scaled features.
        features: The indices of the features to scale, in any order.
            ``None`` means all of them.

    Raises:
        TypeError: if ``num_features`` or a feature index is not an
            integer.
        ValueError: if ``num_features`` is lower than 1, if a feature
            index is out of range, or if ``feature_range`` is not finite
            and increasing.

    Shape:
        - Input: ``(*, num_features)``.
        - Output: ``(*, num_features)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.data import MinMaxScaler
        >>> scaler = MinMaxScaler(2).fit(torch.tensor([[0.0, 10.0], [4.0, 30.0]]))
        >>> scaler(torch.tensor([[2.0, 10.0]]))
        tensor([[ 0., -1.]])
        >>> scaler = MinMaxScaler(2, features=[1]).fit(torch.tensor([[0.0, 10.0], [4.0, 30.0]]))
        >>> scaler(torch.tensor([[2.0, 10.0]]))
        tensor([[ 2., -1.]])

        ```
    """

    def __init__(
        self,
        num_features: int,
        *,
        feature_range: tuple[float, float] = (-1.0, 1.0),
        features: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        validate_positive_int(num_features, name="num_features")
        low, high = feature_range
        validate_finite(low, name="feature_range")
        validate_finite(high, name="feature_range")
        validate_lt(low, high, name="feature_range")
        scaled = torch.full((num_features,), features is None)
        if features is not None:
            features = list(features)
            for index in features:
                validate_index(index, num_features, name="feature index")
            scaled[features] = True
        self.num_features = num_features
        self.features = None if features is None else tuple(sorted(set(features)))
        self.register_buffer("scaled", scaled, persistent=False)
        self.scaled: torch.Tensor
        self.feature_range = (float(low), float(high))
        self.register_buffer("data_min", torch.zeros(num_features))
        self.register_buffer("data_min_residual", torch.zeros(num_features))
        self.register_buffer("data_range", torch.ones(num_features))
        self.register_buffer("fitted", torch.tensor(False))
        self.data_min: torch.Tensor
        self.data_min_residual: torch.Tensor
        self.data_range: torch.Tensor
        self.fitted: torch.Tensor
        selected = range(num_features) if self.features is None else self.features
        save_config(self, feature_range=self.feature_range, features=list(selected))

    def extra_repr(self) -> str:
        features = "" if self.features is None else f", features={self.features}"
        return f"num_features={self.num_features}, feature_range={self.feature_range}{features}"

    @torch.no_grad()
    def fit(self, features: torch.Tensor, *, missing: torch.Tensor | None = None) -> MinMaxScaler:
        r"""Compute the minimum and range of each scaled feature.

        Args:
            features: The data, of shape ``(num_samples, num_features)``.
            missing: The mask of the missing values, of the shape of
                ``features``, ignored by the minimum and maximum. ``features``
                must be NaN exactly where it is ``True``. ``None`` means
                that the scaled features have no missing value.

        Returns:
            The scaler itself.

        Raises:
            ValueError: if ``features`` does not have the shape
                ``(num_samples, num_features)``, has no sample, if a
                scaled feature has infinite values, NaN values without
                ``missing``, or no observed value, or if ``missing`` does
                not have the shape of ``features`` or the type ``bool``, or
                if ``features`` is not NaN exactly where it is ``True``.
        """
        validate_feature_shape(features, self.num_features, min_samples=1)
        validate_features(features, missing)
        # The other features are replaced by a constant: they need no observed value, and their
        # statistics are not used.
        features = torch.where(
            self.scaled.to(features.device), features, torch.zeros_like(features)
        )
        low, high = compute_observed_range(features)
        # On the CPU, which has float64 on every machine.
        low, high = low.detach().cpu().double(), high.detach().cpu().double()
        rounded = low.to(self.data_min.dtype)
        self.data_min.copy_(rounded)
        self.data_min_residual.copy_((low - rounded.double()).to(self.data_min.dtype))
        self.data_range.copy_((high - low).to(self.data_range.dtype))
        self.fitted.fill_(True)
        return self

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Scale the features selected by ``features``.

        Args:
            input: The features, of shape ``(*, num_features)``.

        Returns:
            The scaled features.

        Raises:
            RuntimeError: if the scaler is not fitted.
            ValueError: if the last dimension of ``input`` is not
                ``num_features``.
        """
        self._validate_use(input)
        return self.scale(input)

    def scale(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Scale the features without any check.

        It is the identity until the scaler is fitted, and NaN stays NaN.
        No value is read, so it can be used in the ``forward`` of a
        module: an ``AdditiveModel`` uses it for its own scaling.

        Args:
            input: The features, of shape ``(*, num_features)``.

        Returns:
            The scaled features.

        Example:
            ```pycon
            >>> import torch
            >>> from xainam.data import MinMaxScaler
            >>> MinMaxScaler(2).scale(torch.tensor([[2.0, 10.0]]))
            tensor([[ 2., 10.]])

            ```
        """
        scale, offset, residual, low = self._get_scale_and_offset(input.device)
        return ((input - offset) - residual) * scale + low

    def unscale(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Map scaled features back to their original scale without any
        check. It is the inverse of ``scale``.

        Args:
            input: The scaled features, of shape ``(*, num_features)``.

        Returns:
            The features in the original scale.

        Example:
            ```pycon
            >>> import torch
            >>> from xainam.data import MinMaxScaler
            >>> scaler = MinMaxScaler(1).fit(torch.tensor([[0.0], [4.0]]))
            >>> scaler.unscale(torch.tensor([[0.0]]))
            tensor([[2.]])

            ```
        """
        scale, offset, residual, low = self._get_scale_and_offset(input.device)
        return (input - low) / scale + residual + offset

    def inverse_transform(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Map scaled features back to their original scale.

        A constant feature is mapped back to its value.

        Args:
            input: The scaled features, of shape
                ``(*, num_features)``.

        Returns:
            The features in the original scale.

        Raises:
            RuntimeError: if the scaler is not fitted.
            ValueError: if the last dimension of ``input`` is not
                ``num_features``.
        """
        self._validate_use(input)
        return self.unscale(input)

    def _validate_use(self, input: torch.Tensor) -> None:  # noqa: A002
        r"""Check that the scaler is fitted and that a tensor has its
        features.

        Args:
            input: The tensor that will be scaled.

        Raises:
            RuntimeError: if the scaler is not fitted.
            ValueError: if the last dimension of ``input`` is not
                ``num_features``.
        """
        if not self.fitted:
            msg = "The scaler is not fitted: call fit before using it"
            raise RuntimeError(msg)
        validate_input_shape(input, (self.num_features,))

    def _get_scale_and_offset(
        self, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""Return the multiplier and the offsets of the scaling.

        The features that are not scaled, and all of them until the
        scaler is fitted, have the multiplier ``1`` and the offsets ``0``,
        so their scaling is exactly the identity. It reads no value, so
        it can be compiled.

        Args:
            device: The device of the tensor that is scaled.

        Returns:
            The multiplier, the two offsets subtracted one after the other
                from the raw values and the offset added to the scaled
                ones, for each feature, on ``device``.
        """
        data_range = self.data_range.to(device)
        data_range = torch.where(data_range > 0, data_range, torch.ones_like(data_range))
        low, high = self.feature_range
        used = self.scaled.to(device) & self.fitted.to(device)
        scale = torch.where(used, (high - low) / data_range, 1.0)
        offset = torch.where(used, self.data_min.to(device), 0.0)
        residual = torch.where(used, self.data_min_residual.to(device), 0.0)
        return scale, offset, residual, torch.where(used, torch.full_like(data_range, low), 0.0)
