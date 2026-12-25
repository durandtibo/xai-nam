r"""Contain the preprocessing of the features."""

from __future__ import annotations

__all__ = ["MinMaxScaler"]

import torch
from coola.validation import validate_finite, validate_lt
from torch import nn

from xainam.utils.missing import compute_observed_range
from xainam.utils.validation import validate_input_shape, validate_positive_int


class MinMaxScaler(nn.Module):
    r"""Scale each feature linearly to a given range, ``[-1, 1]`` by
    default, as in the Neural Additive Models paper.

    The minimum and maximum of each feature are computed by ``fit``,
    usually on the training data, and are saved in the ``state_dict``.
    Values outside the fitted range are mapped outside
    ``feature_range``. A constant feature is mapped to the lower bound,
    as ``sklearn.preprocessing.MinMaxScaler`` does.

    Missing values, encoded as NaN, stay NaN after scaling. ``fit``
    accepts them only with ``allow_missing=True``.

    Args:
        num_features: The number of features.
        feature_range: The range of the scaled features.

    Raises:
        TypeError: if ``num_features`` is not an integer.
        ValueError: if ``num_features`` is lower than 1, or if
            ``feature_range`` is not finite and increasing.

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

        ```
    """

    def __init__(
        self, num_features: int, *, feature_range: tuple[float, float] = (-1.0, 1.0)
    ) -> None:
        super().__init__()
        validate_positive_int(num_features, name="num_features")
        low, high = feature_range
        validate_finite(low, name="feature_range")
        validate_finite(high, name="feature_range")
        validate_lt(low, high, name="feature_range")
        self.num_features = num_features
        self.feature_range = (float(low), float(high))
        self.register_buffer("data_min", torch.zeros(num_features))
        self.register_buffer("data_max", torch.ones(num_features))
        self.register_buffer("fitted", torch.tensor(False))
        self.data_min: torch.Tensor
        self.data_max: torch.Tensor
        self.fitted: torch.Tensor

    def extra_repr(self) -> str:
        return f"num_features={self.num_features}, feature_range={self.feature_range}"

    @torch.no_grad()
    def fit(self, data: torch.Tensor, *, allow_missing: bool = False) -> MinMaxScaler:
        r"""Compute the minimum and maximum of each feature.

        Args:
            data: The data, of shape ``(num_samples, num_features)``.
            allow_missing: If ``True``, NaN values are missing values,
                ignored by the minimum and maximum.

        Returns:
            The scaler itself.

        Raises:
            ValueError: if ``data`` does not have the shape
                ``(num_samples, num_features)``, has no sample or has
                infinite values, or NaN values with
                ``allow_missing=False``, or if a feature has no
                observed value.
        """
        validate_input_shape(data, (self.num_features,))
        if data.ndim != 2 or data.shape[0] == 0:
            msg = (
                f"Expected data of shape (num_samples >= 1, {self.num_features}) "
                f"but received {tuple(data.shape)}"
            )
            raise ValueError(msg)
        invalid = torch.isinf(data) if allow_missing else ~torch.isfinite(data)
        if invalid.any():
            msg = "Expected finite data but received NaN or infinite values"
            raise ValueError(msg)
        low, high = compute_observed_range(data)
        self.data_min.copy_(low)
        self.data_max.copy_(high)
        self.fitted.fill_(True)
        return self

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Scale the features.

        Args:
            input: The features, of shape ``(*, num_features)``.

        Returns:
            The scaled features.

        Raises:
            RuntimeError: if the scaler is not fitted.
            ValueError: if the last dimension of ``input`` is not
                ``num_features``.
        """
        scale, offset = self._get_scale_and_offset(input)
        return (input - offset) * scale + self.feature_range[0]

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
        scale, offset = self._get_scale_and_offset(input)
        return (input - self.feature_range[0]) / scale + offset

    def _get_scale_and_offset(
        self,
        input: torch.Tensor,  # noqa: A002
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Return the multiplier and the offset of the scaling.

        Args:
            input: The tensor that will be scaled.

        Returns:
            The multiplier and the offset of each feature.

        Raises:
            RuntimeError: if the scaler is not fitted.
            ValueError: if the last dimension of ``input`` is not
                ``num_features``.
        """
        if not self.fitted:
            msg = "The scaler is not fitted: call fit before using it"
            raise RuntimeError(msg)
        validate_input_shape(input, (self.num_features,))
        data_range = self.data_max - self.data_min
        data_range = torch.where(data_range > 0, data_range, torch.ones_like(data_range))
        low, high = self.feature_range
        return (high - low) / data_range, self.data_min
