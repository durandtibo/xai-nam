r"""Contain the missing indicator method.

Reference: The Missing Indicator Method: From Low to High Dimensions.
Van Ness M., Bosschieter T., Halpin-Gregorio R., Udell M. KDD 2023. (
https://arxiv.org/pdf/2211.09259)
"""

from __future__ import annotations

__all__ = ["MissingIndicatorImputer"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_ge, validate_int, validate_lt
from torch import nn

from xainam.utils.missing import apply_missing_mask, validate_missing_mask
from xainam.utils.validation import validate_features, validate_input_shape, validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Sequence


class MissingIndicatorImputer(nn.Module):
    r"""Replace the missing values, encoded as NaN, by the mean of their
    feature, and append features that indicate which values were
    missing.

    It is the missing indicator method. The output has the
    ``num_features`` imputed features, followed by one indicator per
    indicated feature, equal to 1 if the value is missing and 0
    otherwise. A model trained on this output learns a separate effect
    of the missingness of a feature. The means and the indicated
    features are computed by ``fit``, usually on the training data, and
    are saved in the ``state_dict``.

    Apply it before scaling the features.

    The missing values can also be marked with a ``missing`` mask. The
    output has no missing value, so no mask is needed after the imputer.

    Args:
        num_features: The number of features.
        features: The indices of the features that have an indicator, in
            any order. ``None`` means the features that have a missing
            value in the data given to ``fit``. To follow the selective
            method of the paper, give the features whose missingness is
            associated with the target.

    Raises:
        TypeError: if ``num_features`` or a feature index is not an
            integer.
        ValueError: if ``num_features`` is lower than 1, or if a feature
            index is out of range.

    Shape:
        - Input: ``(*, num_features)``.
        - Output: ``(*, num_output_features)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.data import MissingIndicatorImputer
        >>> nan = float("nan")
        >>> imputer = MissingIndicatorImputer(2)
        >>> imputer = imputer.fit(torch.tensor([[1.0, 4.0], [nan, 8.0], [3.0, 6.0]]))
        >>> imputer.num_output_features
        3
        >>> imputer(torch.tensor([[nan, 5.0]]))
        tensor([[2., 5., 1.]])

        ```
    """

    def __init__(self, num_features: int, *, features: Sequence[int] | None = None) -> None:
        super().__init__()
        validate_positive_int(num_features, name="num_features")
        indicated = torch.zeros(num_features, dtype=torch.bool)
        if features is not None:
            features = list(features)
            for index in features:
                validate_int(index, name="feature index")
                validate_ge(index, 0, name="feature index")
                validate_lt(index, num_features, name="feature index")
            indicated[features] = True
        self.num_features = num_features
        self.features = None if features is None else tuple(sorted(set(features)))
        self.register_buffer("means", torch.zeros(num_features))
        self.register_buffer("indicated", indicated)
        self.register_buffer("fitted", torch.tensor(False))
        self.means: torch.Tensor
        self.indicated: torch.Tensor
        self.fitted: torch.Tensor

    @property
    def num_output_features(self) -> int:
        r"""The number of features of the output.

        It is only known after ``fit`` if ``features`` is ``None``.
        """
        return self.num_features + int(self.indicated.sum())

    def extra_repr(self) -> str:
        return f"num_features={self.num_features}, features={self.features}"

    @torch.no_grad()
    def fit(
        self, data: torch.Tensor, *, missing: torch.Tensor | None = None
    ) -> MissingIndicatorImputer:
        r"""Compute the mean of the observed values of each feature, and
        find the features to indicate.

        A feature without observed value has a mean of zero.

        Args:
            data: The data, of shape ``(num_samples, num_features)``,
                where NaN marks a missing value.
            missing: The mask of the missing values, of the shape of
                ``data``. ``data`` must be NaN exactly where it is
                ``True``. ``None`` gives no mask.

        Returns:
            The imputer itself.

        Raises:
            ValueError: if ``data`` does not have the shape
                ``(num_samples, num_features)``, has no sample or has
                infinite values, or if ``missing`` is given and does not
                have the shape of ``data`` or the type ``bool``, or if
                ``data`` is not NaN exactly where it is ``True``.
        """
        validate_features(data, self.num_features, min_samples=1)
        if missing is not None:
            validate_missing_mask(data, missing)
        if torch.isinf(data).any():
            msg = "Expected finite or NaN data but received infinite values"
            raise ValueError(msg)
        self.means.copy_(torch.nan_to_num(data.nanmean(dim=0), nan=0.0))
        if self.features is None:
            self.indicated.copy_(torch.isnan(data).any(dim=0))
        self.fitted.fill_(True)
        return self

    def forward(
        self,
        input: torch.Tensor,  # noqa: A002
        *,
        missing: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""Impute the missing values and append the indicators.

        Args:
            input: The features, of shape ``(*, num_features)``.
            missing: The mask of the missing values, of the shape of
                ``input``. The values of ``input`` at these positions are
                ignored. In both cases, a NaN is also read as a missing
                value.

        Returns:
            The imputed features and the indicators, of shape
                ``(*, num_output_features)``.

        Raises:
            RuntimeError: if the imputer is not fitted.
            ValueError: if the last dimension of ``input`` is not
                ``num_features``, or if ``missing`` does not have the
                shape of ``input`` or the type ``bool``.
        """
        if not self.fitted:
            msg = "The imputer is not fitted: call fit before using it"
            raise RuntimeError(msg)
        validate_input_shape(input, (self.num_features,))
        if missing is not None:
            input = apply_missing_mask(input, missing)  # noqa: A001
        nan = torch.isnan(input)
        imputed = torch.where(nan, self.means.to(input.dtype), input)
        indicators = nan[..., self.indicated].to(imputed.dtype)
        return torch.cat([imputed, indicators], dim=-1)
