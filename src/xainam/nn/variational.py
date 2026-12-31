r"""Contain grouped linear layers with a distribution over their weights,
trained with Bayes by Backprop.

Reference: Weight Uncertainty in Neural Networks. Blundell C., Cornebise
J., Kavukcuoglu K., Wierstra D. ICML 2015. (
https://arxiv.org/pdf/1505.05424)
"""

from __future__ import annotations

__all__ = ["VariationalGroupedLinear"]

import math

import torch
from coola.validation import validate_finite, validate_gt
from torch import nn
from torch.nn import functional

from xainam.nn.grouped import GroupedLinear
from xainam.utils.slicing import select_rows
from xainam.utils.validation import validate_input_shape


class VariationalGroupedLinear(GroupedLinear):
    r"""Implement independent linear layers whose weights and biases are
    Gaussian random variables, one per group.

    Each parameter has a mean, ``weight`` or ``bias``, and a standard
    deviation ``softplus(rho)``, with ``rho`` in ``weight_rho`` or
    ``bias_rho``. In training mode, or if ``sampling`` is ``True``, each
    forward pass draws one set of weights, shared by the samples of the
    batch, with the reparameterization trick. Otherwise, the means are
    used. ``kl_divergence`` compares this distribution with the prior,
    a centered Gaussian of standard deviation ``prior_std``.

    The weights are drawn with the ``generator`` attribute, or with the
    global generator if it is ``None`` (default).

    Args:
        num_groups: The number of independent linear layers.
        in_features: The size of each input sample of a group.
        out_features: The size of each output sample of a group.
        bias: If set to ``False``, the layers do not learn an additive
            bias.
        initial_std: The initial standard deviation of the parameters.
        prior_std: The standard deviation of the prior.
        device: The device of the parameters.
        dtype: The data type of the parameters.

    Raises:
        TypeError: if ``num_groups``, ``in_features`` or
            ``out_features`` is not an integer, or if ``bias`` is not a
            ``bool``.
        ValueError: if ``num_groups``, ``in_features`` or
            ``out_features`` is lower than 1, or if ``initial_std`` or
            ``prior_std`` is not finite and strictly positive.

    Shape:
        - Input: ``(*, num_groups, in_features)``.
        - Output: ``(*, num_groups, out_features)``.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.nn import VariationalGroupedLinear
        >>> layer = VariationalGroupedLinear(num_groups=3, in_features=4, out_features=6)
        >>> layer(torch.zeros(8, 3, 4)).shape
        torch.Size([8, 3, 6])
        >>> layer.kl_divergence() > 0
        tensor(True)

        ```
    """

    def __init__(
        self,
        num_groups: int,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        initial_std: float = 1e-4,
        prior_std: float = 1.0,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        validate_finite(initial_std, name="initial_std")
        validate_gt(initial_std, 0.0, name="initial_std")
        validate_finite(prior_std, name="prior_std")
        validate_gt(prior_std, 0.0, name="prior_std")
        super().__init__(
            num_groups,
            in_features,
            out_features,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self.initial_std = float(initial_std)
        self.prior_std = float(prior_std)
        self.sampling = False
        self.generator: torch.Generator | None = None
        self.weight_rho: nn.Parameter = nn.Parameter(torch.empty_like(self.weight))
        if self.bias is None:
            self.register_parameter("bias_rho", None)
        else:
            self.bias_rho: nn.Parameter = nn.Parameter(torch.empty_like(self.bias))
        self.reset_parameters()

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, initial_std={self.initial_std}, prior_std={self.prior_std}"

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Apply the linear layer of each group, with sampled or mean
        weights.

        Args:
            input: The input tensor of shape
                ``(*, num_groups, in_features)``.

        Returns:
            The output tensor of shape ``(*, num_groups, out_features)``.

        Raises:
            ValueError: if the last two dimensions of ``input`` are not
                ``(num_groups, in_features)``.
        """
        if not (self.training or self.sampling):
            return super().forward(input)
        validate_input_shape(input, (self.num_groups, self.in_features))
        weight = self._sample(self.weight, self.weight_rho)
        output = torch.einsum("...gi,gio->...go", input, weight)
        if self.bias is None:
            return output
        return output + self._sample(self.bias, self.bias_rho)

    def structural_parameters(self) -> list[nn.Parameter]:
        r"""Return the parameters of the standard deviations, which are
        scales, not weights.

        Returns:
            ``weight_rho`` and, with a bias, ``bias_rho``.
        """
        if self.bias_rho is None:
            return [self.weight_rho]
        return [self.weight_rho, self.bias_rho]

    def reset_parameters(self) -> None:
        r"""Reset the means with the initialization of
        ``torch.nn.Linear`` and the standard deviations to
        ``initial_std``."""
        super().reset_parameters()
        # The parent class calls this method before the standard deviations are created.
        if "weight_rho" not in self._parameters:
            return
        # The inverse of softplus, written to not overflow for a large standard deviation.
        rho = self.initial_std + math.log(-math.expm1(-self.initial_std))
        nn.init.constant_(self.weight_rho, rho)
        if self.bias is not None:
            nn.init.constant_(self.bias_rho, rho)

    def kl_divergence(self) -> torch.Tensor:
        r"""Compute the Kullback-Leibler divergence between the
        distribution of the parameters and the prior.

        Returns:
            The divergence summed over all the parameters, a scalar.
        """
        total = self._kl(self.weight, self.weight_rho)
        if self.bias is None:
            return total
        return total + self._kl(self.bias, self.bias_rho)

    def _sample(self, mean: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
        r"""Draw a parameter with the reparameterization trick.

        Args:
            mean: The means.
            rho: The values whose softplus is the standard deviation.

        Returns:
            The sample, with the shape of ``mean``.
        """
        if self.generator is None:
            noise = torch.randn_like(mean)
        else:
            noise = torch.randn(
                mean.shape,
                generator=self.generator,
                dtype=mean.dtype,
                device=self.generator.device,
            ).to(mean.device)
        return mean + functional.softplus(rho) * noise

    def _kl(self, mean: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
        r"""Compute the divergence of a parameter from the prior.

        Args:
            mean: The means.
            rho: The values whose softplus is the standard deviation.

        Returns:
            The divergence summed over the elements.
        """
        std = functional.softplus(rho)
        return (
            math.log(self.prior_std)
            - std.log()
            + (std.square() + mean.square()) / (2 * self.prior_std**2)
            - 0.5
        ).sum()

    def select_groups(self, index: torch.Tensor) -> None:
        r"""Keep some groups only, in place, with the standard deviations
        of their weights.

        Args:
            index: The indices of the groups to keep, in their new order.
        """
        super().select_groups(index)
        select_rows(self, ("weight_rho", "bias_rho"), index)
