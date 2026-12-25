r"""Contain the functional ANOVA purification of the pairwise
interactions.

Reference: Purifying Interaction Effects with the Functional ANOVA: An
Efficient Algorithm for Recovering Identifiable Additive Models.
Lengerich B., Tan S., Chang C.-H., Hooker G., Caruana R. AISTATS 2020. (
https://arxiv.org/pdf/1911.04974)
"""

from __future__ import annotations

__all__ = ["PurifiedModel", "purify"]

import copy
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_gt

from xainam.models import BaseAdditiveModel
from xainam.utils.validation import validate_input_shape, validate_positive_int

if TYPE_CHECKING:
    from xainam.training import Ensemble


class PurifiedModel(BaseAdditiveModel):
    r"""Implement an additive model whose pairs are purified.

    It holds a frozen copy of a model and, for each pair ``(j, k)``, a
    correction per bin of feature ``j`` and per bin of feature ``k``.
    These corrections are subtracted from the pair and added to the
    main effects of ``j`` and ``k``, so the predictions do not change.
    A main effect missing from the model is added after its terms.

    The corrections are zero until they are computed: use ``purify`` to
    create a purified model. The model is always evaluated without
    dropout, and it is not meant to be trained further.

    Args:
        model: The model, or ensemble, with main effects and pairs. It
            is copied, not modified.
        num_bins: The maximum number of bins of each feature.

    Raises:
        TypeError: if ``num_bins`` is not an integer.
        ValueError: if ``num_bins`` is lower than 1, or if a term of
            the model has more than two features.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> from xainam.explain import PurifiedModel
        >>> from xainam.models import NA2M
        >>> model = NA2M(num_features=2, hidden_sizes=(4,))
        >>> PurifiedModel(model).terms
        ((0,), (1,), (0, 1))

        ```
    """

    def __init__(self, model: BaseAdditiveModel | Ensemble, *, num_bins: int = 32) -> None:
        validate_positive_int(num_bins, name="num_bins")
        terms = list(model.terms)
        if any(len(term) > 2 for term in terms):
            msg = f"Only main effects and pairs can be purified but received {model.terms}"
            raise ValueError(msg)
        pairs = [i for i, term in enumerate(terms) if len(term) == 2]
        mains: dict[int, int] = {}
        for i, term in enumerate(terms):
            if len(term) == 1:
                mains.setdefault(term[0], i)
        for i in pairs:
            for feature in terms[i]:
                if feature not in mains:
                    mains[feature] = len(terms)
                    terms.append((feature,))
        super().__init__(model.num_features, terms, model.num_outputs)
        self.num_bins = num_bins
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        bias = model.intercept.detach()
        self.bias.data = bias.clone()
        self.bias.requires_grad_(False)
        self.offsets = self.offsets.to(bias)
        active = torch.zeros(len(terms), dtype=torch.bool)
        active[: len(model.terms)] = True
        if isinstance(model, BaseAdditiveModel):
            active[: len(model.terms)] = model.active.cpu()
        pair_features = torch.tensor([terms[i] for i in pairs], dtype=torch.long).reshape(-1, 2)
        main_terms = torch.tensor(
            [[mains[feature] for feature in terms[i]] for i in pairs], dtype=torch.long
        ).reshape(-1, 2)
        # A main effect that receives a part of an active pair must be active.
        active[main_terms[active[torch.tensor(pairs, dtype=torch.long)]]] = True
        self.active = active.to(bias.device)
        for name, value in (
            ("pair_terms", torch.tensor(pairs, dtype=torch.long)),
            ("pair_features", pair_features),
            ("main_terms", main_terms),
        ):
            self.register_buffer(name, value.to(bias.device), persistent=False)
        self.register_buffer("edges", bias.new_full((model.num_features, num_bins - 1), torch.inf))
        self.register_buffer("tables", bias.new_zeros((len(pairs), 2, num_bins, model.num_outputs)))
        self.pair_terms: torch.Tensor
        self.pair_features: torch.Tensor
        self.main_terms: torch.Tensor
        self.edges: torch.Tensor
        self.tables: torch.Tensor

    def train(self, mode: bool = True) -> PurifiedModel:
        r"""Set the training mode, keeping the copied model in evaluation
        mode.

        Args:
            mode: ``True`` for the training mode.

        Returns:
            The model itself.
        """
        super().train(mode)
        self.model.eval()
        return self

    def compute_bins(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Compute the bin of each feature value.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``.

        Returns:
            The indices of the bins, of the same shape.

        Raises:
            ValueError: if ``input`` does not have the shape
                ``(batch_size, num_features)``.
        """
        self._validate_features(input)
        # A value goes after all the edges that are lower than it. The unused edges are infinite.
        return (input.unsqueeze(-1) > self.edges).sum(dim=-1)

    def compute_contributions(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        base = self.model(input).contributions
        padding = base.new_zeros(base.shape[0], self.num_terms - base.shape[1], base.shape[2])
        contributions = torch.cat([base, padding], dim=1)
        bins = self.compute_bins(input)[:, self.pair_features]
        pairs = torch.arange(len(self.pair_terms), device=bins.device)
        sides = torch.arange(2, device=bins.device)
        moved = self.tables[pairs[:, None], sides, bins]
        contributions = contributions.index_add(1, self.main_terms.flatten(), moved.flatten(1, 2))
        return contributions.index_add(1, self.pair_terms, -moved.sum(dim=2))


@torch.no_grad()
def purify(
    model: BaseAdditiveModel | Ensemble,
    data: torch.Tensor,
    *,
    num_bins: int = 32,
    tolerance: float = 1e-6,
    max_iterations: int = 1000,
) -> PurifiedModel:
    r"""Purify the pairwise interactions of a model with the functional
    ANOVA.

    The split of the predictions between a pair and the main effects of
    its features is not unique. In the purified model, the mean of each
    pair over the samples of each bin of each of its two features is
    zero: the pair only holds what the main effects cannot express. The
    predictions do not change, and the returned model is centered on
    ``data``.

    It is the mass-moving algorithm of Lengerich et al. with the
    empirical density of the data: the means of the rows of a pair are
    moved to the first main effect, then the means of the columns to the
    second one, until all the means are zero. A feature with at most
    ``num_bins`` distinct values has one bin per value; otherwise its
    bins are delimited by quantiles. The means are zero over the bins,
    not at each value of a continuous feature.

    Args:
        model: The model, or ensemble, with main effects and pairs. It
            is not modified, and does not need to be centered.
        data: The features, usually those of the training data, of
            shape ``(num_samples, num_features)``.
        num_bins: The maximum number of bins of each feature.
        tolerance: The largest mean left in a pair, relative to the
            largest absolute value of the pair.
        max_iterations: The maximum number of iterations per pair.

    Returns:
        The purified model.

    Raises:
        TypeError: if ``num_bins`` or ``max_iterations`` is not an
            integer.
        ValueError: if ``data`` does not have the shape
            ``(num_samples, num_features)``, has no sample or has
            non-finite values, if ``num_bins`` or ``max_iterations`` is
            lower than 1, if ``tolerance`` is not finite and strictly
            positive, or if a term has more than two features.
        RuntimeError: if a pair is not purified after
            ``max_iterations`` iterations.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.explain import purify
        >>> from xainam.models import NA2M
        >>> data = torch.rand(100, 2, generator=torch.Generator().manual_seed(0))
        >>> model = NA2M(num_features=2, hidden_sizes=(4,))
        >>> purified = purify(model, data, num_bins=4)
        >>> bool(torch.allclose(purified(data).prediction, model(data).prediction, atol=1e-5))
        True

        ```
    """
    validate_finite(tolerance, name="tolerance")
    validate_gt(tolerance, 0.0, name="tolerance")
    validate_positive_int(max_iterations, name="max_iterations")
    purified = PurifiedModel(model, num_bins=num_bins)
    validate_input_shape(data, (model.num_features,))
    if data.ndim != 2 or data.shape[0] == 0:
        msg = (
            f"Expected data of shape (num_samples >= 1, {model.num_features}) "
            f"but received {tuple(data.shape)}"
        )
        raise ValueError(msg)
    if not torch.isfinite(data).all():
        msg = "Expected finite data but received NaN or infinite values"
        raise ValueError(msg)
    for feature in range(model.num_features):
        edges = _compute_edges(data[:, feature], num_bins)
        purified.edges[feature, : len(edges)] = edges
    purified.eval()
    contributions = purified.model(data).contributions
    bins = purified.compute_bins(data)
    for index, (term, features) in enumerate(
        zip(purified.pair_terms.tolist(), purified.pair_features.tolist(), strict=True)
    ):
        if not purified.active[term]:
            continue
        purified.tables[index] = _purify_pair(
            contributions[:, term],
            bins[:, features],
            num_bins,
            tolerance=tolerance,
            max_iterations=max_iterations,
        )
    purified.center(data)
    return purified


def _compute_edges(values: torch.Tensor, num_bins: int) -> torch.Tensor:
    r"""Compute the edges that split the values of a feature into bins.

    Args:
        values: The finite values of a feature.
        num_bins: The maximum number of bins.

    Returns:
        At most ``num_bins - 1`` increasing edges. A value equal to an
            edge belongs to the bin before it.
    """
    values = values.detach().cpu().double()
    unique = values.unique()
    if len(unique) <= num_bins:
        return (unique[:-1] + unique[1:]) / 2
    levels = torch.arange(1, num_bins, dtype=torch.double) / num_bins
    return torch.quantile(values, levels).unique()


def _purify_pair(
    values: torch.Tensor,
    bins: torch.Tensor,
    num_bins: int,
    *,
    tolerance: float,
    max_iterations: int,
) -> torch.Tensor:
    r"""Compute the corrections that purify one pair.

    Args:
        values: The values of the pair on the samples, of shape
            ``(num_samples, num_outputs)``.
        bins: The bins of the two features of each sample, of shape
            ``(num_samples, 2)``.
        num_bins: The number of bins of each feature.
        tolerance: The largest mean left, relative to the largest
            absolute value of the pair.
        max_iterations: The maximum number of iterations.

    Returns:
        The corrections, of shape ``(2, num_bins, num_outputs)``.

    Raises:
        RuntimeError: if the means are not below the tolerance after
            ``max_iterations`` iterations.
    """
    residual = values.detach().cpu().double()
    bins = bins.cpu()
    threshold = tolerance * residual.abs().amax()
    tables = residual.new_zeros((2, num_bins, residual.shape[1]))
    for _ in range(max_iterations):
        for side in (0, 1):
            means = _compute_means(residual, bins[:, side], num_bins)
            tables[side] += means
            residual = residual - means[bins[:, side]]
        # The means over the second feature are zero after its step: check the first one.
        if _compute_means(residual, bins[:, 0], num_bins).abs().amax() <= threshold:
            return tables.to(values)
    msg = (
        f"A pair is not purified after {max_iterations} iterations: increase "
        "max_iterations or tolerance"
    )
    raise RuntimeError(msg)


def _compute_means(values: torch.Tensor, bins: torch.Tensor, num_bins: int) -> torch.Tensor:
    r"""Compute the mean of the values of each bin.

    Args:
        values: The values, of shape ``(num_samples, num_outputs)``.
        bins: The bin of each sample, of shape ``(num_samples,)``.
        num_bins: The number of bins.

    Returns:
        The means, of shape ``(num_bins, num_outputs)``, with zero for
            the empty bins.
    """
    sums = values.new_zeros((num_bins, values.shape[1])).index_add(0, bins, values)
    counts = torch.bincount(bins, minlength=num_bins).clamp(min=1)
    return sums / counts.unsqueeze(-1)
