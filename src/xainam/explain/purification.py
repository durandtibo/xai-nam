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
from typing import TYPE_CHECKING, Any

import torch
from coola.validation import validate_finite, validate_gt, validate_isinstance

from xainam.models import AdditiveModel, Block
from xainam.utils.bins import compute_bin_edges
from xainam.utils.device import move_to_device
from xainam.utils.missing import call_with_mask, validate_features
from xainam.utils.validation import validate_feature_shape, validate_index, validate_positive_int

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class _PurifiedTerms(Block):
    r"""Implement the terms of ``PurifiedModel``: the terms of a frozen
    model, with the corrections of the pairs.

    Args:
        terms: The terms of the model, followed by the main effects that
            it misses.
        model: The frozen model.
        pairs: The index of the term of each pair.
        mains: The index of the term of the main effect of each feature.
        num_bins: The maximum number of bins of each feature.
        reference: A tensor with the dtype and the device of the model.
    """

    def __init__(
        self,
        terms: Sequence[Sequence[int]],
        model: AdditiveModel,
        *,
        pairs: Sequence[int],
        mains: Mapping[int, int],
        num_bins: int,
        reference: torch.Tensor,
    ) -> None:
        super().__init__(terms)
        self.num_features = model.num_features
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.handles_missing = model.handles_missing
        pair_features = torch.tensor([self.terms[i] for i in pairs], dtype=torch.long)
        main_terms = torch.tensor(
            [[mains[feature] for feature in self.terms[i]] for i in pairs], dtype=torch.long
        )
        for name, value in (
            ("pair_terms", torch.tensor(pairs, dtype=torch.long)),
            ("pair_features", pair_features.reshape(-1, 2)),
            ("main_terms", main_terms.reshape(-1, 2)),
        ):
            self.register_buffer(name, value.to(reference.device), persistent=False)
        self.register_buffer(
            "edges", reference.new_full((model.num_features, num_bins - 1), torch.inf)
        )
        self.register_buffer(
            "edges_residual", reference.new_zeros((model.num_features, num_bins - 1))
        )
        self.register_buffer(
            "tables", reference.new_zeros((len(pairs), 2, num_bins, model.num_outputs))
        )
        self.pair_terms: torch.Tensor
        self.pair_features: torch.Tensor
        self.main_terms: torch.Tensor
        self.edges: torch.Tensor
        self.edges_residual: torch.Tensor
        self.tables: torch.Tensor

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
        # A value goes after all the edges that are lower than it. The unused edges are infinite.
        # The edges are in two parts, so a large offset of ``float64`` features is not lost.
        above = input.unsqueeze(-1) - self.edges.to(input.device)
        return (above > self.edges_residual.to(input.device)).sum(dim=-1)

    def config(self) -> dict[str, Any]:
        r"""Raise: the block holds whole models, so it has no
        configuration.

        Raises:
            TypeError: always.
        """
        msg = f"The {type(self).__qualname__} has no configuration"
        raise TypeError(msg)

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        # The model of this block reads every NaN as missing: the model that holds the block
        # rejects the ones that are not masked.
        mask = torch.isnan(input) if self.model.handles_missing else None
        base = call_with_mask(self.model, input, mask).contributions
        padding = base.new_zeros(base.shape[0], len(self.terms) - base.shape[1], base.shape[2])
        contributions = torch.cat([base, padding], dim=1)
        bins = self.compute_bins(input).to(base.device)[:, self.pair_features]
        pairs = torch.arange(len(self.pair_terms), device=bins.device)
        sides = torch.arange(2, device=bins.device)
        moved = self.tables[pairs[:, None], sides, bins]
        # A missing feature has no bin: nothing is moved to its main effect.
        missing = torch.isnan(input).to(base.device)[:, self.pair_features]
        moved = torch.where(missing.unsqueeze(-1), 0.0, moved)
        contributions = contributions.index_add(1, self.main_terms.flatten(), moved.flatten(1, 2))
        return contributions.index_add(1, self.pair_terms, -moved.sum(dim=2))


class PurifiedModel(AdditiveModel):
    r"""Implement an additive model whose pairs are purified.

    It holds a frozen copy of a model and, for each pair ``(j, k)``, a
    correction per bin of feature ``j`` and per bin of feature ``k``.
    These corrections are subtracted from the pair and added to the
    main effects of ``j`` and ``k``, so the predictions do not change.
    On a row where a feature is missing (NaN), nothing is moved to its
    main effect, which keeps its value. The correction of the other
    feature is still applied, so a main effect only depends on its
    feature.
    A main effect missing from the model is added after its terms.

    The copied model scales the features: the ``scaler`` of the purified
    model stays the identity, and the bins are in raw units.

    The corrections are zero until they are computed: use ``purify`` to
    create a purified model. The model is always evaluated without
    dropout, and it is not meant to be trained further.

    Args:
        model: The model, or ensemble, with main effects and pairs. It
            is copied, not modified.
        num_bins: The maximum number of bins of each feature.

    Raises:
        TypeError: if ``num_bins`` is not an integer, or if a term of the
            model has more than two features.
        ValueError: if ``num_bins`` is lower than 1.

    Shape:
        - Input: ``(batch_size, num_features)``.
        - Output: an ``AdditiveOutput``.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> from xainam.explain import PurifiedModel
        >>> from xainam.models import NAM
        >>> from xainam.tasks import Regression
        >>> model = NAM(schema=Schema.numeric(2), task=Regression(), pairs="all", hidden_sizes=(4,))
        >>> PurifiedModel(model).terms
        ((0,), (1,), (0, 1))

        ```
    """

    def __init__(self, model: AdditiveModel, *, num_bins: int = 32) -> None:
        validate_isinstance(model, AdditiveModel, name="model")
        validate_positive_int(num_bins, name="num_bins")
        terms = list(model.terms)
        if any(len(term) > 2 for term in terms):
            msg = (
                f"{type(model).__qualname__} has terms of more than two features: only main effects "
                f"and pairs can be purified but received {model.terms}"
            )
            raise TypeError(msg)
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
        bias = model.intercept.detach()
        block = _PurifiedTerms(
            terms, model, pairs=pairs, mains=mains, num_bins=num_bins, reference=bias
        )
        super().__init__(model.schema, [block], copy.deepcopy(model.task))
        self.num_bins = num_bins
        self.to(bias.device)
        self.scaler.to(bias)
        self.bias.data = bias.clone()
        self.bias.requires_grad_(False)
        self.constants = self.constants.to(bias)
        active = torch.zeros(len(terms), dtype=torch.bool)
        active[: len(model.terms)] = model.active.cpu()
        self.constants[: len(model.terms)] = model.constants
        # A main effect that receives a part of an active pair must be active.
        main_terms = block.main_terms.cpu()
        active[main_terms[active[torch.tensor(pairs, dtype=torch.long)]]] = True
        self.active = active.to(bias.device)

    def _scale(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        r"""Return the features unchanged: the copied model scales them,
        and the bins are in raw units.

        Args:
            input: The features, in their raw units.

        Returns:
            ``input``.
        """
        return input

    @property
    def intercept(self) -> torch.Tensor:
        r"""The intercept of the purified model: its ``bias``, which
        already has the activation of the task."""
        return self.bias

    def activate_contributions(self, contributions: torch.Tensor) -> torch.Tensor:
        r"""Return the contributions, which are already activated.

        Args:
            contributions: The contributions of the terms.

        Returns:
            The contributions unchanged.
        """
        return contributions

    @property
    def initialized(self) -> bool:
        r"""``True``: a purified model is complete when it is built, so
        ``initialize`` raises a ``RuntimeError``."""
        return True

    def _purified_block(self) -> _PurifiedTerms:
        r"""Return the block of the purified terms.

        Returns:
            The block.
        """
        return self._find_block(_PurifiedTerms)

    @property
    def model(self) -> AdditiveModel:
        r"""The frozen copy of the model."""
        return self._purified_block().model

    @property
    def edges(self) -> torch.Tensor:
        r"""The edges of the bins of each feature, of shape
        ``(num_features, num_bins - 1)``, rounded to the dtype of the
        model."""
        return self._purified_block().edges

    def set_edges(self, feature: int, edges: torch.Tensor) -> None:
        r"""Set the edges of the bins of a feature, keeping their
        precision.

        Args:
            feature: The index of the feature.
            edges: The edges, in increasing order, at most
                ``num_bins - 1`` of them, in raw units.

        Raises:
            ValueError: if ``feature`` is out of range.

        Example:
            ```pycon
            >>> from xainam.data import Schema
            >>> import torch
            >>> from xainam.explain import PurifiedModel
            >>> from xainam.models import NAM
            >>> from xainam.tasks import Regression
            >>> model = PurifiedModel(NAM(schema=Schema.numeric(2), task=Regression(), pairs="all"), num_bins=3)
            >>> model.set_edges(0, torch.tensor([0.5]))
            >>> model.compute_bins(torch.tensor([[0.0, 0.0], [1.0, 0.0]]))[:, 0]
            tensor([0, 1])

            ```
        """
        validate_index(feature, self.num_features, name="feature")
        block = self._purified_block()
        edges = edges.detach().cpu().double()
        rounded = edges.to(block.edges.dtype)
        block.edges[feature, : len(edges)] = rounded
        block.edges_residual[feature, : len(edges)] = (edges - rounded.cpu().double()).to(
            block.edges.dtype
        )

    @property
    def tables(self) -> torch.Tensor:
        r"""The corrections of each pair, of shape ``(num_pairs, 2,
        num_bins, num_outputs)``."""
        return self._purified_block().tables

    @property
    def pair_terms(self) -> torch.Tensor:
        r"""The index of the term of each pair."""
        return self._purified_block().pair_terms

    @property
    def pair_features(self) -> torch.Tensor:
        r"""The features of each pair, of shape ``(num_pairs, 2)``."""
        return self._purified_block().pair_features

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
        validate_feature_shape(input, self.num_features)
        return self._purified_block().compute_bins(input)


@torch.no_grad()
def purify(
    model: AdditiveModel,
    features: torch.Tensor,
    *,
    num_bins: int = 32,
    tolerance: float = 1e-6,
    max_iterations: int = 1000,
    batch_size: int = 4096,
    missing: torch.Tensor | None = None,
) -> PurifiedModel:
    r"""Purify the pairwise interactions of a model with the functional
    ANOVA.

    The split of the predictions between a pair and the main effects of
    its features is not unique. In the purified model, the mean of each
    pair over the samples of each bin of each of its two features is
    zero: the pair only holds what the main effects cannot express. The
    predictions do not change.

    It is the mass-moving algorithm of Lengerich et al. with the
    empirical density of the data: the means of the rows of a pair are
    moved to the first main effect, then the means of the columns to the
    second one, until all the means are zero. A feature with at most
    ``num_bins`` distinct values has one bin per value; otherwise its
    bins are delimited by quantiles. The means are zero over the bins,
    not at each value of a continuous feature.

    The means are computed on the CPU, in the dtype of the
    contributions promoted to at least ``float32``.

    Note:
        ``float32`` cannot resolve a ``tolerance`` close to its
        resolution (about 1e-7): a very small one raises a
        ``RuntimeError``. Use a ``float64`` model and data for it.

    Args:
        model: The model, or ensemble, with main effects and pairs. It
            is not modified.
        features: The features, usually those of the training data, of
            shape ``(num_samples, num_features)``.
        num_bins: The maximum number of bins of each feature.
        tolerance: The largest mean left in a pair, relative to the
            largest absolute value of the pair.
        max_iterations: The maximum number of iterations per pair.
        batch_size: The number of rows evaluated at once.
        missing: The mask of the missing values of ``features``, of the same
            shape and type ``bool``. ``features`` must be NaN exactly where it
            is ``True``. The corrections of a pair are computed from the
            rows where both of its features are observed. ``None`` gives no
            mask.

    Returns:
        The purified model.

    Raises:
        TypeError: if the model is not an additive model,
            or if ``batch_size`` is not an integer,
            or if ``num_bins`` or ``max_iterations`` is not an
            integer, or if a term has more than two features.
        ValueError: if ``batch_size`` is lower than 1,
            or if ``features`` does not have the shape
            ``(num_samples, num_features)``, has no sample or has
            non-finite values that are not marked as missing, if
            ``missing`` does not match ``features`` or is given to a model that
            does not handle the missing values, if ``num_bins`` or ``max_iterations`` is
            lower than 1, or if ``tolerance`` is not finite and strictly
            positive.
        RuntimeError: if a pair is not purified after
            ``max_iterations`` iterations.

    Example:
        ```pycon
        >>> from xainam.data import Schema
        >>> import torch
        >>> from xainam.explain import purify
        >>> from xainam.models import NAM
        >>> from xainam.tasks import Regression
        >>> data = torch.rand(100, 2, generator=torch.Generator().manual_seed(0))
        >>> model = NAM(schema=Schema.numeric(2), task=Regression(), pairs="all", hidden_sizes=(4,))
        >>> purified = purify(model, data, num_bins=4)
        >>> bool(torch.allclose(purified(data).outputs, model(data).outputs, atol=1e-5))
        True

        ```
    """
    validate_isinstance(model, AdditiveModel, name="model")
    validate_finite(tolerance, name="tolerance")
    validate_gt(tolerance, 0.0, name="tolerance")
    validate_positive_int(max_iterations, name="max_iterations")
    purified = PurifiedModel(model, num_bins=num_bins)
    validate_feature_shape(features, model.num_features, min_samples=1)
    validate_features(features, missing)
    observed = torch.ones_like(features, dtype=torch.bool) if missing is None else ~missing
    for feature in range(model.num_features):
        values = features[observed[:, feature], feature]
        values = values.to(torch.promote_types(values.dtype, purified.edges.dtype))
        purified.set_edges(feature, compute_bin_edges(values, num_bins))
    purified.eval()
    contributions = purified.model.compute_contributions(
        features, batch_size=batch_size, missing=missing
    )
    bins = purified.compute_bins(move_to_device(features, purified))
    for index, (term, columns) in enumerate(
        zip(purified.pair_terms.tolist(), purified.pair_features.tolist(), strict=True)
    ):
        rows = observed[:, columns].all(dim=1)
        if not purified.active[term] or not rows.any():
            continue
        purified.tables[index] = _purify_pair(
            contributions[rows, term],
            bins[rows.to(bins.device)][:, columns],
            num_bins,
            tolerance=tolerance,
            max_iterations=max_iterations,
        )
    return purified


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
    # ``float32`` cannot resolve a ``tolerance`` below about 1e-7.
    residual = values.detach().cpu()
    residual = residual.to(torch.promote_types(residual.dtype, torch.float32))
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
