r"""Contain the losses of the survival analysis with right-censored data.

The target of a sample is the pair ``(time, event)``, where ``event`` is
``1`` if the event happened at ``time`` and ``0`` if the sample is
censored at ``time``.
"""

from __future__ import annotations

__all__ = ["CoxLoss", "CoxTimeLoss", "IPCWBrierLoss"]

import torch
from coola.validation import validate_finite, validate_gt, validate_le

from xainam.data import kaplan_meier
from xainam.losses.base import BaseLoss
from xainam.utils.validation import validate_positive_int, validate_target_shape


class _BaseSurvivalLoss(BaseLoss):
    r"""Define the base class of the survival losses.

    Their targets are not on the scale of their predictions, so they
    have no mean. Their models have one output, unless a subclass sets
    ``num_outputs``.
    """

    num_outputs = 1

    def validate_target(self, target: torch.Tensor) -> None:
        r"""Validate the times and the events.

        Args:
            target: The times and the events, of shape
                ``(num_samples, 2)``.

        Raises:
            ValueError: if ``target`` does not have the shape
                ``(num_samples, 2)``, a value is not finite, or an event
                is not ``0`` or ``1``.
        """
        super().validate_target(target)
        _validate_flags(target, name="events")


class CoxLoss(_BaseSurvivalLoss):
    r"""Implement the negative log partial likelihood of the Cox
    proportional hazards model, with the Breslow handling of ties.

    The prediction is the log relative hazard. The loss is averaged over
    the events of the batch, and the risk set of an event holds the
    samples of the batch with a time at least as large. It is zero for a
    batch without events. A ``NAM`` trained with it is the CoxNAM. The
    likelihood does not depend on the intercept of the model. The samples
    are sorted by time, so the memory grows linearly with their number.

    Raises:
        ValueError: by ``forward``, if the prediction does not have the
            shape ``(batch_size, 1)`` or the target the shape
            ``(batch_size, 2)``.

    Shape:
        - Prediction: ``(batch_size, 1)``.
        - Target: ``(batch_size, 2)``, the times and the events.
        - Output: a scalar.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.losses import CoxLoss
        >>> target = torch.tensor([[1.0, 1.0], [2.0, 0.0]])
        >>> CoxLoss()(torch.zeros(2, 1), target)  # log(2)
        tensor(0.6931)

        ```
    """

    def validate_shapes(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        r"""Validate the shapes of the predictions and the targets.

        Args:
            prediction: The predictions of the model.
            target: The times and the events.

        Raises:
            ValueError: if ``prediction`` does not have the shape
                ``(batch_size, 1)`` or ``target`` the shape
                ``(batch_size, 2)``.
        """
        _validate_survival_shapes(prediction, target, num_outputs=1)

    def compute_loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        dtype = torch.promote_types(prediction.dtype, torch.float32)
        risk = prediction[:, 0].to(dtype)
        times, events = target[:, 0], target[:, 1].to(dtype)
        # The risk set of a sample is a suffix of the samples sorted by time.
        order = times.argsort(stable=True)
        times, risk, events = times[order], risk[order], events[order]
        totals = risk.flip(0).logcumsumexp(dim=0).flip(0)
        # The samples with the same time share the risk set of the first of them.
        log_totals = totals[torch.searchsorted(times.contiguous(), times.contiguous())]
        loss = ((log_totals - risk) * events).sum() / events.sum().clamp(min=1)
        return loss.to(prediction.dtype)


class CoxTimeLoss(_BaseSurvivalLoss):
    r"""Implement the case-control approximation of the partial
    likelihood of the Cox-Time model, where the log relative hazard
    depends on time.

    The predictions are those of the rows built by ``sample_risk_sets``,
    and the target says which group each row belongs to and whether it
    is the case of its group. So the order of the rows does not matter,
    but each group must be complete: one case and ``num_controls``
    controls. The loss is the mean over the groups of
    ``log(sum_j exp(h_j - h_case))``, where the sum includes the case
    (Kvamme et al., 2019). ``split_batches`` never splits a group, so
    ``fit`` can train with it.

    Args:
        num_controls: The number of controls of each case, as passed to
            ``sample_risk_sets``.

    Raises:
        TypeError: if ``num_controls`` is not an integer.
        ValueError: if ``num_controls`` is lower than 1, or by
            ``forward`` if the prediction does not have the shape
            ``(num_groups * (1 + num_controls), 1)`` with at least one
            group, if the target does not have one row of two values per
            prediction, or if a group does not have one case and
            ``num_controls`` controls.

    Shape:
        - Prediction: ``(num_groups * (1 + num_controls), 1)``.
        - Target: ``(num_groups * (1 + num_controls), 2)``, the group and
          the case flag of each row.
        - Output: a scalar.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.losses import CoxTimeLoss
        >>> loss = CoxTimeLoss(num_controls=1)
        >>> target = torch.tensor([[0, 1], [0, 0], [1, 1], [1, 0]])
        >>> loss(torch.zeros(4, 1), target)  # log(2)
        tensor(0.6931)

        ```
    """

    def __init__(self, *, num_controls: int = 1) -> None:
        super().__init__()
        validate_positive_int(num_controls, name="num_controls")
        self.num_controls = num_controls

    def extra_repr(self) -> str:
        return f"num_controls={self.num_controls}"

    def validate_shapes(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        r"""Validate the shapes of the predictions and the targets.

        Args:
            prediction: The predictions of the model.
            target: The group and the case flag of each row.

        Raises:
            ValueError: if ``prediction`` does not have the shape
                ``(num_groups * (1 + num_controls), 1)`` with at least
                one group, or ``target`` the shape
                ``(num_groups * (1 + num_controls), 2)``.
        """
        size = 1 + self.num_controls
        if (
            prediction.ndim != 2
            or prediction.shape[1] != 1
            or prediction.shape[0] == 0
            or prediction.shape[0] % size
            or target.shape != (prediction.shape[0], 2)
        ):
            msg = (
                f"Expected a prediction of shape (num_groups * {size}, 1) and a target of shape "
                f"(num_groups * {size}, 2) but received {tuple(prediction.shape)} and "
                f"{tuple(target.shape)}"
            )
            raise ValueError(msg)

    def validate_target(self, target: torch.Tensor) -> None:
        r"""Validate the groups and the case flags.

        Args:
            target: The group and the case flag of each row, of shape
                ``(num_rows, 2)``.

        Raises:
            ValueError: if ``target`` does not have the shape
                ``(num_rows, 2)``, a value is not finite, or a case flag
                is not ``0`` or ``1``.
        """
        BaseLoss.validate_target(self, target)
        _validate_flags(target, name="case flags")

    def split_batches(
        self,
        target: torch.Tensor,
        batch_size: int,
        *,
        shuffle: bool = True,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, ...]:
        r"""Split the rows into batches of complete groups.

        Args:
            target: The group and the case flag of each row.
            batch_size: The number of rows of a batch. A batch holds as
                many complete groups as fit in it, and at least one, so
                it is larger than ``batch_size`` if a group is.
            shuffle: Whether to shuffle the groups. Without it, the
                groups are in the order of their identifiers.
            generator: The CPU generator of the shuffling.

        Returns:
            The indices of the rows of each batch, on the CPU, the rows
                of a group one after the other with the case first.

        Raises:
            TypeError: if ``batch_size`` is not an integer.
            ValueError: if ``batch_size`` is lower than 1, if ``target``
                does not have the shape ``(num_rows, 2)``, or if a group
                does not have one case and ``num_controls`` controls.

        Example:
            ```pycon
            >>> import torch
            >>> from xainam.losses import CoxTimeLoss
            >>> target = torch.tensor([[0, 1], [1, 1], [0, 0], [1, 0]])
            >>> CoxTimeLoss(num_controls=1).split_batches(target, 3, shuffle=False)
            (tensor([0, 2]), tensor([1, 3]))

            ```
        """
        validate_positive_int(batch_size, name="batch_size")
        if target.ndim != 2 or target.shape[1] != 2:
            msg = f"Expected a target of shape (num_rows, 2) but received {tuple(target.shape)}"
            raise ValueError(msg)
        size = 1 + self.num_controls
        groups = _order_groups(target.cpu(), size).reshape(-1, size)
        if shuffle:
            groups = groups[torch.randperm(len(groups), generator=generator)]
        return tuple(batch.flatten() for batch in groups.split(max(batch_size // size, 1)))

    def compute_loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        dtype = torch.promote_types(prediction.dtype, torch.float32)
        groups = prediction.to(dtype)[_order_groups(target, 1 + self.num_controls), 0]
        groups = groups.reshape(-1, 1 + self.num_controls)
        return (groups - groups[:, :1]).logsumexp(dim=1).mean().to(prediction.dtype)


def _order_groups(target: torch.Tensor, size: int) -> torch.Tensor:
    r"""Compute the order of the rows that puts the groups one after the
    other, the case first.

    Args:
        target: The group and the case flag of each row, of shape
            ``(num_rows, 2)``.
        size: The number of rows of a group.

    Returns:
        The indices of the rows, of shape ``(num_rows,)``.

    Raises:
        ValueError: if a case flag is not ``0`` or ``1``, or if a group
            does not have ``size`` rows with one case.
    """
    case = target[:, 1]
    _, group, counts = target[:, 0].unique(return_inverse=True, return_counts=True)
    num_cases = torch.zeros_like(counts).index_add(0, group, (case == 1).long())
    if not (
        ((case == 0) | (case == 1)).all() and (counts == size).all() and (num_cases == 1).all()
    ):
        msg = f"Expected groups of {size} rows with one case each, and case flags equal to 0 or 1"
        raise ValueError(msg)
    return torch.argsort(group * 2 + (case == 0).long(), stable=True)


class IPCWBrierLoss(_BaseSurvivalLoss):
    r"""Implement the Brier score of the cumulative distribution of the
    event time at several evaluation times, with inverse probability of
    censoring weighting.

    The prediction has one logit per evaluation time ``t_k``, whose
    sigmoid ``p_k`` is the probability of an event before ``t_k``
    (Van Ness et al., 2024). A sample still at risk at ``t_k`` is
    penalized by ``p_k**2 / G(t_k)``, a sample with an event before
    ``t_k`` by ``(1 - p_k)**2 / G(time)``, and a sample censored before
    ``t_k`` is left out. ``G`` is the probability not to be censored,
    estimated with Kaplan-Meier on the training outcomes. The loss is the
    mean over the samples and the evaluation times.

    Args:
        times: The times of the training data, of shape
            ``(num_samples,)``.
        events: The event indicators of the training data, of the same
            shape.
        num_eval_times: The maximum number of evaluation times, taken at
            quantiles of the event times.
        min_probability: The smallest value of ``G``, which bounds the
            weights.

    Raises:
        TypeError: if ``num_eval_times`` is not an integer.
        ValueError: if the outcomes are invalid or have no event, if
            ``num_eval_times`` is lower than 1, if ``min_probability`` is
            not in ``(0, 1]``, or by ``forward`` if the prediction does
            not have the shape ``(batch_size, len(eval_times))`` or the
            target the shape ``(batch_size, 2)``.

    Shape:
        - Prediction: ``(batch_size, len(eval_times))``.
        - Target: ``(batch_size, 2)``, the times and the events.
        - Output: a scalar.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.losses import IPCWBrierLoss
        >>> times = torch.tensor([1.0, 2.0, 3.0, 4.0])
        >>> events = torch.tensor([1, 1, 1, 1])
        >>> loss = IPCWBrierLoss(times, events, num_eval_times=3)
        >>> loss.eval_times
        tensor([1.7500, 2.5000, 3.2500])
        >>> loss(torch.zeros(4, 3), torch.stack([times, events], dim=1))
        tensor(0.2500)

        ```
    """

    def __init__(
        self,
        times: torch.Tensor,
        events: torch.Tensor,
        *,
        num_eval_times: int = 10,
        min_probability: float = 1e-3,
    ) -> None:
        super().__init__()
        validate_positive_int(num_eval_times, name="num_eval_times")
        validate_finite(min_probability, name="min_probability")
        validate_gt(min_probability, 0.0, name="min_probability")
        validate_le(min_probability, 1.0, name="min_probability")
        censor_times, censor_survival = kaplan_meier(times, 1 - events.long())
        # ``censor_times`` has the dtype of the times, promoted to at least ``float32``.
        event_times = times.detach().cpu().to(censor_times.dtype)[events.cpu() == 1]
        if len(event_times) == 0:
            msg = "Expected at least one event"
            raise ValueError(msg)
        levels = torch.arange(1, num_eval_times + 1, dtype=event_times.dtype) / (num_eval_times + 1)
        eval_times = torch.quantile(event_times, levels).unique()
        self.min_probability = float(min_probability)
        dtype = torch.get_default_dtype()
        self.register_buffer("eval_times", eval_times.to(dtype))
        self.register_buffer("censor_times", censor_times.to(dtype))
        # The probability before the first time is one.
        survival = torch.cat([censor_survival.new_ones(1), censor_survival])
        self.register_buffer("censor_survival", survival.to(dtype))
        self.eval_times: torch.Tensor
        self.censor_times: torch.Tensor
        self.censor_survival: torch.Tensor
        self.num_outputs = len(self.eval_times)

    def validate_shapes(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        r"""Validate the shapes of the predictions and the targets.

        Args:
            prediction: The predictions of the model.
            target: The times and the events.

        Raises:
            ValueError: if ``prediction`` does not have the shape
                ``(batch_size, len(eval_times))`` or ``target`` the shape
                ``(batch_size, 2)``.
        """
        _validate_survival_shapes(prediction, target, num_outputs=len(self.eval_times))

    def compute_censoring_survival(self, times: torch.Tensor) -> torch.Tensor:
        r"""Compute the probability not to be censored at some times.

        Args:
            times: The times.

        Returns:
            The probabilities, at least ``min_probability``, with the
                shape of ``times``.
        """
        index = torch.searchsorted(self.censor_times, times.contiguous(), right=True)
        return self.censor_survival[index].clamp(min=self.min_probability)

    def compute_loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        times = target[:, :1].to(self.censor_times.dtype)
        events = target[:, 1:] == 1
        probability = prediction.sigmoid()
        at_risk = times > self.eval_times
        happened = ~at_risk & events
        weights_at_risk = self.compute_censoring_survival(self.eval_times)
        weights_happened = self.compute_censoring_survival(times)
        errors = torch.where(at_risk, probability.square() / weights_at_risk, 0.0) + torch.where(
            happened, (1 - probability).square() / weights_happened, 0.0
        )
        return errors.mean().to(prediction.dtype)


def _validate_survival_shapes(
    prediction: torch.Tensor, target: torch.Tensor, *, num_outputs: int
) -> None:
    r"""Validate the shapes of the predictions and the survival targets.

    Args:
        prediction: The predictions of the model.
        target: The times and the events.
        num_outputs: The expected number of outputs.

    Raises:
        ValueError: if ``prediction`` does not have the shape
            ``(batch_size, num_outputs)`` or ``target`` the shape
            ``(batch_size, 2)``.
    """
    if (
        prediction.ndim != 2
        or prediction.shape[1] != num_outputs
        or target.shape != (prediction.shape[0], 2)
    ):
        msg = (
            f"Expected a prediction of shape (batch_size, {num_outputs}) and a target of shape "
            f"(batch_size, 2) but received {tuple(prediction.shape)} and {tuple(target.shape)}"
        )
        raise ValueError(msg)


def _validate_flags(target: torch.Tensor, *, name: str) -> None:
    r"""Validate the shape of survival targets and the flags of their
    second column.

    Args:
        target: The targets.
        name: The name of the flags, used in the error message.

    Raises:
        ValueError: if ``target`` does not have the shape
            ``(num_samples, 2)`` or a flag is not ``0`` or ``1``.
    """
    validate_target_shape(target, (len(target), 2))
    flags = target[:, 1]
    if not ((flags == 0) | (flags == 1)).all():
        msg = f"Expected {name} equal to 0 or 1"
        raise ValueError(msg)
