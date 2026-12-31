r"""Contain the classification metrics."""

from __future__ import annotations

__all__ = ["accuracy", "auroc"]

import torch


def accuracy(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    r"""Compute the accuracy of a classification with several classes.

    It is the fraction of the rows whose largest score is the one of the
    class of the largest target. Only the order of the scores of a row
    matters, so logits and probabilities give the same result.

    Args:
        prediction: The scores, of shape ``(num_samples, num_classes)``,
            with at least two classes.
        target: The probabilities of the classes, such as one-hot
            labels, with the same shape.

    Returns:
        A scalar tensor on the device of ``prediction``, in the dtype of
            ``prediction`` promoted to at least ``float32``.

    Raises:
        ValueError: if the shapes differ or are not
            ``(num_samples >= 1, num_classes >= 2)``, or if a score or a
            target is NaN or infinite.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.metrics import accuracy
        >>> prediction = torch.tensor([[2.0, 0.0], [0.0, 1.0], [3.0, 1.0]])
        >>> accuracy(prediction, torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]))
        tensor(0.6667)

        ```
    """
    if (
        prediction.shape != target.shape
        or prediction.ndim != 2
        or prediction.shape[0] == 0
        or prediction.shape[1] < 2
    ):
        msg = (
            "Expected scores and targets of the same shape (num_samples >= 1, num_classes >= 2) "
            f"but received {tuple(prediction.shape)} and {tuple(target.shape)}"
        )
        raise ValueError(msg)
    if not (torch.isfinite(prediction).all() and torch.isfinite(target).all()):
        msg = "Expected finite scores and targets but received NaN or infinite values"
        raise ValueError(msg)
    correct = prediction.argmax(dim=1) == target.argmax(dim=1).to(prediction.device)
    return correct.to(torch.promote_types(prediction.dtype, torch.float32)).mean()


def auroc(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    r"""Compute the area under the ROC curve of a binary classification.

    It is the probability that a positive sample has a higher score than
    a negative one, where ties count for one half. Only the order of the
    scores matters, so logits and probabilities give the same result.

    Args:
        prediction: The scores, of shape ``(num_samples,)`` or
            ``(num_samples, 1)``.
        target: The labels, 0 or 1, with the same shape.

    Returns:
        A scalar tensor on the device of ``prediction``, in the dtype of
            ``prediction`` promoted to at least ``float32``.

    Raises:
        ValueError: if the shapes differ or are not supported, if a
            label is not 0 or 1, if only one class is present, or if a
            score is NaN.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.metrics import auroc
        >>> auroc(torch.tensor([0.1, 0.4, 0.35, 0.8]), torch.tensor([0, 0, 1, 1]))
        tensor(0.7500)

        ```
    """
    if prediction.shape != target.shape or not (
        prediction.ndim == 1 or (prediction.ndim == 2 and prediction.shape[1] == 1)
    ):
        msg = (
            "Expected scores and labels of the same shape (num_samples,) or "
            f"(num_samples, 1) but received {tuple(prediction.shape)} and {tuple(target.shape)}"
        )
        raise ValueError(msg)
    scores, labels = prediction.flatten(), target.flatten().to(prediction.device)
    positive = labels == 1
    if not torch.all(positive | (labels == 0)):
        msg = "Expected labels equal to 0 or 1"
        raise ValueError(msg)
    num_positives = int(positive.sum())
    num_negatives = labels.numel() - num_positives
    if num_positives == 0 or num_negatives == 0:
        msg = "The AUROC is not defined when only one class is present"
        raise ValueError(msg)
    if torch.isnan(scores).any():
        msg = "Expected scores without NaN"
        raise ValueError(msg)
    # Rank of each score, where tied scores get their average rank.
    _, inverse, counts = torch.unique(scores, return_inverse=True, return_counts=True)
    # Twice the ranks are integers, so the statistic is exact and only the division is rounded.
    ranks = (2 * counts.cumsum(0) - counts + 1)[inverse]
    u_statistic = ranks[positive].sum() - num_positives * (num_positives + 1)
    dtype = torch.promote_types(prediction.dtype, torch.float32)
    return u_statistic.to(dtype) / (2 * num_positives * num_negatives)
