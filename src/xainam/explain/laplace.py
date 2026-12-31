r"""Contain the Laplace approximation of an additive model (LA-NAM).

Reference: Improving Neural Additive Models with Bayesian Principles.
Bouchiat K., Immer A., Yèche H., Rätsch G., Fortuin V. ICML 2024. (
https://arxiv.org/pdf/2305.16905)
"""

from __future__ import annotations

__all__ = ["LaplaceApproximation"]

import copy
import math
from typing import NamedTuple

import torch
from coola.validation import (
    validate_finite,
    validate_ge,
    validate_gt,
    validate_int,
    validate_isinstance,
)
from torch.func import functional_call, grad, vmap
from torch.nn import functional

from xainam.losses import BCEWithLogitsLoss, MSELoss
from xainam.models import AdditiveModel
from xainam.utils.capabilities import HasTermParameters, require_capability
from xainam.utils.device import move_to_device
from xainam.utils.missing import call_with_mask, split_with_mask, validate_features
from xainam.utils.parameters import collect_structural_parameters
from xainam.utils.validation import (
    validate_feature_shape,
    validate_positive_int,
    validate_single_output,
)


class _TermCurvature(NamedTuple):
    r"""Define what ``fit`` keeps for a term.

    Attributes:
        eigenvalues: The eigenvalues of the curvature of the term, for
            a noise of standard deviation 1.
        eigenvectors: The eigenvectors of the curvature.
        squared_norm: The squared norm of the parameters of the term.
    """

    eigenvalues: torch.Tensor
    eigenvectors: torch.Tensor
    squared_norm: float


class LaplaceApproximation:
    r"""Implement the linearized Laplace approximation of a trained
    additive model.

    The model is linearized around its parameters, and the posterior of
    the parameters of each term ``t`` is a Gaussian with the precision
    ``J_t^T diag(h) J_t + prior_precision[t] I``, where ``J_t`` is the
    Jacobian of the contributions of the term with respect to its
    parameters and ``h`` is the second derivative of the negative
    log-likelihood: ``1 / noise_std**2`` for the Gaussian likelihood of
    a regression (``MSELoss``), ``p (1 - p)`` for the Bernoulli one of a
    binary classification (``BCEWithLogitsLoss``). The terms are independent in the
    posterior, so each shape function has its own variance, and their
    sum is the variance of the prediction.

    The model is expected to be trained to the most probable parameters,
    for example with ``GaussianPriorPenalty``. The structural parameters,
    such as the intercept, the knots of splines or the gates of
    ``GrandSlamin``, are treated as known, fixed at their trained values:
    the variances do not include their uncertainty.

    ``fit`` copies the model: the approximation describes the fitted
    model, and further training of the original one does not change its
    results. Call ``fit`` again to describe the new parameters. The
    copy takes the memory of one more model.

    Each term has a full ``P x P`` curvature matrix, where ``P`` is its
    number of parameters, instead of the Kronecker-factored one of the
    paper. Use small subnetworks: the paper uses one hidden layer of 64
    units.

    The curvature of each term is kept as a square root, computed with
    QR decompositions and then a singular value decomposition. All the
    computations are done on the CPU, in the dtype of the predictions of
    the model promoted to at least ``float32``. Convert the model and the
    data with ``double()`` to compute in ``float64``.

    Note:
        In ``float32``, the variances can be inaccurate when the prior
        precision is weak: in a test with 1e5 samples, they were off by
        2% at a precision of 1e-3 and by 95% at 1e-6.

    Args:
        model: An additive model with one output, whose trainable
            parameters each belong to a term, except the structural
            ones. ``NAM`` with pairs are such models.
        loss: The loss that the model was trained with, which gives the
            likelihood: ``MSELoss`` for a regression (Gaussian) or
            ``BCEWithLogitsLoss`` for a binary classification with logits
            (Bernoulli).
        prior_precision: The initial precision of the prior of the
            parameters of every term.
        noise_std: The initial standard deviation of the noise of a
            Gaussian likelihood. It is ignored for a Bernoulli one.

    Raises:
        TypeError: if the model has no parameter specific to each term,
            does not have one output, or has a trainable weight that does
            not belong to a term, or if ``loss`` is not one of the
            supported losses.
        ValueError: if ``prior_precision`` or ``noise_std`` is not finite
            and strictly positive.

    Example:
        ```pycon
        >>> import torch
        >>> from xainam.explain import LaplaceApproximation
        >>> from xainam.losses import MSELoss
        >>> from xainam.models import NAM
        >>> features = torch.rand(20, 2, generator=torch.Generator().manual_seed(0))
        >>> model = NAM(num_features=2, hidden_sizes=(8,))
        >>> laplace = LaplaceApproximation(model, loss=MSELoss())
        >>> laplace.fit(features, features.sum(dim=1, keepdim=True))
        >>> laplace.optimize_hyperparameters(num_steps=5)
        >>> laplace.prior_precision.shape
        torch.Size([2])
        >>> laplace.contribution_variance(features).shape
        torch.Size([20, 2, 1])
        >>> laplace.variance(features).shape
        torch.Size([20, 1])
        >>> laplace.sample_contributions(features, num_samples=10).shape
        torch.Size([10, 20, 2, 1])

        ```
    """

    def __init__(
        self,
        model: AdditiveModel,
        *,
        loss: MSELoss | BCEWithLogitsLoss,
        prior_precision: float = 1.0,
        noise_std: float = 1.0,
    ) -> None:
        validate_isinstance(loss, (MSELoss, BCEWithLogitsLoss), name="loss")
        validate_finite(prior_precision, name="prior_precision")
        validate_gt(prior_precision, 0.0, name="prior_precision")
        validate_finite(noise_std, name="noise_std")
        validate_gt(noise_std, 0.0, name="noise_std")
        validate_isinstance(model, AdditiveModel, name="model")
        additive = require_capability(model, HasTermParameters)
        validate_single_output(model.num_outputs, name=type(model).__qualname__)
        covered = {id(parameter) for parameter, _ in additive.term_parameters()}
        covered |= {id(parameter) for parameter in collect_structural_parameters(model)}
        shared = [
            name
            for name, parameter in model.named_parameters()
            if parameter.requires_grad and id(parameter) not in covered
        ]
        if shared:
            msg = (
                f"{type(model).__qualname__} has parameters that do not belong to a term: {shared}"
            )
            raise TypeError(msg)
        self.model = model
        self._fitted: AdditiveModel = model
        self.loss = loss
        self._prior_precision = torch.full(
            (model.num_terms,), float(prior_precision), dtype=torch.float32
        )
        self._noise_std = float(noise_std)
        self._terms: list[_TermCurvature] = []
        self._num_samples = 0
        # The sum of squared errors (Gaussian) or the log-likelihood (Bernoulli).
        self._data_fit = 0.0

    @property
    def prior_precision(self) -> torch.Tensor:
        r"""The precision of the prior of each term, of shape
        ``(num_terms,)``.

        A large value means that the term is shrunk to zero.
        """
        return self._prior_precision.clone()

    @property
    def noise_std(self) -> float:
        r"""The standard deviation of the noise of the Gaussian
        likelihood."""
        return self._noise_std

    def fit(
        self,
        features: torch.Tensor,
        target: torch.Tensor,
        *,
        batch_size: int = 1024,
        missing: torch.Tensor | None = None,
    ) -> None:
        r"""Compute the curvature of the likelihood on the training data.

        Args:
            features: The features of the training data, of shape
                ``(num_samples, num_features)``.
            target: The targets, of shape ``(num_samples, 1)``.
            batch_size: The number of samples processed at once.
            missing: The mask of the missing values of ``features``, of the
                same shape and type ``bool``. ``features`` must be NaN exactly
                where it is ``True``. ``None`` gives no mask.

        Raises:
            TypeError: if ``batch_size`` is not an integer.
            ValueError: if ``batch_size`` is lower than 1, if
                ``features`` does not have the shape
                ``(num_samples, num_features)`` or has no sample, or if
                ``target`` does not have the shape ``(num_samples, 1)``.
            RuntimeError: if no parameter specific to a term is
                trainable, for example after
                ``model.requires_grad_(False)``.
            ValueError: if a mask does not match its features (see
                ``validate_features``), or is given to a model that does
                not handle the missing values.
        """
        validate_positive_int(batch_size, name="batch_size")
        validate_feature_shape(features, self.model.num_features, min_samples=1)
        if target.shape != (features.shape[0], 1):
            msg = (
                f"Expected a target of shape ({features.shape[0]}, 1) "
                f"but received {tuple(target.shape)}"
            )
            raise ValueError(msg)

        additive = require_capability(self.model, HasTermParameters)
        if not any(parameter.requires_grad for parameter, _ in additive.term_parameters()):
            msg = (
                f"{type(self.model).__qualname__} has no trainable parameter specific to a term: "
                "call requires_grad_(True) on the model before fit"
            )
            raise RuntimeError(msg)

        validate_features(features, missing)
        self.loss.validate_target(target)

        # The copy is what the curvature describes, so later changes of the model cannot mix in.
        fitted = copy.deepcopy(self.model).eval()
        roots: list[torch.Tensor] = []
        data_fit = 0.0
        for (batch, mask), batch_target in zip(
            split_with_mask(features, missing, batch_size), target.split(batch_size), strict=True
        ):
            jacobians = self._compute_jacobians(fitted, batch, missing=mask)
            prediction = self._predict(fitted, batch, missing=mask)
            batch_target = batch_target.detach().cpu().to(prediction.dtype)  # noqa: PLW2901
            if isinstance(self.loss, MSELoss):
                weight = torch.ones_like(prediction)
                data_fit += (batch_target - prediction).square().sum().item()
            else:
                probability = torch.sigmoid(prediction)
                weight = probability * (1.0 - probability)
                data_fit -= functional.binary_cross_entropy_with_logits(
                    prediction, batch_target, reduction="sum"
                ).item()
            if not roots:
                roots = [j.new_zeros((j.shape[1], j.shape[1])) for j in jacobians]
            # The square root ``R`` of the curvature ``R^T R`` keeps the precision that forming
            # ``J^T J`` would lose, as it has the square of the condition number of ``J``.
            roots = [
                torch.linalg.qr(torch.cat([root, weight.sqrt() * jacobian]), mode="r").R
                for root, jacobian in zip(roots, jacobians, strict=True)
            ]

        dtype = roots[0].dtype
        norms = torch.zeros(self.model.num_terms, dtype=dtype)
        for parameter, terms in fitted.term_parameters():
            if parameter.requires_grad:
                squares = parameter.detach().cpu().to(dtype).square().flatten(1).sum(dim=1)
                norms.index_add_(0, terms.cpu(), squares)
        self._fitted = fitted
        self._terms = []
        for root, norm in zip(roots, norms.tolist(), strict=True):
            _, singular_values, right = torch.linalg.svd(root)
            self._terms.append(_TermCurvature(singular_values.square(), right.T, norm))
        self._prior_precision = self._prior_precision.to(dtype)
        self._num_samples = features.shape[0]
        self._data_fit = data_fit

    def log_marginal_likelihood(self) -> torch.Tensor:
        r"""Compute the Laplace approximation of the log marginal
        likelihood of the training data.

        It compares hyperparameters, or models, without validation data.

        Returns:
            A scalar tensor, in the dtype of the computations.

        Raises:
            RuntimeError: if ``fit`` has not been called.
        """
        self._check_fitted()
        return self._compute_log_marginal_likelihood(
            self._prior_precision, self._prior_precision.new_tensor(self._noise_std)
        )

    def optimize_hyperparameters(self, *, num_steps: int = 30, learning_rate: float = 0.1) -> None:
        r"""Maximize the marginal likelihood over the prior precision of
        each term and, for a Gaussian likelihood, the noise.

        It is the empirical Bayes of the paper, with Adam on the
        logarithms of the hyperparameters. The paper alternates it with
        the training of the model: 30 steps every 100 epochs. Use
        ``prior_precision`` to update the ``GaussianPriorPenalty`` of the
        next epochs, then call ``fit`` again.

        Note:
            In ``float32``, the result can be inaccurate when the prior
            precision of a term becomes weak (see the class).

        Args:
            num_steps: The number of steps of Adam.
            learning_rate: The learning rate of Adam.

        Raises:
            TypeError: if ``num_steps`` is not an integer.
            ValueError: if ``num_steps`` is negative, or if
                ``learning_rate`` is not finite and strictly positive.
            RuntimeError: if ``fit`` has not been called.
        """
        validate_int(num_steps, name="num_steps")
        validate_ge(num_steps, 0, name="num_steps")
        validate_finite(learning_rate, name="learning_rate")
        validate_gt(learning_rate, 0.0, name="learning_rate")
        self._check_fitted()
        with torch.enable_grad():
            log_precision = self._prior_precision.log().requires_grad_()
            log_noise = log_precision.new_tensor(math.log(self._noise_std))
            parameters = [log_precision]
            if isinstance(self.loss, MSELoss):
                parameters.append(log_noise.requires_grad_())
            optimizer = torch.optim.Adam(parameters, lr=learning_rate, maximize=True)
            for _ in range(num_steps):
                optimizer.zero_grad()
                self._compute_log_marginal_likelihood(
                    log_precision.exp(), log_noise.exp()
                ).backward()
                optimizer.step()
        self._prior_precision = log_precision.detach().exp()
        self._noise_std = log_noise.detach().exp().item()

    def contribution_variance(
        self,
        features: torch.Tensor,
        *,
        batch_size: int = 1024,
        missing: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""Compute the posterior variance of the contribution of each
        term.

        It is the variance of the shape functions, without the noise.
        Centering the model does not change it.

        Args:
            features: The features, of shape
                ``(batch_size, num_features)``.
            batch_size: The number of samples processed at once.
            missing: The mask of the missing values of ``features``, of the
                same shape and type ``bool``. ``features`` must be NaN exactly
                where it is ``True``. ``None`` gives no mask.

        Returns:
            The variances, of shape ``(batch_size, num_terms, 1)``, on
                the device and with the dtype of ``features``.

        Raises:
            TypeError: if ``batch_size`` is not an integer.
            ValueError: if ``batch_size`` is lower than 1, or if
                ``features`` does not have the shape
                ``(batch_size, num_features)``.
            RuntimeError: if ``fit`` has not been called.
            ValueError: if a mask does not match its features (see
                ``validate_features``), or is given to a model that does
                not handle the missing values.
        """
        validate_positive_int(batch_size, name="batch_size")
        validate_feature_shape(features, self.model.num_features)
        self._check_fitted()
        validate_features(features, missing)
        if features.shape[0] == 0:
            return features.new_zeros((0, self.model.num_terms, 1))
        posterior = self._compute_posterior_variances()
        variances = []
        for batch, mask in split_with_mask(features, missing, batch_size):
            columns = [
                (jacobian @ term.eigenvectors).square().matmul(variance)
                for jacobian, term, variance in zip(
                    self._compute_jacobians(self._fitted, batch, missing=mask),
                    self._terms,
                    posterior,
                    strict=True,
                )
            ]
            variances.append(torch.stack(columns, dim=1).unsqueeze(-1))
        result = torch.cat(variances).to(features.dtype)
        return result.to(features.device)

    def variance(
        self,
        features: torch.Tensor,
        *,
        batch_size: int = 1024,
        missing: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""Compute the posterior variance of the prediction.

        It is the sum of the variances of the terms, without the noise.
        Add ``noise_std**2`` for the variance of a new observation of a
        Gaussian likelihood.

        Args:
            features: The features, of shape
                ``(batch_size, num_features)``.
            batch_size: The number of samples processed at once.
            missing: The mask of the missing values of ``features``, of the
                same shape and type ``bool``. ``features`` must be NaN exactly
                where it is ``True``. ``None`` gives no mask.

        Returns:
            The variances, of shape ``(batch_size, 1)``.

        Raises:
            TypeError: if ``batch_size`` is not an integer.
            ValueError: if ``batch_size`` is lower than 1, or if
                ``features`` does not have the shape
                ``(batch_size, num_features)``.
            RuntimeError: if ``fit`` has not been called.
            ValueError: if a mask does not match its features (see
                ``validate_features``), or is given to a model that does
                not handle the missing values.
        """
        return self.contribution_variance(features, batch_size=batch_size, missing=missing).sum(
            dim=1
        )

    def sample_contributions(
        self,
        input: torch.Tensor,  # noqa: A002
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
        missing: torch.Tensor | None = None,
        batch_size: int = 4096,
    ) -> torch.Tensor:
        r"""Compute the contributions with weights drawn from their
        posterior.

        The weights are drawn once per sample and applied to all the
        rows, with the linearization of the model, so the variance of the
        samples tends to ``contribution_variance``. Pass a ``generator``
        or use ``torch.manual_seed`` to reproduce the samples.

        Args:
            input: The features, of shape
                ``(batch_size, num_features)``.
            num_samples: The number of sets of weights.
            generator: The random number generator of the weights.
                ``None`` uses the global generator of the CPU.
            missing: The mask of the missing values of ``input``, of the
                same shape and type ``bool``. ``None`` gives no mask.
            batch_size: The number of rows evaluated at once. The samples
                do not depend on it.

        Returns:
            The contributions, of shape
                ``(num_samples, batch_size, num_terms, 1)``, on the
                device and with the dtype of ``input``.

        Raises:
            TypeError: if ``num_samples`` or ``batch_size`` is not an
                integer.
            ValueError: if ``num_samples`` or ``batch_size`` is lower than
                1, if ``input`` does not have the shape
                ``(batch_size, num_features)``, or if a mask does not
                match its features or is not handled by the model.
            RuntimeError: if ``fit`` has not been called.
        """
        validate_positive_int(num_samples, name="num_samples")
        validate_positive_int(batch_size, name="batch_size")
        validate_feature_shape(input, self.model.num_features)
        self._check_fitted()
        validate_features(input, missing)
        device = "cpu" if generator is None else generator.device
        deviations = []
        for term, variance in zip(self._terms, self._compute_posterior_variances(), strict=True):
            noise = torch.randn(
                (len(variance), num_samples), generator=generator, device=device
            ).to(variance)
            deviations.append(term.eigenvectors @ (variance.sqrt().unsqueeze(1) * noise))
        batches = []
        for batch, mask in split_with_mask(input, missing, batch_size):
            with torch.no_grad():
                values = move_to_device(batch, self._fitted)
                contributions = call_with_mask(self._fitted, values, mask).contributions.cpu()
            columns = [
                jacobian @ deviation
                for jacobian, deviation in zip(
                    self._compute_jacobians(self._fitted, batch, missing=mask),
                    deviations,
                    strict=True,
                )
            ]
            # (rows, num_terms, num_samples) -> (num_samples, rows, num_terms, 1)
            shifts = torch.stack(columns, dim=1).permute(2, 0, 1).unsqueeze(-1)
            samples = contributions.to(shifts.dtype) + shifts
            batches.append(samples.to(input.dtype).to(input.device))
        return torch.cat(batches, dim=1)

    def _compute_posterior_variances(self) -> list[torch.Tensor]:
        r"""Compute the posterior variances of the parameters of each
        term, along the eigenvectors of its curvature.

        Returns:
            One tensor of shape ``(num_parameters_of_the_term,)`` per
                term.
        """
        scale = self._noise_std**-2 if isinstance(self.loss, MSELoss) else 1.0
        return [
            1.0 / (term.eigenvalues * scale + precision)
            for term, precision in zip(self._terms, self._prior_precision, strict=True)
        ]

    def _compute_log_marginal_likelihood(
        self, precision: torch.Tensor, noise_std: torch.Tensor
    ) -> torch.Tensor:
        r"""Compute the Laplace approximation of the log marginal
        likelihood for given hyperparameters.

        It is the log-likelihood plus, for each term,
        ``P / 2 log(precision) - precision / 2 ||theta||^2
        - 1 / 2 log det(H)``, where ``H`` is the precision of the
        posterior.

        Args:
            precision: The precision of the prior of each term, of shape
                ``(num_terms,)``.
            noise_std: The standard deviation of the noise. It is ignored
                for a Bernoulli likelihood.

        Returns:
            A scalar tensor.
        """
        if isinstance(self.loss, MSELoss):
            scale = noise_std**-2
            result = (
                -self._num_samples * (0.5 * math.log(2 * math.pi) + noise_std.log())
                - self._data_fit * scale / 2
            )
        else:
            scale = precision.new_ones(())
            result = scale * self._data_fit
        for term, value in zip(self._terms, precision, strict=True):
            result = result + 0.5 * (
                term.eigenvalues.shape[0] * value.log()
                - value * term.squared_norm
                - (term.eigenvalues * scale + value).log().sum()
            )
        return result

    def _check_fitted(self) -> None:
        r"""Check that the curvature has been computed.

        Raises:
            RuntimeError: if ``fit`` has not been called.
        """
        if not self._terms:
            msg = "The approximation is not fitted: call fit first"
            raise RuntimeError(msg)

    @torch.no_grad()
    def _predict(
        self,
        model: AdditiveModel,
        features: torch.Tensor,
        *,
        missing: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""Compute the predictions of the model without dropout.

        Args:
            model: The model, in evaluation mode.
            features: The features.
            missing: The mask of the missing values of ``features``.

        Returns:
            The predictions, on CPU, in at least ``float32``.
        """
        features = move_to_device(features, model)
        prediction = call_with_mask(model, features, missing).prediction.cpu()
        return prediction.to(torch.promote_types(prediction.dtype, torch.float32))

    def _compute_jacobians(
        self,
        model: AdditiveModel,
        features: torch.Tensor,
        *,
        missing: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        r"""Compute the Jacobian of the contribution of each term with
        respect to its parameters.

        Args:
            model: The model, in evaluation mode.
            features: The features, of shape
                ``(batch_size, num_features)``.
            missing: The mask of the missing values of ``features``.

        Returns:
            For each term, a tensor of shape
                ``(batch_size, num_parameters_of_the_term)``, on CPU, in
                at least ``float32``.
        """
        features = move_to_device(features, model)
        names = {id(parameter): name for name, parameter in model.named_parameters()}
        groups = [
            (names[id(parameter)], terms)
            for parameter, terms in model.term_parameters()
            if parameter.requires_grad
        ]
        parameters = {name: model.get_parameter(name).detach() for name, _ in groups}

        def total(
            values: dict[str, torch.Tensor],
            row: torch.Tensor,
            row_missing: torch.Tensor | None = None,
        ) -> torch.Tensor:
            r"""Compute the sum of the contributions of one sample.

            Args:
                values: The parameters of the terms, by name.
                row: The features of the sample, of shape
                    ``(num_features,)``.
                row_missing: The mask of the missing values of the
                    sample.

            Returns:
                The sum of the contributions, a scalar.
            """
            kwargs = {} if row_missing is None else {"missing": row_missing.unsqueeze(0)}
            output = functional_call(model, values, (row.unsqueeze(0),), kwargs)
            return output.contributions.sum()

        # A row of a parameter only changes the contribution of its own term, so the gradient
        # of the sum of the contributions contains the gradient of every term.
        if missing is None:
            gradients = vmap(grad(total), in_dims=(None, 0))(parameters, features)
        else:
            gradients = vmap(grad(total), in_dims=(None, 0, 0))(
                parameters, features, missing.to(features.device)
            )
        dtype = torch.float32
        for name, _ in groups:
            dtype = torch.promote_types(dtype, gradients[name].dtype)
        return [
            torch.cat(
                [
                    gradients[name][:, terms.to(gradients[name].device) == term].flatten(1).cpu()
                    for name, terms in groups
                ],
                dim=1,
            ).to(dtype)
            for term in range(model.num_terms)
        ]
