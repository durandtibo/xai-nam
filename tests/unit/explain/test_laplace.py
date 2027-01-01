from __future__ import annotations

from typing import Any

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.utils.tensor import get_available_devices

from tests.helpers import (
    SIZES,
    as_table,
    get_shape_module,
    make_generator,
    make_missing_data,
    make_missing_model,
)
from xainam.data import Schema
from xainam.explain import LaplaceApproximation
from xainam.models import NAM, NBM, SPAM
from xainam.shapes import MLPShapeModule
from xainam.tasks import Binary, Gaussian, Multiclass, Regression, Task

NOISE_STD = 0.5
PRECISION = 2.0


def _data(num_features: int = 2, num_samples: int = 6) -> tuple[torch.Tensor, torch.Tensor]:
    features = torch.rand(num_samples, num_features, generator=make_generator()) * 2 - 1
    return features, features.sum(dim=1, keepdim=True)


def _nam(num_features: int = 2, task: Task | None = None, **kwargs: Any) -> NAM:
    torch.manual_seed(0)
    task = Regression() if task is None else task
    return NAM(Schema.numeric(num_features), task, hidden_sizes=(3,), **kwargs)


def _linear_problem() -> tuple[NAM, torch.Tensor, torch.Tensor]:
    r"""Create ``f(x) = w x`` with ``w`` at its most probable value,
    where the Laplace approximation is exact."""
    x = torch.tensor([[1.0], [2.0], [-1.0]], dtype=torch.float64)
    y = torch.tensor([[2.0], [3.0], [-1.0]], dtype=torch.float64)
    model = NAM(Schema.numeric(1), Regression(), hidden_sizes=()).double()
    # w = sum(x y) / (sum(x^2) + precision * noise_std^2) = 9 / 6.5
    with torch.no_grad():
        next(iter(get_shape_module(model, MLPShapeModule).parameters())).fill_(9 / 6.5)
    return model, x, y


def _fit_linear() -> tuple[LaplaceApproximation, torch.Tensor]:
    model, x, y = _linear_problem()
    laplace = LaplaceApproximation(model, prior_precision=PRECISION, noise_std=NOISE_STD)
    laplace.fit(as_table(laplace.model, x, y))
    return laplace, x


##########################################
#     Tests for LaplaceApproximation     #
##########################################


def test_laplace_linear_variance() -> None:
    laplace, x = _fit_linear()
    # x^2 / (sum(x^2) / noise_std^2 + precision) = x^2 / 26
    assert objects_are_allclose(laplace.variance(as_table(laplace.model, x)), x.square() / 26)


def test_laplace_linear_log_marginal_likelihood() -> None:
    laplace, x = _fit_linear()
    _, _, y = _linear_problem()
    covariance = NOISE_STD**2 * torch.eye(3, dtype=torch.float64) + x @ x.T / PRECISION
    exact = torch.distributions.MultivariateNormal(torch.zeros(3, dtype=torch.float64), covariance)
    assert objects_are_allclose(laplace.log_marginal_likelihood(), exact.log_prob(y[:, 0]))


@pytest.mark.parametrize("task", [Regression(), Binary()], ids=repr)
def test_laplace_variance_matches_brute_force(task: Regression | Binary) -> None:
    model = _nam(task=task).double()
    features, _ = _data()
    features = features.double()
    target = (features[:, :1] > 0).double()
    laplace = LaplaceApproximation(model, prior_precision=PRECISION, noise_std=NOISE_STD)
    laplace.fit(as_table(laplace.model, features, target))

    model.eval()
    parameters = list(get_shape_module(model, MLPShapeModule).parameters())
    probability = torch.sigmoid(model(features).outputs[:, 0]).detach()
    hessian = (
        torch.full((6,), NOISE_STD**-2, dtype=torch.float64)
        if isinstance(task, Regression)
        else probability * (1 - probability)
    )
    expected = []
    for term in range(2):
        jacobian = torch.stack(
            [
                torch.cat(
                    [
                        g[term].flatten()
                        for g in torch.autograd.grad(
                            model(row[None]).contributions[0, term, 0], parameters
                        )
                    ]
                )
                for row in features
            ]
        )
        precision = (jacobian * hessian[:, None]).T @ jacobian
        precision += PRECISION * torch.eye(len(precision), dtype=torch.float64)
        expected.append((jacobian @ torch.linalg.inv(precision) * jacobian).sum(dim=1))
    assert objects_are_allclose(
        laplace.contribution_variance(as_table(laplace.model, features)),
        torch.stack(expected, dim=1).unsqueeze(-1),
    )


def test_laplace_bernoulli_log_marginal_likelihood() -> None:
    model = NAM(Schema.numeric(1), Binary(), hidden_sizes=()).double()
    with torch.no_grad():
        next(iter(get_shape_module(model, MLPShapeModule).parameters())).fill_(0.0)
    laplace = LaplaceApproximation(model)
    x = torch.ones(4, 1, dtype=torch.float64)
    laplace.fit(as_table(laplace.model, x, torch.ones(4, 1, dtype=torch.float64)))
    # 4 log(0.5) - 0.5 log(4 * 0.25 + 1)
    assert objects_are_allclose(
        laplace.log_marginal_likelihood(), torch.tensor(-3.119162312519754, dtype=torch.float64)
    )


def test_laplace_variance_is_the_sum_over_terms() -> None:
    features, target = _data()
    laplace = LaplaceApproximation(_nam())
    laplace.fit(as_table(laplace.model, features, target))
    assert objects_are_equal(
        laplace.variance(as_table(laplace.model, features)),
        laplace.contribution_variance(as_table(laplace.model, features)).sum(dim=1),
    )


@pytest.mark.parametrize("batch_size", [1, 4, 100])
def test_laplace_does_not_depend_on_the_batch_size(batch_size: int) -> None:
    features, target = _data()
    model = _nam()
    reference = LaplaceApproximation(model)
    reference.fit(as_table(reference.model, features, target))
    laplace = LaplaceApproximation(model)
    laplace.fit(as_table(laplace.model, features, target), batch_size=batch_size)
    assert objects_are_allclose(
        laplace.contribution_variance(as_table(laplace.model, features), batch_size=batch_size),
        reference.contribution_variance(as_table(reference.model, features)),
        atol=1e-5,
    )


def test_laplace_ignores_dropout_and_restores_the_mode() -> None:
    features, target = _data()
    model = _nam(dropout=0.5, term_dropout=0.5).train()
    laplace = LaplaceApproximation(model)
    laplace.fit(as_table(laplace.model, features, target))
    first = laplace.variance(as_table(laplace.model, features))
    assert model.training
    laplace.fit(as_table(laplace.model, features, target))
    assert objects_are_equal(laplace.variance(as_table(laplace.model, features)), first)


@pytest.mark.parametrize("method", ["variance", "contribution_variance"])
def test_laplace_results_do_not_follow_further_training(method: str) -> None:
    model = _nam()
    features, target = _data()
    laplace = LaplaceApproximation(model)
    laplace.fit(as_table(laplace.model, features, target))
    before = getattr(laplace, method)(as_table(model, features))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.mul_(3.0)
    assert objects_are_equal(getattr(laplace, method)(as_table(model, features)), before)


def test_laplace_fit_again_describes_the_new_parameters() -> None:
    model = _nam()
    features, target = _data()
    laplace = LaplaceApproximation(model)
    laplace.fit(as_table(laplace.model, features, target))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.mul_(3.0)
    laplace.fit(as_table(laplace.model, features, target))
    expected = LaplaceApproximation(model)
    expected.fit(as_table(expected.model, features, target))
    assert objects_are_equal(
        laplace.variance(as_table(laplace.model, features)),
        expected.variance(as_table(expected.model, features)),
    )


def test_laplace_does_not_change_the_model_or_the_data() -> None:
    features, target = _data()
    model = _nam()
    state = {key: value.clone() for key, value in model.state_dict().items()}
    laplace = LaplaceApproximation(model)
    laplace.fit(as_table(laplace.model, features, target))
    laplace.optimize_hyperparameters(num_steps=2)
    assert objects_are_equal(dict(model.state_dict()), state)
    assert objects_are_equal(features, _data()[0])


def test_laplace_ignores_frozen_parameters() -> None:
    features, target = _data()
    model = _nam()
    reference = LaplaceApproximation(model)
    reference.fit(as_table(reference.model, features, target))
    expected = reference.variance(as_table(reference.model, features))
    next(iter(get_shape_module(model, MLPShapeModule).parameters())).requires_grad_(False)
    laplace = LaplaceApproximation(model)
    laplace.fit(as_table(laplace.model, features, target))
    assert (laplace.variance(as_table(laplace.model, features)) < expected).all()


def test_laplace_fit_frozen_model() -> None:
    laplace = LaplaceApproximation(_nam().requires_grad_(False))
    with pytest.raises(RuntimeError, match=r"no trainable parameter specific to a term"):
        laplace.fit(as_table(Schema.numeric(2), *_data()))


def test_laplace_failed_fit_keeps_the_previous_fit() -> None:
    features, target = _data()
    model = _nam()
    laplace = LaplaceApproximation(model)
    laplace.fit(as_table(laplace.model, features, target))
    expected = laplace.variance(as_table(laplace.model, features))
    model.requires_grad_(False)
    with pytest.raises(RuntimeError, match=r"no trainable parameter specific to a term"):
        laplace.fit(as_table(laplace.model, features, target))
    assert objects_are_equal(laplace.variance(as_table(laplace.model, features)), expected)


def test_laplace_inactive_term_has_no_variance() -> None:
    features, target = _data()
    model = _nam()
    model.switch_off([1], as_table(model, features))
    laplace = LaplaceApproximation(model)
    laplace.fit(as_table(laplace.model, features, target))
    assert objects_are_equal(
        laplace.contribution_variance(as_table(laplace.model, features))[:, 1], torch.zeros(6, 1)
    )


def test_laplace_with_pairs_and_missing_values() -> None:
    features, target = _data(num_features=3)
    features[0, 0] = torch.nan
    torch.manual_seed(0)
    model = NAM(Schema.numeric(3, nullable=True), Regression(), pairs="all", hidden_sizes=(3,))
    laplace = LaplaceApproximation(model)
    laplace.fit(as_table(laplace.model, features, target))
    variance = laplace.contribution_variance(as_table(laplace.model, features))
    assert variance.shape == (6, 6, 1)
    # The term of a missing feature is its missing value parameter, whose precision is the prior.
    assert objects_are_allclose(variance[0, 0], torch.ones(1) / (laplace.prior_precision[0] + 1))


def test_laplace_optimize_hyperparameters_increases_the_evidence() -> None:
    features, target = _data(num_samples=20)
    laplace = LaplaceApproximation(_nam())
    laplace.fit(as_table(laplace.model, features, target))
    before = laplace.log_marginal_likelihood()
    laplace.optimize_hyperparameters(num_steps=10)
    assert laplace.log_marginal_likelihood() > before


def test_laplace_optimize_hyperparameters_without_step() -> None:
    features, target = _data()
    laplace = LaplaceApproximation(_nam(), prior_precision=PRECISION, noise_std=NOISE_STD)
    laplace.fit(as_table(laplace.model, features, target))
    laplace.optimize_hyperparameters(num_steps=0)
    assert objects_are_allclose(laplace.prior_precision, torch.full((2,), 2.0))
    assert laplace.noise_std == pytest.approx(NOISE_STD)


def test_laplace_optimize_hyperparameters_bernoulli_keeps_the_noise() -> None:
    features, _ = _data()
    laplace = LaplaceApproximation(_nam(task=Binary()), noise_std=NOISE_STD)
    laplace.fit(as_table(laplace.model, features, torch.ones(6, 1)))
    laplace.optimize_hyperparameters(num_steps=3)
    assert laplace.noise_std == pytest.approx(NOISE_STD)


def test_laplace_optimize_hyperparameters_under_no_grad() -> None:
    features, target = _data()
    laplace = LaplaceApproximation(_nam())
    laplace.fit(as_table(laplace.model, features, target))
    with torch.no_grad():
        laplace.optimize_hyperparameters(num_steps=1)
    assert not objects_are_equal(laplace.prior_precision, torch.ones(2))


def test_laplace_prior_precision_is_a_copy() -> None:
    laplace = LaplaceApproximation(_nam())
    laplace.prior_precision.fill_(5.0)
    assert objects_are_equal(laplace.prior_precision, torch.ones(2))


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("num_features", SIZES)
def test_laplace_dimensions(*, num_features: int, batch_size: int, device: str) -> None:
    features, target = _data(num_features=num_features)
    laplace = LaplaceApproximation(_nam(num_features).to(device))
    laplace.fit(as_table(laplace.model, features.to(device), target.to(device)))
    variance = laplace.contribution_variance(
        as_table(laplace.model, features[:batch_size].to(device))
    )
    assert variance.shape == (batch_size, num_features, 1)
    assert variance.dtype == torch.float32
    assert variance.device == torch.device(device)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_laplace_computes_in_the_dtype_of_the_model(dtype: torch.dtype) -> None:
    features, target = _data()
    features, target = features.to(dtype), target.to(dtype)
    laplace = LaplaceApproximation(_nam().to(dtype))
    laplace.fit(as_table(laplace.model, features, target))
    laplace.optimize_hyperparameters(num_steps=1)
    assert laplace.prior_precision.dtype == dtype
    assert laplace.log_marginal_likelihood().dtype == dtype
    assert laplace.variance(as_table(laplace.model, features)).dtype == dtype


def test_laplace_fit_with_fewer_samples_than_parameters() -> None:
    features, target = _data(num_samples=2)
    laplace = LaplaceApproximation(_nam())
    laplace.fit(as_table(laplace.model, features, target))
    assert torch.isfinite(laplace.variance(as_table(laplace.model, features))).all()


def test_laplace_empty_batch() -> None:
    features, target = _data()
    laplace = LaplaceApproximation(_nam())
    laplace.fit(as_table(laplace.model, features, target))
    assert laplace.variance(as_table(laplace.model, features[:0])).shape == (0, 1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"prior_precision": 0.0},
        {"prior_precision": float("inf")},
        {"noise_std": 0.0},
        {"noise_std": float("nan")},
    ],
)
def test_laplace_incorrect_argument(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        LaplaceApproximation(_nam(), **kwargs)


@pytest.mark.parametrize("task", [Multiclass(2), Gaussian()], ids=repr)
def test_laplace_unsupported_task(task: Task) -> None:
    with pytest.raises(TypeError, match=r"model\.task"):
        LaplaceApproximation(_nam(task=task))


def test_laplace_model_with_several_outputs() -> None:
    with pytest.raises(TypeError, match=r"NAM has 2 outputs"):
        LaplaceApproximation(_nam(task=Regression(2)))


def test_laplace_model_with_shared_parameters() -> None:
    model = NBM(Schema.numeric(2), Regression(), num_bases=3, hidden_sizes=(4,))
    with pytest.raises(TypeError, match=r"NBM has parameters that do not belong to a term"):
        LaplaceApproximation(model)


@pytest.mark.parametrize("method", ["log_marginal_likelihood", "optimize_hyperparameters"])
def test_laplace_not_fitted(method: str) -> None:
    with pytest.raises(RuntimeError, match=r"call fit first"):
        getattr(LaplaceApproximation(_nam()), method)()


def test_laplace_variance_not_fitted() -> None:
    with pytest.raises(RuntimeError, match=r"call fit first"):
        LaplaceApproximation(_nam()).variance(as_table(_nam(), torch.zeros(2, 2)))


def test_laplace_fit_data_of_another_schema() -> None:
    data = as_table(Schema.numeric(3), torch.zeros(4, 3), torch.zeros(4, 1))
    with pytest.raises(ValueError, match=r"Expected data with the schema"):
        LaplaceApproximation(_nam()).fit(data)


def test_laplace_fit_wrong_target() -> None:
    data = as_table(_nam(), torch.zeros(4, 2), torch.zeros(4, 2))
    with pytest.raises(ValueError, match=r"Expected a target of shape \(4, 1\)"):
        LaplaceApproximation(_nam()).fit(data)


def test_laplace_fit_without_target() -> None:
    with pytest.raises(ValueError, match=r"Expected data with targets"):
        LaplaceApproximation(_nam()).fit(as_table(_nam(), torch.zeros(4, 2)))


def test_laplace_fit_without_samples() -> None:
    data = as_table(_nam(), torch.zeros(0, 2), torch.zeros(0, 1))
    with pytest.raises(ValueError, match=r"number of rows|at least|samples"):
        LaplaceApproximation(_nam()).fit(data)


def test_laplace_fit_incorrect_batch_size() -> None:
    data = as_table(_nam(), torch.zeros(4, 2), torch.zeros(4, 1))
    with pytest.raises(ValueError, match=r"batch_size"):
        LaplaceApproximation(_nam()).fit(data, batch_size=0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [({"num_steps": -1}, r"num_steps"), ({"learning_rate": 0.0}, r"learning_rate")],
)
def test_laplace_optimize_hyperparameters_incorrect_argument(
    kwargs: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        LaplaceApproximation(_nam()).optimize_hyperparameters(**kwargs)


def test_laplace_optimize_hyperparameters_incorrect_type() -> None:
    kwargs: dict[str, Any] = {"num_steps": 1.5}
    with pytest.raises(TypeError, match=r"num_steps"):
        LaplaceApproximation(_nam()).optimize_hyperparameters(**kwargs)


###################################
#     Tests for _check_fitted     #
###################################


def test_check_fitted_unfitted() -> None:
    with pytest.raises(RuntimeError, match=r"The approximation is not fitted"):
        LaplaceApproximation(_nam())._check_fitted()


def test_check_fitted_fitted() -> None:
    laplace, _ = _fit_linear()
    assert laplace._check_fitted() is None


##############################
#     Tests for _predict     #
##############################


def test_predict() -> None:
    model, x, _ = _linear_problem()
    laplace = LaplaceApproximation(model)
    # f(x) = (9 / 6.5) x
    assert objects_are_allclose(
        laplace._predict(model, x),
        torch.tensor(
            [[1.3846153846153846], [2.769230769230769], [-1.3846153846153846]],
            dtype=torch.float64,
        ),
    )


def test_predict_promotes_to_float32() -> None:
    model = _nam().half()
    prediction = LaplaceApproximation(model)._predict(model, torch.zeros(2, 2).half())
    assert prediction.dtype == torch.float32


def test_predict_does_not_track_the_gradient() -> None:
    model = _nam()
    assert not LaplaceApproximation(model)._predict(model, torch.zeros(2, 2)).requires_grad


########################################
#     Tests for _compute_jacobians     #
########################################


def test_compute_jacobians_of_a_linear_term() -> None:
    model, x, _ = _linear_problem()
    # The derivative of w x with respect to w is x.
    assert objects_are_allclose(LaplaceApproximation(model)._compute_jacobians(model, x), [x])


def test_compute_jacobians_one_matrix_per_term() -> None:
    model = _nam()
    jacobians = LaplaceApproximation(model)._compute_jacobians(model, _data()[0])
    assert len(jacobians) == 2
    assert jacobians[0].shape == jacobians[1].shape
    assert jacobians[0].shape[0] == 6


def test_compute_jacobians_of_a_frozen_term_have_no_column() -> None:
    model = NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(3,))
    model.blocks[0].requires_grad_(False)
    jacobians = LaplaceApproximation(model)._compute_jacobians(model, _data()[0])
    assert jacobians[0].shape == (6, 0)
    assert jacobians[1].shape == (6, 0)
    assert jacobians[2].shape[1] > 0


######################################################
#     Tests for _compute_log_marginal_likelihood     #
######################################################


def test_compute_log_marginal_likelihood_uses_the_given_hyperparameters() -> None:
    laplace, _ = _fit_linear()
    result = laplace._compute_log_marginal_likelihood(
        torch.tensor([1.0], dtype=torch.float64), torch.tensor(1.0, dtype=torch.float64)
    )
    # -3 log(2 pi) / 2 - SSE / 2 - w^2 / 2 - log(6 + 1) / 2, with w = 9 / 6.5 and x^T x = 6
    assert objects_are_allclose(result, torch.tensor(-4.978291382, dtype=torch.float64))


########################################
#     Tests for the missing values     #
########################################


def _laplace_data() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x, missing = make_missing_data()
    return x, torch.ones(8, 1), missing


def test_laplace_fit_with_missing_values() -> None:
    x, y, _ = _laplace_data()
    first = LaplaceApproximation(make_missing_model())
    first.fit(as_table(first.model, x, y), batch_size=3)
    second = LaplaceApproximation(make_missing_model())
    second.fit(as_table(second.model, x, y))
    assert objects_are_allclose(first.log_marginal_likelihood(), second.log_marginal_likelihood())


@pytest.mark.parametrize("method", ["contribution_variance", "variance"])
def test_laplace_variance_with_missing_values(method: str) -> None:
    x, y, _ = _laplace_data()
    laplace = LaplaceApproximation(make_missing_model())
    laplace.fit(as_table(laplace.model, x, y))
    assert objects_are_allclose(
        getattr(laplace, method)(as_table(laplace.model, x), batch_size=3),
        getattr(laplace, method)(as_table(laplace.model, x)),
    )


def test_laplace_predict_with_missing_values() -> None:
    x, _, _ = _laplace_data()
    model = make_missing_model()
    laplace = LaplaceApproximation(model)
    assert objects_are_allclose(laplace._predict(model, x), model(x).outputs)


def test_laplace_compute_jacobians_with_missing_values() -> None:
    x, _, _ = _laplace_data()
    model = make_missing_model()
    laplace = LaplaceApproximation(model)
    jacobians = laplace._compute_jacobians(model, x)
    assert all(torch.isfinite(jacobian).all() for jacobian in jacobians)


##########################################
#     Tests for sample_contributions     #
##########################################


def _fitted(dtype: torch.dtype = torch.float32) -> tuple[LaplaceApproximation, torch.Tensor]:
    features, target = _data()
    features, target = features.to(dtype), target.to(dtype)
    laplace = LaplaceApproximation(_nam().to(dtype), noise_std=NOISE_STD)
    laplace.fit(as_table(laplace.model, features, target))
    return laplace, features


def test_laplace_sample_contributions_variance() -> None:
    laplace, features = _fitted(torch.float64)
    samples = laplace.sample_contributions(features, 100_000, generator=make_generator())
    assert objects_are_allclose(
        samples.var(dim=0),
        laplace.contribution_variance(as_table(laplace.model, features)),
        rtol=0.05,
        atol=1e-6,
    )


def test_laplace_sample_contributions_mean() -> None:
    laplace, features = _fitted(torch.float64)
    samples = laplace.sample_contributions(features, 100_000, generator=make_generator())
    assert objects_are_allclose(
        samples.mean(dim=0), laplace.model.eval()(features).contributions, atol=0.02
    )


def test_laplace_sample_contributions_do_not_depend_on_the_batch_size() -> None:
    laplace, features = _fitted()
    assert objects_are_allclose(
        laplace.sample_contributions(features, 3, generator=make_generator(), batch_size=2),
        laplace.sample_contributions(features, 3, generator=make_generator()),
    )


def test_laplace_sample_contributions_uses_the_global_generator() -> None:
    laplace, features = _fitted()
    torch.manual_seed(1)
    first = laplace.sample_contributions(features, 2)
    torch.manual_seed(1)
    assert objects_are_equal(laplace.sample_contributions(features, 2), first)


def test_laplace_sample_contributions_differ_between_samples() -> None:
    laplace, features = _fitted()
    samples = laplace.sample_contributions(features, 2, generator=make_generator())
    assert not objects_are_allclose(samples[0], samples[1])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_laplace_sample_contributions_shape_and_dtype(dtype: torch.dtype) -> None:
    laplace, features = _fitted(dtype)
    samples = laplace.sample_contributions(features, 4)
    assert samples.shape == (4, 6, 2, 1)
    assert samples.dtype == dtype
    assert not samples.requires_grad


def test_laplace_sample_contributions_without_row() -> None:
    laplace, features = _fitted()
    assert laplace.sample_contributions(features[:0], 4).shape == (4, 0, 2, 1)


def test_laplace_sample_contributions_with_missing_values() -> None:
    x, y, _ = _laplace_data()
    laplace = LaplaceApproximation(make_missing_model())
    laplace.fit(as_table(laplace.model, x, y))
    assert torch.isfinite(laplace.sample_contributions(x, 3)).all()


def test_laplace_sample_contributions_before_fit() -> None:
    with pytest.raises(RuntimeError, match=r"not fitted"):
        LaplaceApproximation(_nam()).sample_contributions(torch.zeros(2, 2), 3)


def test_laplace_sample_contributions_invalid_num_samples() -> None:
    laplace, features = _fitted()
    with pytest.raises(ValueError, match=r"num_samples"):
        laplace.sample_contributions(features, 0)


def test_laplace_sample_contributions_invalid_batch_size() -> None:
    laplace, features = _fitted()
    with pytest.raises(ValueError, match=r"batch_size"):
        laplace.sample_contributions(features, 2, batch_size=0)


def test_laplace_sample_contributions_wrong_width() -> None:
    laplace, _ = _fitted()
    with pytest.raises(ValueError, match=r"Expected an input of shape"):
        laplace.sample_contributions(torch.zeros(2, 3), 3)


##################################################
#     Tests for _compute_posterior_variances     #
##################################################


def test_laplace_compute_posterior_variances() -> None:
    laplace, _ = _fit_linear()
    # 1 / (x^T x / noise_std^2 + precision) = 1 / (6 * 4 + 2)
    assert objects_are_allclose(
        laplace._compute_posterior_variances(),
        [torch.tensor([0.038461538461538464], dtype=torch.float64)],
    )


def test_laplace_model_without_term_weights() -> None:
    with pytest.raises(TypeError, match=r"SPAM has no parameter specific to a term"):
        LaplaceApproximation(SPAM(Schema.numeric(2), Regression()))


##################################
#     Tests for the weights      #
##################################


def test_laplace_weight_two_is_the_row_twice() -> None:
    features, target = _data()
    weight = torch.ones(6)
    weight[0] = 2.0
    weighted = LaplaceApproximation(_nam())
    weighted.fit(as_table(weighted.model, features, target, weight))
    rows = torch.cat([torch.arange(6), torch.tensor([0])])
    repeated = LaplaceApproximation(_nam())
    repeated.fit(as_table(repeated.model, features[rows], target[rows]))
    assert objects_are_allclose(
        weighted.log_marginal_likelihood(), repeated.log_marginal_likelihood(), atol=1e-4
    )
