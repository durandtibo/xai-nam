from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from torch import nn

from tests.helpers import as_table, make_generator
from xainam.data import Schema, TableData
from xainam.data.synthetic import SHAPE_FUNCTIONS, add_missing_values, make_additive_data
from xainam.explain import shape_curves, shape_surfaces
from xainam.models import (
    GPNAM,
    NAM,
    NODEGAM,
    SPAM,
    AdditiveModel,
    DNAMite,
    GrandSlamin,
    MultitaskNAM,
    SplineNAM,
)
from xainam.penalties import (
    GateEntropyPenalty,
    GateSelectionPenalty,
    GroupLassoPenalty,
    SmoothnessPenalty,
)
from xainam.tasks import Regression
from xainam.training import fit, fit_ridge

NUM_SAMPLES = 2000
SMOOTH = ("linear", "quadratic", "sine", "zero")


def _fit(model: AdditiveModel, data: TableData, epochs: int) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)
    loss = nn.MSELoss()
    generator = make_generator(1)
    model.train()
    for _ in range(epochs):
        for index in torch.randperm(NUM_SAMPLES, generator=generator).split(128):
            optimizer.zero_grad()
            loss(model(data.features[index]).outputs, data.require_target()[index]).backward()
            optimizer.step()
        scheduler.step()
    model.eval()


def _errors(model: AdditiveModel, data: TableData) -> list[float]:
    r"""Return the mean absolute error between each learned curve and
    the true function, both centered on the training data."""
    errors = []
    for curve, name in zip(
        shape_curves(model, as_table(model, data.features)), data.schema.names, strict=True
    ):
        function = SHAPE_FUNCTIONS[name]
        truth = function(curve.x) - function(data.features[:, curve.feature]).mean()
        errors.append((curve.y[:, 0] - truth).abs().mean().item())
    return errors


############################################
#     Tests for the recovery of shapes     #
############################################


def test_nam_recovers_smooth_shape_functions() -> None:
    torch.manual_seed(0)
    data = make_additive_data(NUM_SAMPLES, names=SMOOTH, generator=make_generator())
    model = NAM(Schema.numeric(len(SMOOTH)), Regression(), hidden_sizes=(32, 32))
    _fit(model, data, epochs=30)
    assert max(_errors(model, data)) < 0.1


def test_exu_nam_recovers_a_jagged_shape_function() -> None:
    torch.manual_seed(0)
    data = make_additive_data(NUM_SAMPLES, names=("jagged", "linear"), generator=make_generator())
    model = NAM(Schema.numeric(2), Regression(), hidden_sizes=(64, 32), activation="exu")
    _fit(model, data, epochs=40)
    assert max(_errors(model, data)) < 0.25


def test_multitask_nam_recovers_task_specific_shapes() -> None:
    # As in the synthetic experiment of the paper, the tasks share a function of the first
    # feature and differ in the function of the second one.
    torch.manual_seed(0)
    features = torch.rand(NUM_SAMPLES, 2, generator=make_generator()) * 2 - 1
    shared, specific = features[:, 0], features[:, 1].square()
    targets = torch.stack([shared + specific, shared - specific], dim=1)
    model = MultitaskNAM(Schema.numeric(2), Regression(2), hidden_sizes=(32, 32))
    data = TableData(Schema.numeric(2), features, targets)
    _fit(model, data, epochs=30)
    curve = shape_curves(model, as_table(model, features))[1]
    truth = curve.x.square() - specific.mean()
    expected = torch.stack([truth, -truth], dim=1)
    assert (curve.y - expected).abs().mean().item() < 0.1


def test_na2m_recovers_an_interaction() -> None:
    # The split between the pair and the main effects is not unique, so the whole function is
    # compared with the truth.
    torch.manual_seed(0)
    features = torch.rand(NUM_SAMPLES, 2, generator=make_generator()) * 2 - 1
    truth = features[:, :1] + 2 * features[:, :1] * features[:, 1:]
    data = TableData(Schema.numeric(2), features, truth)
    model = NAM(Schema.numeric(2), Regression(), pairs="all", hidden_sizes=(32, 32))
    _fit(model, data, epochs=30)
    assert (model(features).outputs - truth).abs().mean().item() < 0.1
    # Once the row and column means are removed, the surface only keeps the interaction, which
    # is unique.
    surface = shape_surfaces(model, as_table(model, features), num_points=21)[0]
    z = surface.z[..., 0]
    interaction = z - z.mean(dim=0) - z.mean(dim=1, keepdim=True) + z.mean()
    x = surface.x - surface.x.mean()
    y = surface.y - surface.y.mean()
    assert (interaction - 2 * x[:, None] * y).abs().mean().item() < 0.1


def test_sparse_nam_switches_off_the_useless_features() -> None:
    torch.manual_seed(0)
    names = ("linear", "zero", "sine", "zero")
    data = make_additive_data(NUM_SAMPLES, names=names, generator=make_generator())
    model = NAM(Schema.numeric(len(names)), Regression(), hidden_sizes=(16, 16))
    penalty = GroupLassoPenalty(1.0, method="proximal")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss = nn.MSELoss()
    generator = make_generator(1)
    for _ in range(30):
        for index in torch.randperm(NUM_SAMPLES, generator=generator).split(128):
            optimizer.zero_grad()
            loss(model(data.features[index]).outputs, data.require_target()[index]).backward()
            optimizer.step()
            penalty.proximal_step(model, optimizer.param_groups[0]["lr"])
    contributions = model.eval()(data.features).contributions
    assert objects_are_equal(
        (contributions != 0).any(dim=0).flatten(), torch.tensor([True, False, True, False])
    )


def test_grand_slamin_selects_the_true_terms_with_strong_hierarchy() -> None:
    torch.manual_seed(0)
    generator = make_generator()
    features = torch.rand(NUM_SAMPLES, 4, generator=generator) * 2 - 1
    truth = features[:, :1] + 2 * features[:, :1] * features[:, 1:2]
    targets = truth + 0.1 * torch.randn(NUM_SAMPLES, 1, generator=generator)
    model = GrandSlamin(Schema.numeric(4), Regression(), hierarchy="strong", hidden_sizes=(16, 16))
    penalties = [GateSelectionPenalty(0.005), GateEntropyPenalty(0.02)]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss = nn.MSELoss()
    batches = make_generator(1)
    for _ in range(30):
        for index in torch.randperm(NUM_SAMPLES, generator=batches).split(128):
            optimizer.zero_grad()
            output = model(features[index])
            objective = loss(output.outputs, targets[index])
            for penalty in penalties:
                objective = objective + penalty(model, output.contributions)
            objective.backward()
            optimizer.step()
    selected = model.effective_gates().nonzero().flatten().tolist()
    error = (model.eval()(features).outputs - truth).abs().mean().item()
    assert [model.terms[i] for i in selected] == [(0,), (1,), (0, 1)]
    assert error < 0.1


def test_spam_recovers_an_interaction() -> None:
    torch.manual_seed(0)
    features = torch.rand(NUM_SAMPLES, 3, generator=make_generator()) * 2 - 1
    truth = features[:, :1] + 2 * features[:, :1] * features[:, 1:2]
    data = TableData(Schema.numeric(3), features, truth)
    model = SPAM(Schema.numeric(3), Regression(), rank=4, geometric_rescaling=False)
    _fit(model, data, epochs=30)
    assert (model(features).outputs - truth).abs().mean().item() < 0.05


def test_spline_nam_recovers_smooth_shape_functions() -> None:
    torch.manual_seed(0)
    data = make_additive_data(NUM_SAMPLES, names=SMOOTH, generator=make_generator())
    model = SplineNAM(Schema.numeric(len(SMOOTH)), Regression())
    penalty = SmoothnessPenalty(weight=1e-4)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    loss = nn.MSELoss()
    for _ in range(300):
        optimizer.zero_grad()
        output = model(data.features)
        (loss(output.outputs, data.target) + penalty(model, output.contributions)).backward()
        optimizer.step()
    model.eval()
    assert max(_errors(model, data)) < 0.1


def test_gp_nam_ridge_recovers_smooth_shape_functions() -> None:
    torch.manual_seed(0)
    data = make_additive_data(NUM_SAMPLES, names=SMOOTH, generator=make_generator())
    model = GPNAM(Schema.numeric(len(SMOOTH)), Regression(), num_frequencies=50, kernel_width=0.5)
    fit_ridge(model, as_table(model, data.features, data.target), regularization=0.1)
    model.eval()
    assert max(_errors(model, data)) < 0.1


def test_dnamite_recovers_a_jagged_shape_function() -> None:
    torch.manual_seed(0)
    data = make_additive_data(NUM_SAMPLES, names=("jagged", "linear"), generator=make_generator())
    model = DNAMite(Schema.numeric(2), Regression(), gamma=0.2, embedding_dim=16)
    model.initialize(as_table(model, data.features))
    _fit(model, data, epochs=30)
    assert max(_errors(model, data)) < 0.25


def test_node_gam_recovers_smooth_shape_functions() -> None:
    torch.manual_seed(0)
    data = make_additive_data(NUM_SAMPLES, names=SMOOTH, generator=make_generator())
    model = NODEGAM(
        Schema.numeric(len(SMOOTH)),
        Regression(),
        num_layers=2,
        num_trees=64,
        depth=3,
        anneal_steps=200,
    )
    model.initialize(as_table(model, data.features))
    _fit(model, data, epochs=30)
    assert max(_errors(model, data)) < 0.15


@pytest.mark.parametrize("model_class", [NAM, SplineNAM])
def test_recovers_smooth_shape_functions_with_missing_values(
    model_class: type[NAM | SplineNAM],
) -> None:
    torch.manual_seed(0)
    complete = make_additive_data(NUM_SAMPLES, names=SMOOTH, generator=make_generator())
    data = add_missing_values(complete, rate=0.2, generator=make_generator(2))
    model = model_class(Schema.numeric(len(SMOOTH), nullable=True), Regression())
    model.initialize(as_table(model, data.features))
    fit(
        model,
        as_table(model, data.features, data.target),
        learning_rate=0.02,
        lr_decay=0.95,
        max_epochs=30,
        batch_size=128,
        generator=make_generator(1),
    )
    model.eval()
    curves = shape_curves(model, as_table(model, data.features))
    # The values are missing completely at random, so the truth is the one of the complete data.
    truths = [
        SHAPE_FUNCTIONS[name](curve.x)
        - SHAPE_FUNCTIONS[name](complete.features[:, curve.feature]).mean()
        for curve, name in zip(curves, SMOOTH, strict=True)
    ]
    errors = [
        (curve.y[:, 0] - truth).abs().mean().item()
        for curve, truth in zip(curves, truths, strict=True)
    ]
    assert max(errors) < 0.15
    # A missing value says nothing about the feature, so its effect is the mean effect.
    effects = [curve.missing_effect for curve in curves if curve.missing_effect is not None]
    assert torch.stack(effects).abs().max().item() < 0.15
    assert len(effects) == len(SMOOTH)
