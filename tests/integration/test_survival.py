from __future__ import annotations

import torch

from tests.helpers import as_table, make_generator
from xainam.data import Schema, sample_risk_sets
from xainam.explain import shape_curves
from xainam.models import NAM, DNAMite, TimeNAM
from xainam.tasks import Cox, CoxTime, DiscreteTime
from xainam.training import fit

NUM_SAMPLES = 1000


def _data() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Create exponential event times whose log hazard is the square of
    the first feature, with independent censoring."""
    generator = make_generator()
    features = torch.rand(NUM_SAMPLES, 2, generator=generator) * 2 - 1
    hazard = torch.exp(2 * features[:, 0].square())
    times = -torch.rand(NUM_SAMPLES, generator=generator).clamp(min=1e-6).log() / hazard
    censoring = -torch.rand(NUM_SAMPLES, generator=generator).clamp(min=1e-6).log() / 0.5
    return features, torch.minimum(times, censoring), (times <= censoring).float()


####################################
#     Tests for survival tasks     #
####################################


def test_cox_nam_recovers_the_log_hazard() -> None:
    torch.manual_seed(0)
    features, times, events = _data()
    target = torch.stack([times, events], dim=1)
    model = NAM(Schema.numeric(2), Cox(), hidden_sizes=(32, 32))
    fit(
        model,
        as_table(model, features, target),
        learning_rate=0.01,
        max_epochs=200,
        batch_size=NUM_SAMPLES,
    )
    model.eval()
    curve = shape_curves(model, as_table(model, features))[0]
    truth = 2 * curve.x.square() - (2 * features[:, 0].square()).mean()
    assert (curve.y[:, 0] - truth).abs().mean().item() < 0.2


def test_time_nam_learns_the_risk_order() -> None:
    torch.manual_seed(0)
    features, times, events = _data()
    task = CoxTime(num_controls=4)
    model = TimeNAM(Schema.numeric(3), task, hidden_sizes=(32,))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    generator = make_generator(1)
    for _ in range(100):
        rows, target = sample_risk_sets(
            features, times, events, num_controls=4, generator=generator
        )
        optimizer.zero_grad()
        task.loss(model(rows).outputs, target).mean().backward()
        optimizer.step()
    model.eval()
    risks = model(torch.tensor([[0.0, 0.0, 0.3], [0.9, 0.0, 0.3]])).outputs
    assert (risks[1] - risks[0]).item() > 1.0


def test_dnamite_predicts_the_distribution_of_the_times() -> None:
    torch.manual_seed(0)
    features, times, events = _data()
    target = torch.stack([times, events], dim=1)
    task = DiscreteTime(num_eval_times=3)
    model = DNAMite(Schema.numeric(2), task, num_bins=8, embedding_dim=8, hidden_sizes=(16,))
    fit(
        model,
        as_table(model, features, target),
        learning_rate=0.02,
        max_epochs=100,
        batch_size=NUM_SAMPLES,
    )
    probability = model.predict(as_table(model, torch.tensor([[0.9, 0.0]])))[0, 1]
    # 1 - exp(-t exp(2 * 0.81)) at the median evaluation time
    truth = 1 - torch.exp(-task.eval_times[1] * torch.exp(torch.tensor(1.62)))
    assert abs(probability.item() - truth.item()) < 0.15
