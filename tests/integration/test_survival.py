from __future__ import annotations

import torch

from tests.helpers import make_generator
from xainam.data import sample_risk_sets
from xainam.explain import shape_curves
from xainam.losses import CoxLoss, CoxTimeLoss, IPCWBrierLoss
from xainam.models import NAM, DNAMite, TimeNAM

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


######################################
#     Tests for survival losses     #
######################################


def test_cox_nam_recovers_the_log_hazard() -> None:
    torch.manual_seed(0)
    features, times, events = _data()
    target = torch.stack([times, events], dim=1)
    model = NAM(2, hidden_sizes=(32, 32))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss = CoxLoss()
    for _ in range(200):
        optimizer.zero_grad()
        loss(model(features).prediction, target).backward()
        optimizer.step()
    model.eval()
    model.center(features)
    curve = shape_curves(model, features)[0]
    truth = 2 * curve.x.square() - (2 * features[:, 0].square()).mean()
    assert (curve.y[:, 0] - truth).abs().mean().item() < 0.2


def test_time_nam_learns_the_risk_order() -> None:
    torch.manual_seed(0)
    features, times, events = _data()
    model = TimeNAM(2, hidden_sizes=(32,))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss = CoxTimeLoss(num_controls=4)
    generator = make_generator(1)
    for _ in range(100):
        rows = sample_risk_sets(features, times, events, num_controls=4, generator=generator)
        optimizer.zero_grad()
        prediction = model(rows).prediction
        loss(prediction, prediction).backward()
        optimizer.step()
    model.eval()
    risks = model(torch.tensor([[0.0, 0.0, 0.3], [0.9, 0.0, 0.3]])).prediction
    assert (risks[1] - risks[0]).item() > 1.0


def test_dnamite_with_ipcw_loss_predicts_the_distribution_of_the_times() -> None:
    torch.manual_seed(0)
    features, times, events = _data()
    target = torch.stack([times, events], dim=1)
    loss = IPCWBrierLoss(times, events, num_eval_times=3)
    model = DNAMite(2, len(loss.eval_times), num_bins=8, embedding_dim=8, hidden_sizes=(16,))
    model.fit_bins(features)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(100):
        optimizer.zero_grad()
        loss(model(features).prediction, target).backward()
        optimizer.step()
    model.eval()
    probability = model(torch.tensor([[0.9, 0.0]])).prediction.sigmoid()[0, 1]
    # 1 - exp(-t exp(2 * 0.81)) at the median evaluation time
    truth = 1 - torch.exp(-loss.eval_times[1] * torch.exp(torch.tensor(1.62)))
    assert abs(probability.item() - truth.item()) < 0.15
