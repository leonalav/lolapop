import pytest
import torch

from jepa_interp.eval.diagnostics import latent_nn_em, round_trip_cos
from jepa_interp.models.backbone import load_backbone
from jepa_interp.models.target import TargetEncoder

pytestmark = pytest.mark.gpu
ANSWERS = [str(n) for n in range(-20, 25)] + ['1', '17', '173', '[1]', '[1, 7]', '[1, 7, 3]']
ANSWERS = sorted(set(ANSWERS))


@pytest.fixture(scope='module', params=['slots', 'pool'])
def encoder(config, request):
    return TargetEncoder(*load_backbone(config), 12, request.param)


def test_nn_em_recovers_exact_targets(encoder):
    S, _ = encoder.encode(ANSWERS)
    assert latent_nn_em(S, torch.ones(S.shape[:2], device=S.device), ANSWERS[::-1], encoder) == ANSWERS


def test_round_trip_identity(encoder):
    S, mask = encoder.encode(ANSWERS)
    assert (round_trip_cos(S, mask, ANSWERS, encoder) > 0.99).all()
    assert round_trip_cos(S[:2], mask[:2], ['', '9' * 60], encoder)[0] == 0
