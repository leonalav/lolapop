import pytest
import torch

from jepa_interp.models.backbone import load_backbone
from jepa_interp.models.target import TargetEncoder

pytestmark = pytest.mark.gpu
ANSWERS = ['7', '-128', '[3, 1, 4]']


@pytest.fixture(scope='module')
def backbone(config):
    return load_backbone(config)


def test_pool_shape_and_mask(backbone):
    S, mask = TargetEncoder(*backbone, 12, 'pool').encode(ANSWERS)
    assert S.shape == (3, 1, 1024) and mask.tolist() == [[1]] * 3
    alone, _ = TargetEncoder(*backbone, 12, 'pool').encode(['7'])
    assert torch.nn.functional.cosine_similarity(S[0, 0], alone[0, 0], 0) > 0.99      # padding is not averaged in


def test_slots_padding(backbone):
    S, mask = TargetEncoder(*backbone, 12, 'slots').encode(ANSWERS)
    tokens = [len(i) for i in backbone[1](ANSWERS)['input_ids']]
    assert S.shape == (3, 16, 1024) and mask.sum(1).tolist() == [n + 1 for n in tokens]       # + the end slot
    assert not S[mask == 0].any()


def test_full_answer_has_no_end_slot(backbone):
    assert TargetEncoder(*backbone, 12, 'slots', m=4).encode(['-128'])[1].tolist() == [[1] * 4]
    with pytest.raises(ValueError):
        TargetEncoder(*backbone, 12, 'slots', m=3).encode(['-128'])


def test_end_slot_separates_prefixes(backbone):
    S, _ = TargetEncoder(*backbone, 12, 'slots').encode(['1', '17'])
    cos = torch.nn.functional.cosine_similarity(S[0], S[1], -1)
    assert cos[0] > 0.99 and cos[1] < 0.95


def test_deterministic_and_no_grad(backbone):
    encoder = TargetEncoder(*backbone, 12, 'slots')
    a, b = encoder.encode(ANSWERS)[0], encoder.encode(ANSWERS)[0]
    assert torch.equal(a, b) and not a.requires_grad
