import pytest
import torch

from jepa_interp.data.build import read_split
from jepa_interp.models.backbone import add_lora, load_backbone
from jepa_interp.train.fused import FusedTrainer
from jepa_interp.train.sft import collate, encode, target_loss

pytestmark = pytest.mark.gpu


@pytest.fixture(scope='module')
def setup(built):
    model, tok = load_backbone(built)
    model = add_lora(model, 16, 32)
    torch.manual_seed(0)
    for name, p in model.named_parameters():
        if 'lora_B' in name:
            torch.nn.init.normal_(p, std=1e-3)
    rows = encode(tok, read_split(built.data_dir, 'val_D1')[:3] + read_split(built.data_dir, 'val_D3')[:3], 'cot')
    return model, FusedTrainer(model.get_base_model()), {k: v.cuda() for k, v in collate(rows, tok.pad_token_id).items()}


def gradients(model, loss):
    model.zero_grad()
    loss.backward()
    return float(loss), {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}


def difference(a, b):
    return float(sum((a[n] - b[n]).pow(2).sum() for n in a) / sum(a[n].pow(2).sum() for n in a)) ** 0.5


def fused(model, trainer, batch):
    return gradients(model, trainer.loss(trainer.lm.model.embed_tokens(batch['input_ids']), batch['labels']))


def test_matches_transformers_and_peft(setup):
    model, trainer, batch = setup
    model.eval()                                                 # dropout off
    with torch.autocast('cuda', torch.bfloat16):
        expected = gradients(model, target_loss(trainer.lm, **batch))
    actual = fused(model, trainer, batch)
    assert abs(actual[0] - expected[0]) < 2e-3
    assert difference(expected[1], actual[1]) < 0.05
    for name, g in expected[1].items():
        assert difference({name: g}, {name: actual[1][name]}) < 0.3, name


def test_recomputation_reuses_the_dropout_masks(setup):
    model, trainer, batch = setup
    model.train()
    results = {}
    for on in (True, False):
        trainer.checkpointing = on
        torch.manual_seed(5)
        results[on] = fused(model, trainer, batch)
    trainer.checkpointing = True
    torch.manual_seed(6)
    other = fused(model, trainer, batch)
    assert results[True][0] == results[False][0] and difference(results[True][1], results[False][1]) < 0.02
    assert difference(results[True][1], other[1]) > 0.05         # dropout is on


def test_batch_size_equal_to_width(setup):
    model, trainer, batch = setup
    model.eval()
    embeds = trainer.lm.model.embed_tokens(batch['input_ids'][:, :7])
    with torch.no_grad():
        square, wide = trainer.hidden(embeds[:, :6]), trainer.hidden(embeds)
    assert square.shape == (6, 6, 1024)
    assert (square - wide[:, :6]).float().norm() / wide[:, :6].float().norm() < 0.05
