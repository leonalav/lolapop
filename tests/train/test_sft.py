from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from jepa_interp.data.build import read_split
from jepa_interp.train.common import EpochBatches
from jepa_interp.train.sft import chunked_cross_entropy, collate, encode, train


@pytest.mark.parametrize('arm', ['direct', 'cot'])
def test_loss_mask_only_target(built, tokenizer, arm):
    rows = encode(tokenizer, read_split(built.data_dir, 'val_D2')[:8], arm)
    b = collate(rows, tokenizer.pad_token_id)
    for i, (prompt, target) in enumerate(rows):
        assert (b['labels'][i, :len(prompt)] == -100).all()
        assert b['labels'][i][b['labels'][i] != -100].tolist() == target
        assert target[-1] == tokenizer.eos_token_id and int(b['attention_mask'][i].sum()) == len(prompt) + len(target)


def test_batches_cover_each_epoch_once():
    batches = EpochBatches(list(range(103)), 10, 0, 2)
    for epoch in range(2):
        assert sorted(i for s in range(11) for i in batches(epoch * 11 + s)) == list(range(103))


def test_chunked_loss_matches_plain():
    torch.manual_seed(0)
    head, hidden, labels = torch.nn.Linear(8, 50), torch.randn(37, 8, requires_grad=True), torch.randint(0, 50, (37,))
    plain, chunked = F.cross_entropy(head(hidden), labels), chunked_cross_entropy(head, hidden, labels, chunk=10)
    assert torch.allclose(plain, chunked)
    assert torch.allclose(*(torch.autograd.grad(loss, hidden)[0] for loss in (plain, chunked)), atol=1e-6)


def test_auto_rank_is_refused(built, tmp_path):
    with pytest.raises(ValueError, match='A0\\+ rank'):
        train(replace(built, arm='direct', lora_r='auto'), [], tmp_path)


@pytest.mark.gpu
def test_smoke_overfit(built, tmp_path):
    config = replace(built, arm='direct', train=replace(built.train, epochs=100, max_steps=60, lr=5e-4))
    losses = train(config, read_split(built.data_dir, 'train')[:64], tmp_path)
    first = train(replace(config, train=replace(config.train, max_steps=1)), read_split(built.data_dir, 'train')[:64],
                  tmp_path / 'first')[0]
    assert losses[-1] < 0.5 * first
    assert (tmp_path / 'adapter').exists() and (tmp_path / 'peak_mem.txt').exists()
