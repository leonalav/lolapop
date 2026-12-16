"""Hybrid trainer on CPU: shared-head KL, transfer, sensitivity, loop and no-loop distillation, resume."""
import json

import pytest
import torch
import torch.nn.functional as F

from src.data.dataset import prepare_stream
from src.models.hybrid import ATTENTION, DELTA, HybridConfig, HybridLM
from src.training.hybrid import distill, recall, recall_probes, sensitivity, settings_for, transfer
from src.training.losses import shared_head_kl, transfer_loss


def donor(vocab=300):
    torch.manual_seed(0)
    return HybridLM(HybridConfig(
        vocab_size=vocab, d_model=32, d_ff=48, layer_types=[DELTA, ATTENTION, DELTA, ATTENTION], attn_heads=4,
        attn_kv_heads=2, attn_head_dim=16, rope_theta=1e4, delta_k_heads=8, delta_v_heads=8, delta_k_dim=8,
        delta_v_dim=8, loop_start=2, loop_end=4, backend='reference')).eval()


@pytest.fixture
def config(tmp_path):
    from src.tests.test_data import CORPUS, make_tokenizer
    records = [f'document {i}: ' + ' '.join(CORPUS[(i + j) % len(CORPUS)] for j in range(6)) for i in range(300)]
    manifest = prepare_stream(records, tmp_path / 'data', make_tokenizer(tmp_path / 'tok'), seq_len=32,
                              train_tokens=None, validation_documents=10, train_probe_documents=10)
    train = dict(device='cpu', precision='fp32', seq_len=32, micro_batch=2, tokens_per_step=128, eval_sequences=4,
                 log_every=1, checkpoint_minutes=1e9, head_chunk=40)
    return {'run': {'output_dir': str(tmp_path / 'out')}, 'data': {'manifest': str(manifest)}, 'train': train,
            'transfer': {'tokens': 128 * 20, 'micro_batch': 2, 'init': {'default': 'neighbour', 3: 'attention'}},
            'distill': {'tokens': 128 * 6, 'gain_every': 2, 'gain_tokens': 16},
            'variants': {'loop': {'loop_iters': 3}, 'control': {'loop_iters': 1}, 'keep': {'keep': [1], 'loop_iters': 1}}}


def test_shared_head_kl_matches_autograd():
    torch.manual_seed(0)
    hidden, teacher = torch.randn(2, 7, 8, requires_grad=True), torch.randn(2, 7, 8)
    weight, labels = torch.randn(50, 8), torch.randint(0, 50, (2, 7))
    labels[0, 3] = -100
    loss, ce, kl, agree = shared_head_kl(hidden, teacher, weight, labels, 0.7, 0.2, chunk=5)
    (3 * loss).backward()
    reference = hidden.detach().clone().requires_grad_(True)
    s, t, mask = F.linear(reference, weight).log_softmax(-1), F.linear(teacher, weight).log_softmax(-1), labels != -100
    kl_ref = ((t.exp() * (t - s)).sum(-1) * mask).sum()
    ce_ref = F.cross_entropy(F.linear(reference, weight).flatten(0, 1), labels.flatten(), reduction='sum')
    (3 * (0.7 * kl_ref + 0.2 * ce_ref)).backward()
    assert torch.allclose(kl, kl_ref, atol=1e-4) and torch.allclose(ce, ce_ref, atol=1e-4)
    assert torch.allclose(hidden.grad, reference.grad, atol=1e-5)
    assert int(shared_head_kl(teacher, teacher, weight, labels)[3]) == 13


def test_transfer_loss_scale():
    h, target = torch.randn(2, 5, 8), torch.randn(2, 5, 8)
    assert transfer_loss(target, target, h) == 0
    assert transfer_loss(torch.zeros_like(target), target, h) == pytest.approx(1.0)


def test_transfer_then_sensitivity_then_distill(config):
    model = donor()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    run, mixers, result = transfer(config, donor=model)
    records = [json.loads(line) for line in run.log_path.read_text().splitlines()]
    assert sorted(mixers) == [1, 3] and result['mean_error'] < records[0]['mean_error']
    table = sensitivity(config, donor=model)
    assert set(table['single']) == {'1', '3'} and len(table['cumulative']) == 1
    assert all(v['kl'] > 0 for v in table['single'].values())

    run, student, final = distill(config, 'loop', donor=model)
    assert {'kl_iters1', 'kl_iters3', 'residual_iters3', 'donor_ce'} <= set(final)
    assert student.loop_gain.detach().abs().sum() > 0 and ATTENTION not in student.config.layer_types
    logged = [json.loads(line) for line in run.log_path.read_text().splitlines()]
    assert any('top_gain' in r for r in logged) and {r.get('iters') for r in logged} > {None, 1}

    _, control, final = distill(config, 'control', donor=model)
    assert control.loop_gain.abs().sum() == 0 and 'kl_iters3' not in final
    _, kept, _ = distill(config, 'keep', donor=model)
    assert kept.config.layer_types == [DELTA, ATTENTION, DELTA, DELTA]
    assert kept.layers[1] is model.layers[1]          # layers before the first trained one stay the donor's
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())     # the donor never changes


def test_distill_resumes_exactly(config, monkeypatch):
    model = donor()
    transfer(config, donor=model)
    _, whole, _ = distill(config, 'loop', donor=model)
    config['variants']['again'] = config['variants']['loop']
    import src.training.hybrid as trainer
    original = trainer.Run.loop

    def interrupted(self, train_step, evaluate, save, max_steps=None):
        result = original(self, train_step, evaluate, save, max_steps)
        if max_steps:
            save('latest.pt')
        return result
    monkeypatch.setattr(trainer.Run, 'loop', interrupted)
    monkeypatch.setattr(trainer, 'top_gain', lambda m, x, u, rounds: (m.gain() ** 2).sum()[None])   # no RNG
    _, whole, _ = distill(config, 'again', donor=model)
    config['variants']['split'] = config['variants']['loop']
    distill(config, 'split', donor=model, max_steps=3)
    run, resumed, _ = distill(config, 'split', donor=model)
    assert run.step == 6
    for (name, a), (_, b) in zip(whole.state_dict().items(), resumed.state_dict().items()):
        assert torch.allclose(a, b, atol=1e-6), name


def test_unknown_variant_is_an_error(config):
    with pytest.raises(ValueError, match='unknown variant'):
        settings_for(config, 'distill', 'nope')


def test_recall_probes_and_table(config, tmp_path):
    from src.data.tokenizer import DonorTokenizer
    tokenizer, filler = DonorTokenizer(tmp_path / 'tok'), list(range(1, 101))
    for ids, start in recall_probes(tokenizer, filler, 40, 5):
        text, answer = tokenizer.decode(ids[:start]), tokenizer.decode(ids[start:])
        assert len(answer) == 6 and answer[1:].isdigit() and text.count('access code') == 5
        name = text.rsplit('code for ', 1)[1].split(' is')[0]
        assert f'The access code for {name} is{answer}.' in text
    model = donor()
    transfer(config, donor=model)
    table = recall(config, donor=model, distances=(16, 32), count=2, tokenizer=tokenizer)
    assert set(table['donor']) == {'16', '32'} and 'converted, before distillation' in table
