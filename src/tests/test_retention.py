"""Retention gates: exact at β = 1, soft path, eviction, streaming, capacity loss, lookup data, training and scoring."""
import json
import random

import pytest
import torch
import torch.nn.functional as F

from src.convert.qwen35 import add_retention
from src.data.lookup import lookup_window, make_lookup
from src.models.hybrid import ATTENTION, HybridConfig, HybridLM
from src.models.retention import capacity_loss, evict, retained_attention, soft_count
from src.tests.test_hybrid_training import config, donor  # noqa: F401  (fixture)
from src.training.hybrid import transfer
from src.training.retention import Cache, lower_bound, restore_gates, score, settings_for, stream_hidden, train

IDS = torch.randint(0, 300, (2, 40), generator=torch.Generator().manual_seed(1))


def gated(bias=40., **settings):
    base = donor()
    torch.manual_seed(3)
    return base, add_retention(base, hidden=16, bias=bias, **settings)


def dense(q, k, v, log_beta, power=1., window=0):
    groups, T = q.shape[1] // k.shape[1], q.shape[2]
    k, v, fade = (t.repeat_interleave(groups, 1) for t in (k, v, log_beta))
    age = torch.arange(T, device=q.device)[:, None] - torch.arange(T, device=q.device)
    scores = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5 + fade[:, :, None] * (age.clamp_min(0).float() ** power * (age >= window))
    return scores.masked_fill(age < 0, -torch.inf).softmax(-1) @ v


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='needs CUDA'))])
@pytest.mark.parametrize('size', [16, 256])                        # 256: the donor's head size
@pytest.mark.parametrize('rule', [(1., 0), (0.25, 64)])
def test_soft_attention_and_its_gradient(device, size, rule):
    torch.manual_seed(0)
    full = device == 'cuda' and size == 256                        # the kernels and precision of real training
    T, dtype = (2048, torch.bfloat16) if full else (128, torch.float32)
    q, k, v = (torch.randn(2, h, T, size, device=device, dtype=dtype) for h in (4, 2, 2))
    fade = (-torch.rand(2, 2, T, device=device) * 0.1).requires_grad_(True)
    out, expected = retained_attention(q, k, v, fade, *rule).float(), dense(q.float(), k.float(), v.float(), fade, *rule)
    assert (out - expected).norm() < (2e-2 if full else 1e-5) * expected.norm()
    probe = torch.randn_like(out)
    a, b = (torch.autograd.grad((t * probe).sum(), fade)[0] for t in (out, expected))
    assert (a - b).norm() < (5e-2 if full else 1e-3) * b.norm()


def test_open_gates_change_nothing_and_the_donor_is_untouched():
    base, model = gated()
    expected = base(IDS)['hidden']
    assert torch.allclose(model(IDS)['hidden'], expected, atol=1e-5)
    for chunk in (1, 7, 40):
        assert torch.allclose(stream_hidden(model, IDS, chunk), expected, atol=1e-4)
    assert base.config.retention_layers == [] and base.layers[1].mixer.retention is None
    assert model.config.retention_layers == [1, 3] and model.layers[1].mixer.q_proj is base.layers[1].mixer.q_proj
    rebuilt = HybridLM(HybridConfig(**vars(model.config)))
    rebuilt.load_state_dict(model.state_dict(), strict=True)
    assert torch.allclose(rebuilt(IDS)['hidden'], expected, atol=1e-5)
    with pytest.raises(ValueError, match='attention layers'):
        add_retention(base, [0])


def test_eviction_keeps_the_best_tokens_in_order():
    k = torch.arange(6.).view(1, 1, 6, 1).expand(1, 2, 6, 4)
    positions = torch.arange(6).expand(1, 2, 6)
    fade = torch.tensor([[[-.001, -5, -.001, -5, -.001, -5], [-5, -.001, -5, -.001, -5, -.001]]])
    kept = evict(k, k, fade, positions, 6, 3)
    assert kept[3].tolist() == [[[0, 2, 4], [1, 3, 5]]] and torch.equal(kept[0][..., 0].long(), kept[3])
    assert evict(k, k, fade, positions, 6, 3, policy='recent')[3].tolist() == [[[3, 4, 5]] * 2]
    long = torch.arange(20).expand(1, 2, 20)
    k20, fade20 = torch.zeros(1, 2, 20, 4), torch.zeros(1, 2, 20)
    assert evict(k20, k20, fade20, long, 20, 6, policy='sink')[3].tolist() == [[[0, 1, 2, 3, 18, 19]] * 2]
    assert evict(k, k, fade, positions, 6, 3, buffer=4)[0].shape[2] == 6      # below budget + buffer
    assert evict(k, k, fade, positions, 6, 0)[0].shape[2] == 6                # no budget


def test_age_power_and_recent_window():
    k, positions = torch.zeros(1, 1, 6, 4), torch.arange(6).expand(1, 1, 6)
    fade = torch.tensor([[[-.2, -1., -.9, -.8, -.7, -.6]]])            # the oldest token has the best log β
    kept = lambda **kw: evict(k, k, fade, positions, 6, 2, **kw)[3].tolist()[0][0]  # noqa: E731
    assert kept() == kept(power=1.) == [0, 5]                          # ages 7..2: scores -1.4 -6 -4.5 -3.2 -2.1 -1.2
    assert kept(power=0.) == [0, 5]
    old = torch.tensor([[[-.5, -1., -.9, -.8, -.7, -.6]]])
    assert evict(k, k, old, positions, 6, 2)[3].tolist() == [[[4, 5]]]              # age beats the better log β
    assert evict(k, k, old, positions, 6, 2, power=0.)[3].tolist() == [[[0, 5]]]
    assert evict(k, k, old, positions, 6, 3, power=0., window=2)[3].tolist() == [[[0, 4, 5]]]
    worst_new = torch.tensor([[[-.1, -.1, -.1, -.1, -9., -9.]]])
    assert evict(k, k, worst_new, positions, 6, 3, window=1)[3].tolist()[0][0][-1] == 5
    for bad in (dict(power=-1.), dict(window=2)):
        with pytest.raises(ValueError, match='window'):
            evict(k, k, fade, positions, 6, 2, **bad)


def test_cache_keeps_the_configured_rule():
    _, model = gated(power=0.25, window=3)
    with Cache(model, 8):
        assert (model.config.retention_power, model.config.retention_window) == (0.25, 3)
    with Cache(model, 8, power=1., window=0):
        assert (model.config.retention_power, model.config.retention_window) == (1., 0)
    assert (model.config.retention_power, model.config.retention_window) == (0.25, 3)


def test_budget_bounds_the_cache():
    _, model = gated(bias=2.)
    for policy in ('gate', 'recent'):
        with Cache(model, 8, policy):
            state, sizes = None, []
            for part in IDS.split(5, 1):
                state = model(part, state=state, output_state=True)['state']
                sizes.append([state.layers[i][0].shape[2] for i in (1, 3)])
        assert max(map(max, sizes)) == 8 and int(state.layers[1][4]) == 40
        if policy == 'recent':
            assert state.layers[1][3][0, 0].tolist() == list(range(32, 40))
    assert model.config.retention_budget == 0


def test_soft_count_and_capacity_loss():
    fade = (-torch.rand(1, 2, 30) * 0.2).requires_grad_(True)
    expected = torch.stack([(fade[..., :t + 1] * (t - torch.arange(t + 1))).exp().sum(-1) for t in range(30)], -1)
    held, t = soft_count(fade, chunk=7)
    assert torch.allclose(held, expected, atol=1e-5) and t.tolist() == list(range(30))
    assert soft_count(fade, stride=4)[1].tolist() == list(range(1, 30, 4))
    age = t[:, None] - t
    by_rule = ((fade[:, :, None] * age.clamp_min(0).float() ** .25 * (age >= 3)).exp() * (age >= 0)).sum(-1)
    assert torch.allclose(soft_count(fade, power=.25, window=3)[0], by_rule, atol=1e-5)
    over = (expected - 4).clamp_min(0) / (torch.arange(30) - 4).clamp_min(1)
    loss = capacity_loss(fade, 4)
    assert loss.item() == pytest.approx((over.sum() / (over > 0).sum()).item(), rel=1e-5)
    assert torch.autograd.grad(loss, fade)[0].min() >= 0          # descent lowers log β
    assert capacity_loss(fade, 100) == 0


def test_checkpointed_blocks_give_the_same_gate_gradients():
    grads = []
    for on in (False, True):
        base, model = gated(bias=1.)
        base.requires_grad_(False)
        model.checkpoint_blocks = on
        hidden = model(IDS)['hidden']
        (hidden.square().mean() + capacity_loss(model.layers[1].mixer.log_beta, 4)
         + capacity_loss(model.layers[3].mixer.log_beta, 4)).backward()
        assert all(p.grad is None for p in base.parameters())
        grads.append([p.grad for i in (1, 3) for p in model.layers[i].mixer.retention.parameters()])
    assert all(g.abs().sum() > 0 for g in grads[0])
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(*grads))


def test_lookup_windows(config, tmp_path):  # noqa: F811
    from src.data.tokenizer import DonorTokenizer
    tokenizer, rng = DonorTokenizer(tmp_path / 'tok'), random.Random(0)
    text = torch.arange(1, 1501) % 250
    for _ in range(5):
        ids, labels = lookup_window(text, tokenizer, rng, 3)
        assert ids.shape == labels.shape == text.shape
        marked = labels != -100
        assert 0 < marked.sum() and torch.equal(ids[1:][marked[:-1]], labels[:-1][marked[:-1]])
        runs = ''.join('x' if m else ' ' for m in marked.tolist()).split()
        assert len(runs) == 3
        starts = [i for i in range(len(marked)) if marked[i] and (i == 0 or not marked[i - 1])]
        for start, run in zip(starts, runs):                       # the answer was stated before it is asked for
            answer = tokenizer.decode(labels[start:start + len(run)].tolist()).strip()
            assert answer and answer in tokenizer.decode(ids[:start + 1].tolist())
    assert not any('access code' in ' '.join(make_lookup(rng)).lower() for _ in range(200))


def test_train_resume_and_score(config, tmp_path, monkeypatch):  # noqa: F811
    from src.data.tokenizer import DonorTokenizer
    tokenizer, model = DonorTokenizer(tmp_path / 'tok'), donor()
    transfer(config, donor=model)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    config['retention'] = dict(keep=[3], hidden=16, bias=3.0, buffer=4, chunk=8, seq_len=256, micro_batch=1, tokens=512 * 6,
                               tokens_per_step=512, eval_sequences=2, lookup_facts=1, cap_stride=2, lr=1e-2, probes=4,
                               distances=[16, 32], eval_every=100,
                               variants={'small': {'budget': 8}, 'split': {'budget': 8},
                                         'donor': {'budget': 8, 'teacher': 'donor'}})
    run, student, final = train(config, 'small', donor=model, tokenizer=tokenizer)
    log = [json.loads(line) for line in run.log_path.read_text().splitlines()]
    steps = [r for r in log if r['event'] == 'train']
    assert len(steps) == 6 and {'capacity', 'grad_norm'} <= set(steps[0])
    assert any('kl_lookup' in r for r in steps) and any('kl_text' in r for r in steps)
    assert steps[-1]['capacity'] < steps[0]['capacity']
    assert {'kl_soft', 'kl_gate', 'kl_recent', 'kl_full'} <= set(final)
    assert student.config.layer_types.count(ATTENTION) == 1
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())

    calls, forward = [], HybridLM.forward
    monkeypatch.setattr(HybridLM, 'forward', lambda self, ids, *a, **k: (calls.append(k.get('prefix')),
                                                                        forward(self, ids, *a, **k))[1])
    train(config, 'donor', donor=model, tokenizer=tokenizer, max_steps=1)
    assert [p[0] for p in calls if p] == [0, 0]                   # nothing is shared with a donor teacher
    monkeypatch.undo()

    import src.training.hybrid as trainer
    original = trainer.Run.loop

    def interrupted(self, train_step, evaluate, save, max_steps=None):
        result = original(self, train_step, evaluate, save, max_steps)
        if max_steps:
            save('latest.pt')
        return result
    trainer.Run.loop = interrupted
    try:
        train(config, 'split', donor=model, tokenizer=tokenizer, max_steps=2)
        _, resumed, _ = train(config, 'split', donor=model, tokenizer=tokenizer)
    finally:
        trainer.Run.loop = original
    for (name, a), (_, b) in zip(student.state_dict().items(), resumed.state_dict().items()):
        assert torch.allclose(a, b, atol=1e-6), name

    table = score(config, 'small', donor=model, tokenizer=tokenizer)
    assert table['trained'] and [r['policy'] for r in table['rows']] == ['full', 'recent', 'sink', 'gate']
    assert all(set(r['recall']) == {'16', '32'} for r in table['rows'])
    from src.convert.qwen35 import read_hybrid
    fresh = add_retention(student, hidden=16)
    restore_gates(fresh, read_hybrid(run.directory / 'final.pt'))
    assert torch.equal(fresh.layers[3].mixer.retention.bias, student.layers[3].mixer.retention.bias)
    with pytest.raises(ValueError, match='unknown retention variant'):
        settings_for(config, 'nope')


def test_lower_bound():
    assert lower_bound(50, 50) == pytest.approx(0.929, abs=1e-3) and lower_bound(200, 200) > 0.98
