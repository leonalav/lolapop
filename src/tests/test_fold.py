"""Fold-in: the block write is the sequential delta rule, and the whole-sequence path equals streaming."""
import pytest
import torch

from src.convert.qwen35 import add_retention, read_hybrid
from src.models.equilibrium import delta_rule_reference
from src.models.fold import FoldIn, delta_write
from src.models.hybrid import HybridConfig, HybridLM
from src.models.retention import plan_evictions
from src.tests.test_hybrid_training import config, donor  # noqa: F401  (fixture)
from src.training.hybrid import transfer
from src.training.retention import score, stream_hidden, train

IDS = torch.randint(0, 300, (2, 60), generator=torch.Generator().manual_seed(1))
RULE = dict(budget=8, buffer=4, power=0.25, window=2, chunk=4, fold=True)


def folded(**settings):
    torch.manual_seed(3)
    model = add_retention(donor(), hidden=16, bias=2., **{**RULE, **settings})
    for i in model.config.retention_layers:
        with torch.no_grad():
            for p in model.layers[i].mixer.fold.parameters():
                p.add_(0.1 * torch.randn_like(p))
            model.layers[i].mixer.fold.mix_bias.fill_(0.)               # a large contribution
    return model


def test_block_write_is_the_sequential_delta_rule():
    torch.manual_seed(0)
    S, k, v, beta = torch.randn(2, 3, 6, 5), torch.randn(2, 3, 9, 6), torch.randn(2, 3, 9, 5), torch.rand(2, 3, 9)
    k = k / k.norm(dim=-1, keepdim=True)
    _, expected = delta_rule_reference(*(t.transpose(1, 2) for t in (k, k, v, torch.zeros_like(beta), beta)), S)
    assert torch.allclose(delta_write(S, k, v, beta), expected, atol=1e-5)


def test_plan_matches_streaming_and_paths_agree():
    model = folded()
    hidden = stream_hidden(model, IDS, 4)
    assert torch.allclose(model(IDS)['hidden'], hidden, atol=1e-4)
    i = model.config.retention_layers[0]
    mixer = model.layers[i].mixer
    state = None
    for part in IDS.split(4, 1):
        state = model(part, state=state, output_state=True)['state']
    last, evicted = plan_evictions(mixer.retention(model.layers[i].mixer_input(_input(model, i))), 4, **mixer._rule())
    kept = state.layers[i][3]
    final = (last == last.max()).long()
    final.scatter_(2, evicted[-1], 0)
    assert torch.equal(final.sum(-1), torch.full_like(final[..., 0], 8)) and final.gather(2, kept).all()
    assert state.layers[i][5].shape == (2, 2, mixer.dim, mixer.dim)
    off = [model.layers[j].mixer for j in model.config.retention_layers]
    saved = [m.fold for m in off]
    for m in off:
        m.fold = None
    assert not torch.allclose(stream_hidden(model, IDS, 4), hidden, atol=1e-3)
    for m, fold in zip(off, saved):
        m.fold = fold
    rebuilt = HybridLM(HybridConfig(**vars(model.config)))
    rebuilt.load_state_dict(model.state_dict(), strict=True)
    assert torch.allclose(rebuilt(IDS)['hidden'], hidden, atol=1e-4)


def _input(model, i):
    record = {}
    model(IDS, record=record)
    return record[i - 1]


def test_nothing_changes_before_the_first_eviction():
    model, plain = folded(), folded()
    for i in plain.config.retention_layers:
        plain.layers[i].mixer.fold = None
    a, b = (stream_hidden(m, IDS, 4) for m in (model, plain))
    assert torch.allclose(a[:, :12], b[:, :12], atol=1e-5) and not torch.allclose(a[:, 12:], b[:, 12:], atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_cuda_attention_with_evictions():                              # the kernels and sizes of real training
    from src.models.retention import evicting_attention
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, h, 2048, 256, device='cuda', dtype=torch.bfloat16, requires_grad=True) for h in (8, 2, 2))
    last, _ = plan_evictions(-torch.rand(1, 2, 2048, device='cuda'), 128, budget=256, buffer=128, power=.25, window=64)
    out = evicting_attention(q, k, v, last, 128).float()
    expected = evicting_attention(q.cpu().float(), k.cpu().float(), v.cpu().float(), last.cpu(), 128).cuda()
    assert (out - expected).norm() < 2e-2 * expected.norm()
    probe = torch.randn_like(out)
    a, b = (torch.autograd.grad((t * probe).sum(), v)[0].float() for t in (out, expected))
    assert (a - b).norm() < 5e-2 * b.norm()


def test_train_and_score(config, tmp_path):  # noqa: F811
    from src.data.tokenizer import DonorTokenizer
    tokenizer, model = DonorTokenizer(tmp_path / 'tok'), donor()
    transfer(config, donor=model)
    config['retention'] = dict(keep=[3], hidden=16, bias=3.0, buffer=8, chunk=8, seq_len=256, micro_batch=1, tokens=512 * 4,
                               tokens_per_step=512, eval_sequences=2, lookup_facts=1, cap_stride=2, lr=1e-2, probes=4,
                               distances=[16, 32], eval_every=100, power=0.25, window=2,
                               variants={'small': {'budget': 8},
                                         'fold': {'budget': 8, 'fold': True, 'gates_from': 'small'},
                                         'kl': {'budget': 8, 'fold': True, 'gates_from': 'small', 'lambda_ntp': 0.,
                                                'scalar_lr_scale': 10}})
    _, plain, _ = train(config, 'small', donor=model, tokenizer=tokenizer)
    run, student, final = train(config, 'fold', donor=model, tokenizer=tokenizer)
    fresh = FoldIn(student.config.attn_heads, student.config.attn_kv_heads, student.config.attn_head_dim)
    mixer = student.layers[3].mixer
    assert all(torch.equal(a, b) for a, b in zip(mixer.retention.parameters(), plain.layers[3].mixer.retention.parameters()))
    assert all(not torch.equal(a, b) for a, b in zip(mixer.fold.parameters(), fresh.parameters()))
    assert final['kl_soft'] == pytest.approx(final['kl_gate'], abs=1e-4)
    assert any('.fold.' in k for k in read_hybrid(run.directory / 'final.pt')['model'])
    _, faster, _ = train(config, 'kl', donor=model, tokenizer=tokenizer)
    moved = [float((m.layers[3].mixer.fold.decay - fresh.decay).abs().max()) for m in (student, faster)]
    assert moved[1] > 3 * moved[0]
    rows = score(config, 'fold', donor=model, tokenizer=tokenizer)['rows']
    gate = next(r for r in rows if r['policy'] == 'gate')
    assert gate['kl_ungated'] == pytest.approx(final['kl_gate'], abs=1e-4)
