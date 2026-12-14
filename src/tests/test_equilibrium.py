"""Lolapop-EQ model: mixer math, fixed point, train = inference, state, switches."""
import math

import pytest
import torch
import torch.nn.functional as F

from src.models.equilibrium import (EQConfig, EquilibriumLM, SpikeLinear, count_parameters, decay_bias,
                                    delta_rule_reference, delta_rule_step, equilibrium_loss,
                                    jacobian_penalty, parameter_category, step_weights)

CUDA = torch.cuda.is_available()


def tiny(**overrides):
    values = dict(vocab_size=97, d_model=32, num_heads=2, d_ff=48, damping=0.5, max_iters=300, tol=1e-6)
    values.update(overrides)
    return EQConfig(**values)


def model(seed=0, **overrides):
    torch.manual_seed(seed)
    return EquilibriumLM(tiny(**overrides)).eval()


def random_inputs(B=2, T=17, H=3, D=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = F.normalize(torch.randn(B, T, H, D, generator=g), dim=-1) * D ** -0.5
    k = F.normalize(torch.randn(B, T, H, D, generator=g), dim=-1)
    v = torch.randn(B, T, H, D, generator=g)
    gate = F.logsigmoid(torch.randn(B, T, H, generator=g) + 3)
    beta = torch.rand(B, T, H, generator=g)
    state = torch.randn(B, H, D, D, generator=g) * .1
    return q, k, v, gate, beta, state


def test_reference_scan_matches_fla_naive_and_single_step():
    q, k, v, g, beta, s0 = random_inputs()
    o, s = delta_rule_reference(q, k, v, g, beta, s0)
    step_o, step_s = delta_rule_step(q[:, 0], k[:, 0], v[:, 0], g[:, 0], beta[:, 0], s0)
    torch.testing.assert_close(step_o, o[:, 0])
    naive = pytest.importorskip('fla.ops.gated_delta_rule.naive')
    o2, s2 = naive.naive_recurrent_gated_delta_rule(q, k, v, beta, g, scale=1.0, initial_state=s0,
                                                     output_final_state=True)
    torch.testing.assert_close(o, o2, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(s, s2, atol=1e-6, rtol=1e-5)


def test_delta_rule_writes_value_for_its_key():
    """β=1, α=1, unit key: reading the key returns the written value (copy behaviour)."""
    D = 4
    k = torch.zeros(1, 2, 1, D); k[0, :, 0, 0] = 1
    v = torch.randn(1, 2, 1, D)
    o, _ = delta_rule_reference(k, k, v, torch.zeros(1, 2, 1), torch.ones(1, 2, 1))
    torch.testing.assert_close(o[0, 1, 0], v[0, 1, 0])  # second write overwrote the first


def test_parallel_fixed_point_equals_token_by_token_inference():
    m = model()
    ids = torch.randint(0, 97, (2, 12), generator=torch.Generator().manual_seed(1))
    logits, result = m.logits(ids)
    assert result['residual_trace'][-1] < 1e-5
    state, outputs = m.init_state(2), []
    for t in range(ids.shape[1]):
        out, state, info = m.step(ids[:, t], state)
        outputs.append(out)
    torch.testing.assert_close(torch.stack(outputs, 1), logits, atol=1e-4, rtol=1e-4)


def test_prefill_then_step_continues_the_same_sequence():
    m = model()
    ids = torch.randint(0, 97, (2, 14), generator=torch.Generator().manual_seed(2))
    full, _ = m.logits(ids)
    last, state, _ = m.prefill(ids[:, :6])
    torch.testing.assert_close(last, full[:, 5], atol=1e-4, rtol=1e-4)
    last2, state2, _ = m.prefill(ids[:, 6:10], state)  # chunked prefill continues the state
    torch.testing.assert_close(last2, full[:, 9], atol=1e-4, rtol=1e-4)
    for t in range(10, 14):
        last2, state2, _ = m.step(ids[:, t], state2)
    torch.testing.assert_close(last2, full[:, -1], atol=1e-4, rtol=1e-4)
    assert state2.position == 14


def test_coda_mixers_carry_state():
    m = model()
    state = m.init_state(1)
    assert len(state.coda) == m.config.n_coda == 2
    _, state, _ = m.step(torch.tensor([3]), state)
    assert all(s.abs().sum() > 0 for s in state.coda)
    # A coda mixer must see earlier tokens: same last token, different history.
    a, _, _ = m.prefill(torch.tensor([[1, 2, 3, 9]]))
    b, _, _ = m.prefill(torch.tensor([[4, 5, 6, 9]]))
    assert (a - b).abs().max() > 1e-4


def test_state_size_independent_of_iterations_and_tokens():
    m = model()
    ids = torch.randint(0, 97, (1, 9))
    sizes = set()
    for iters in (1, 3, 40):
        _, state, _ = m.prefill(ids, max_iters=iters)
        sizes.add(state.nbytes)
        _, state, _ = m.step(torch.tensor([5]), state, max_iters=iters)
        sizes.add(state.nbytes)
    c = m.config
    expected = (c.n_prelude + c.n_core * c.n_slots + c.n_coda) * c.num_heads * c.head_dim ** 2 * 4
    assert sizes == {expected}


def test_causal_parallel_solve():
    m = model()
    ids = torch.randint(0, 97, (1, 10), generator=torch.Generator().manual_seed(3))
    changed = ids.clone(); changed[0, 7:] = (changed[0, 7:] + 1) % 97
    a, _ = m.logits(ids)
    b, _ = m.logits(changed)
    torch.testing.assert_close(a[:, :7], b[:, :7], atol=1e-5, rtol=1e-5)


def test_damped_iteration_contracts_and_first_step_is_undamped():
    m = model()
    ids = torch.randint(0, 97, (1, 8))
    x, _ = m.encode(ids)
    zero = torch.zeros_like(x)
    py, pz, _ = m.phi(zero, zero, x)
    y1, z1, r1, _ = m._update(zero, zero, x, first=True)
    torch.testing.assert_close(y1, py) and torch.testing.assert_close(z1, pz)
    assert math.isinf(float(r1.max()))
    trace = m.solve(ids, max_iters=30, tol=0)['residual_trace'][1:]
    assert trace[-1] < trace[0] * 0.1


def test_phantom_gradient_supervises_each_grad_step():
    m = model().train()
    ids = torch.randint(0, 97, (2, 8))
    out = m(ids, n_solve=3, grad_steps=2)
    assert len(out['hiddens']) == 2 and out['iterations'] == 5
    assert out['fp_residual'] is not None and out['fp_residual'].requires_grad
    assert len(out['residual_trace']) == 5 and out['residual_trace'][0] is None
    first_only = m(ids, n_solve=0, grad_steps=1)
    assert first_only['fp_residual'] is None
    loss, parts = equilibrium_loss(m, ids, torch.randint(0, 97, (2, 8)), n_solve=2, grad_steps=2,
                                   lambda_fp=.1, gamma=.5)
    loss.backward()
    assert all(p.grad is not None for p in m.core.parameters())
    assert step_weights(2) == [1 / 3, 2 / 3]


def test_jacobian_penalty_is_differentiable_and_positive():
    m = model().train()
    out = m(torch.randint(0, 97, (1, 6)), n_solve=2, grad_steps=1)
    penalty = jacobian_penalty(m, out['u'], out['x'])
    assert penalty > 0
    penalty.backward()
    assert m.core[0].mix.q.weight.grad.abs().sum() > 0


def test_donor_shaped_config_builds_at_52_2M():
    m = EquilibriumLM(EQConfig())
    assert abs(count_parameters(m) - 52.2e6) <= 0.1e6
    assert len(list(m.named_blocks())) == 6


def test_spike_schedule_toggles_only_named_blocks():
    m = model()
    m.spike_schedule({'coda'})
    flags = {name: [l.quantize for l in b.ffn.linears()] for name, b in m.named_blocks()}
    assert flags == {'prelude.0': [False] * 3, 'prelude.1': [False] * 3, 'core.0': [False] * 3,
                     'core.1': [False] * 3, 'coda.0': [True] * 3, 'coda.1': [True] * 3}
    m.spike_schedule({'coda', 'core.1'})
    assert [l.quantize for l in m.core[1].ffn.linears()] == [True] * 3
    assert not any(l.quantize for l in m.core[0].ffn.linears())
    assert not any(isinstance(l, SpikeLinear) and l.quantize for l in m.core[0].mix.modules())
    with pytest.raises(ValueError):
        m.spike_schedule({'core.7'})
    m.record_spikes(True)
    m(torch.randint(0, 97, (1, 5)), grad_steps=1)
    assert set(m.spike_rates()) == {'coda.0', 'coda.1', 'core.1'}


def test_freeze_keeps_only_mixers_trainable():
    m = model()
    m.freeze(except_={'mixers'})
    trainable = {n for n, p in m.named_parameters() if p.requires_grad}
    assert trainable and all('.mix.' in n for n in trainable)
    assert {parameter_category(n) for n, _ in m.named_parameters()} == {'mixers', 'ffn', 'norms', 'embed'}
    m.unfreeze()
    assert all(p.requires_grad for p in m.parameters())


def test_decay_bias_spans_half_lives():
    alpha = torch.sigmoid(decay_bias(9, 8, 2048).double())
    half_lives = -1 / torch.log2(alpha)
    torch.testing.assert_close(half_lives[[0, -1]], torch.tensor([8., 2048.], dtype=torch.float64),
                               atol=1e-3, rtol=1e-4)


@pytest.mark.skipif(not CUDA, reason='CUDA required')
def test_cuda_training_refuses_python_scan():
    m = model().cuda().train()
    m.set_backend('reference')
    with pytest.raises(RuntimeError, match='FLA'):
        m(torch.randint(0, 97, (1, 4), device='cuda'), grad_steps=1)


@pytest.mark.skipif(not CUDA, reason='CUDA required')
def test_fla_model_matches_reference_model():
    pytest.importorskip('fla.ops.gated_delta_rule')
    torch.backends.cuda.matmul.allow_tf32 = False
    m = model(d_model=128, num_heads=2, d_ff=96).cuda()
    ids = torch.randint(0, 97, (2, 70), device='cuda')
    m.set_backend('reference')
    ref, _ = m.logits(ids, max_iters=4, tol=0)
    m.set_backend('fla')
    fla, _ = m.logits(ids, max_iters=4, tol=0)
    torch.testing.assert_close(fla, ref, atol=2e-2, rtol=2e-2)
    # recurrent step kernel
    state = m.init_state(2, 'cuda')
    out, state, _ = m.step(ids[:, 0], state, max_iters=4, tol=0)
    torch.testing.assert_close(out, ref[:, 0], atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not CUDA, reason='CUDA required')
def test_fused_path_and_cuda_graphs_match_eager_on_gpu():
    pytest.importorskip('fla.ops.gated_delta_rule')
    torch.backends.cuda.matmul.allow_tf32 = False
    m = model(d_model=128, num_heads=2, d_ff=96).cuda()
    ids = torch.randint(0, 97, (2, 64), device='cuda')
    with torch.no_grad():
        eager, _ = m.logits(ids, max_iters=5, tol=0)
        m.set_fused(True)
        fused, _ = m.logits(ids, max_iters=5, tol=0)
        m.set_cuda_graphs(True)
        graphed, solved = m.logits(ids, max_iters=5, tol=0)
        graphed_again, _ = m.logits(ids, max_iters=5, tol=0)   # replay of the captured graph
    torch.testing.assert_close(fused, eager, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(graphed, fused, atol=0, rtol=0)
    torch.testing.assert_close(graphed_again, fused, atol=0, rtol=0)
    assert len(m._graphs) == 1 and solved['iterations'] == 5
    # Training forward: graphed no-grad iterations, then differentiable grad steps.
    m.train()
    out = m(ids, n_solve=4, grad_steps=2)
    sum(h.float().pow(2).mean() for h in out['hiddens']).backward()
    assert len(out['residual_trace']) == 6 and out['residual_trace'][0] is None
    assert all(p.grad is not None for p in m.core.parameters())
