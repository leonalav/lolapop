"""Qwen3.5-style hybrid: donor parity, donor-exact loop, decoding parity, top gain, layer replacement."""
import inspect

import pytest
import torch

from src.convert.qwen35 import attention_layers, convert, delta_init, replace_attention
from src.inference.engine import InferenceEngine
from src.models.hybrid import ATTENTION, DELTA, HybridConfig, HybridLM, top_gain

LAYERS = ['linear_attention', 'linear_attention', 'linear_attention', 'full_attention'] * 2
DONOR = dict(attention_bias=False, attn_output_gate=True, head_dim=16, hidden_act='silu', hidden_size=32,
             intermediate_size=48, layer_types=LAYERS, linear_conv_kernel_dim=4, linear_key_head_dim=8,
             linear_num_key_heads=8, linear_num_value_heads=8, linear_value_head_dim=8, num_attention_heads=4,
             num_key_value_heads=2, num_hidden_layers=8, rms_norm_eps=1e-6, tie_word_embeddings=True,
             vocab_size=97, eos_token_id=0, max_position_embeddings=512,
             rope_parameters={'rope_type': 'default', 'rope_theta': 1e4, 'partial_rotary_factor': 0.5,
                              'mrope_section': [2, 1, 1], 'mrope_interleaved': True})


@pytest.fixture(scope='module')
def reference():
    transformers = pytest.importorskip('transformers')
    from transformers.models.qwen3_5 import modeling_qwen3_5 as source
    config = transformers.models.qwen3_5.configuration_qwen3_5.Qwen3_5TextConfig(**DONOR)
    torch.manual_seed(0)
    model = transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5ForCausalLM(config).float().eval()
    with torch.no_grad():                            # exercise every parameter away from its neutral init
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return model, source


def tiny(loop=(4, 7), seed=0):
    torch.manual_seed(seed)
    c = HybridConfig(vocab_size=97, d_model=32, d_ff=48,
                     layer_types=[DELTA, DELTA, DELTA, ATTENTION] * 2, attn_heads=4, attn_kv_heads=2, attn_head_dim=16,
                     rope_theta=1e4, delta_k_heads=8, delta_v_heads=8, delta_k_dim=8, delta_v_dim=8,
                     loop_start=loop[0], loop_end=loop[1])
    model = HybridLM(c).eval()
    with torch.no_grad():
        for layer in model.layers:
            if hasattr(layer, 'linear_attn'):
                layer.linear_attn.conv1d.weight.add_(0.2 * torch.randn_like(layer.linear_attn.conv1d.weight))
                layer.linear_attn.dt_bias.fill_(-1.0)
    return model


def ids(batch=2, length=20, seed=1):
    return torch.randint(0, 97, (batch, length), generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_converted_model_equals_transformers(reference, device, monkeypatch):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('needs a GPU')
    donor, source = reference
    if device == 'cpu':    # Transformers dispatches to the CUDA-only FLA kernel whenever it is installed
        kernel = inspect.unwrap(source.torch_chunk_gated_delta_rule)
        for cls_globals in (source.__dict__,):
            monkeypatch.setitem(cls_globals, 'torch_chunk_gated_delta_rule', kernel)
        for layer in donor.model.layers:
            if hasattr(layer, 'linear_attn') and hasattr(layer.linear_attn, 'torch_chunk_gated_delta_rule'):
                monkeypatch.setattr(layer.linear_attn, 'torch_chunk_gated_delta_rule', kernel)
    tensors = {k.replace('model.', 'model.language_model.', 1): v.clone() for k, v in donor.state_dict().items()
               if k != 'lm_head.weight'}
    tensors.update({'model.visual.x': torch.zeros(3), 'mtp.y': torch.zeros(2)})
    model, report = convert(DONOR, tensors, loop=(4, 8))
    assert report['new_parameters'] == ['loop_gain'] and report['dropped_parameters'] == {'visual': 3, 'mtp': 2}
    donor, model, x = donor.to(device), model.to(device).eval(), ids().to(device)
    with torch.no_grad():
        try:
            expected = donor(input_ids=x, use_cache=False).logits
        except ValueError as error:
            if device == 'cpu' and 'Triton' in str(error):
                pytest.skip('this Transformers build cannot bypass FLA on the CPU')
            raise
    for iters in (1, 3):
        actual, _ = model.logits(x, iters=iters)
        assert (actual - expected).abs().max() < (2e-5 if device == 'cpu' else 2e-2)
    with pytest.raises(ValueError, match='unmapped'):
        convert(DONOR, {**tensors, 'model.other': torch.zeros(1)}, loop=(4, 8))
    donor.to('cpu')


def test_zero_gain_loop_is_the_single_pass_and_can_learn():
    model, x = tiny(), ids()
    one = model.logits(x, iters=1)[0]
    many, out = model.logits(x, iters=5)
    assert torch.equal(one, many) and float(out['residual'].max()) == 0
    out = model(x, iters=2)
    model.head(out['hidden']).pow(2).mean().backward()
    assert model.loop_gain.grad.abs().sum() > 0
    model.zero_grad()
    model.head(model(x, iters=1)['hidden']).pow(2).mean().backward()
    assert model.loop_gain.grad is None or model.loop_gain.grad.abs().sum() == 0      # the no-loop control


def test_gain_is_bounded():
    model = tiny()
    with torch.no_grad():
        model.loop_gain.fill_(100.)
    assert model.gain().max() <= model.config.loop_gain_max


@pytest.mark.parametrize('gain', [0.0, 0.3])
def test_token_by_token_matches_parallel(gain):
    model, x = tiny(), ids(1, 18)
    with torch.no_grad():
        model.loop_gain.fill_(gain)
    parallel, out = model.logits(x, iters=80, tol=1e-6)
    assert out['iterations'] < 80
    first, state, _ = model.prefill(x[:, :7], max_iters=80, tol=1e-6)
    rows = [first]
    for t in range(7, 18):
        row, state, _ = model.step(x[:, t], state, max_iters=80, tol=1e-6)
        rows.append(row)
    assert (torch.stack(rows, 1) - parallel[:, 6:]).abs().max() < 2e-4
    assert state.position == 18


def test_all_delta_state_is_constant_and_attention_state_grows():
    model, x = tiny(), ids(1, 30)
    sizes = [model.prefill(x[:, :n])[1].nbytes for n in (5, 30)]
    per_token = 2 * 2 * 2 * 16 * 4                   # layers x (k, v) x KV heads x head_dim x fp32
    assert sizes[1] - sizes[0] == 25 * per_token
    converted = replace_attention(model, {i: delta_init(model, i) for i in attention_layers(model)})
    assert attention_layers(converted) == [] and attention_layers(model) == [3, 7]
    assert converted.prefill(x[:, :5])[1].nbytes == converted.prefill(x)[1].nbytes
    out, stats = InferenceEngine(converted, chunk_size=8).generate(x, max_new_tokens=4)
    assert out.shape[1] == 34


@pytest.mark.parametrize('init', ['neighbour', 'attention', 'fresh'])
def test_replacement_shares_everything_else(init):
    model = tiny()
    converted = replace_attention(model, {3: delta_init(model, 3, init)})
    assert converted.layers[3].mlp is model.layers[3].mlp and converted.layers[0] is model.layers[0]
    assert hasattr(model.layers[3], 'self_attn') and not hasattr(converted.layers[3], 'self_attn')
    assert converted.logits(ids())[0].isfinite().all()
    with pytest.raises(ValueError, match='not an attention layer'):
        replace_attention(model, {0: delta_init(model, 3)})


def test_top_gain_matches_the_exact_jacobian():
    model, x = tiny(), ids(1, 6)
    with torch.no_grad():
        model.loop_gain.copy_(0.2 * torch.rand(32))
    out = model(x, iters=4)
    core, u = out['x'], out['u']
    rope = model.rope(0, 6)

    def phi(state):
        return model.run(model.loop_input(core, state), 4, 7, rope)[0]
    jacobian = torch.autograd.functional.jacobian(phi, u.detach()).reshape(6 * 32, 6 * 32)
    exact = torch.linalg.matrix_norm(jacobian, 2)
    estimate = top_gain(model, core, u, rounds=12, relative_step=1e-3, generator=torch.Generator().manual_seed(0))
    assert estimate.item() == pytest.approx(exact.item(), rel=0.03)
    estimate.sum().backward()
    assert model.loop_gain.grad.abs().sum() > 0
    # One runaway channel dominates the top gain while barely moving the Frobenius average.
    with torch.no_grad():
        model.loop_gain[5] = 3.0
    assert top_gain(model, core, u, rounds=12, generator=torch.Generator().manual_seed(0)).item() > 1.3 * exact.item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
def test_compiled_path_matches_eager_with_gradients():
    model, x = tiny(), ids(2, 64).cuda()
    model.cuda().set_backend('reference')            # FLA's own rounding (5e-4) would mask differences
    results = []
    for compiled in (False, True):
        model.set_compiled(compiled)
        model.zero_grad()
        out = model(x, iters=2)
        model.head(out['hidden']).pow(2).mean().backward()
        results.append((out['hidden'].detach(), model.layers[0].linear_attn.in_proj_qkv.weight.grad.clone()))
    assert (results[0][0] - results[1][0]).abs().max() < 1e-4
    assert torch.allclose(results[0][1], results[1][1], rtol=1e-3, atol=1e-6)


def test_verify_accepts_constant_and_growing_states():
    from src.inference.__main__ import verify_hybrid
    model = tiny()
    with torch.no_grad():
        model.loop_gain.fill_(0.1)
    growing = verify_hybrid(model, ids(1, 12))
    converted = replace_attention(model, {i: delta_init(model, i) for i in attention_layers(model)})
    constant = verify_hybrid(converted, ids(1, 12))
    assert growing['passed'] and not growing['constant_state']
    assert constant['passed'] and constant['constant_state'] and constant['attention_layers'] == 0
