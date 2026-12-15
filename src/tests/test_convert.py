"""WP3 conversion and WP4 teacher wrapper (CPU, tiny random donors; no network)."""
import json

import pytest
import torch
import torch.nn.functional as F

from src.convert.smollm2 import (calibrate, convert, default_layer_map, expand_kv, load_donor,
                                 validate_donor)

transformers = pytest.importorskip('transformers')


def donor_config(layers=4):
    return dict(hidden_size=64, intermediate_size=96, num_attention_heads=4, num_key_value_heads=2,
                num_hidden_layers=layers, vocab_size=101, rms_norm_eps=1e-5, tie_word_embeddings=True,
                hidden_act='silu', attention_bias=False, bos_token_id=0, eos_token_id=0,
                max_position_embeddings=128, rope_theta=10000.0, model_type='llama',
                architectures=['LlamaForCausalLM'])


def tiny_llama(layers=4, seed=0):
    torch.manual_seed(seed)
    config = transformers.LlamaConfig(**donor_config(layers))
    model = transformers.LlamaForCausalLM(config).float().eval()
    with torch.no_grad():  # non-trivial norm scales so copying them is actually tested
        for name, p in model.named_parameters():
            if p.ndim == 1:
                p.uniform_(0.5, 1.5)
    return model


def donor_tensors(model):
    return {k: v.clone() for k, v in model.state_dict().items() if k != 'lm_head.weight'}


def test_fake_four_layer_donor_maps_every_tensor(tmp_path):
    from safetensors.torch import save_file
    hf = tiny_llama()
    save_file({k: v.contiguous() for k, v in donor_tensors(hf).items()}, str(tmp_path / 'model.safetensors'))
    (tmp_path / 'config.json').write_text(json.dumps(donor_config()))
    config, tensors, provenance = load_donor(local_dir=tmp_path)
    layer_map = {'prelude': [0], 'core': [1, 2], 'coda': [3]}
    model, report = convert(config, tensors, layer_map)
    assert report['dropped_donor_tensors'] == 0 and report['dropped_donor_layers'] == []
    assert report['mapped_tensors'] == len(tensors)
    assert all(any(t in k for t in ('beta', 'decay', 'out_norm', 'inject_norm', 'f_norm'))
               for k in report['new_parameters'])
    torch.testing.assert_close(model.embed.weight, tensors['model.embed_tokens.weight'])
    torch.testing.assert_close(model.core[1].mix.q.weight, tensors['model.layers.2.self_attn.q_proj.weight'])
    torch.testing.assert_close(model.final_norm.scale, tensors['model.norm.weight'])
    assert model.config.norm_eps == 1e-5 and model.config.num_heads == 4


def test_unknown_missing_or_misshaped_tensor_fails():
    hf = tiny_llama()
    tensors = donor_tensors(hf)
    with pytest.raises(ValueError, match='unknown'):
        validate_donor(donor_config(), {**tensors, 'model.extra.weight': torch.zeros(1)})
    missing = dict(tensors); missing.pop('model.layers.1.mlp.up_proj.weight')
    with pytest.raises(ValueError, match='missing'):
        validate_donor(donor_config(), missing)
    bad = dict(tensors); bad['model.layers.0.self_attn.k_proj.weight'] = torch.zeros(64, 64)
    with pytest.raises(ValueError, match='shape'):
        validate_donor(donor_config(), bad)


def test_ffn_and_norm_parity_with_donor_layer():
    hf = tiny_llama()
    model, _ = convert(donor_config(), donor_tensors(hf), {'prelude': [0], 'core': [1, 2], 'coda': [3]})
    h = torch.randn(2, 7, 64)
    for block, layer in ((model.prelude[0], hf.model.layers[0]), (model.core[1], hf.model.layers[2]),
                         (model.coda[0], hf.model.layers[3])):
        with torch.no_grad():
            torch.testing.assert_close(block.ffn(block.n2(h)), layer.mlp(layer.post_attention_layernorm(h)))
            torch.testing.assert_close(block.n1(h), layer.input_layernorm(h))


def test_kv_expansion_matches_hf_repeat_kv():
    from transformers.models.llama.modeling_llama import repeat_kv
    hf = tiny_llama()
    weight = hf.model.layers[0].self_attn.k_proj.weight.detach()
    x = torch.randn(2, 5, 64)
    grouped = (x @ weight.T).view(2, 5, 2, 16).transpose(1, 2)          # [B, kv, T, D]
    reference = repeat_kv(grouped, 2)                                    # [B, H, T, D]
    expanded = (x @ expand_kv(weight, 4, 2).T).view(2, 5, 4, 16).transpose(1, 2)
    torch.testing.assert_close(expanded, reference)


def test_default_layer_map_rules():
    donor = donor_config(layers=30)
    assert default_layer_map(donor, (14, 15)) == {'prelude': [0, 1], 'core': [14, 15], 'coda': [28, 29]}
    with pytest.raises(ValueError):
        default_layer_map(donor, (14, 16))
    with pytest.raises(ValueError):
        default_layer_map(donor, (1, 2))


def test_calibration_puts_streams_at_donor_scale():
    from src.models.teacher import Teacher
    hf = tiny_llama(layers=6)
    layer_map = {'prelude': [0], 'core': [2, 3], 'coda': [5]}
    model, _ = convert(donor_config(6), donor_tensors(hf), layer_map)
    teacher = Teacher(model=hf, dtype=torch.float32)
    batches = [torch.randint(0, 101, (2, 16)) for _ in range(3)]
    stats = calibrate(model, teacher.hidden_states, batches, layer_map)
    assert stats['tokens'] == 96
    hidden = [teacher.hidden_states(b) for b in batches]
    # inject_norm applied to the donor's prelude output reproduces the per-channel RMS entering the core.
    x = torch.cat([model.inject_norm(h[1]).reshape(-1, 64) for h in hidden])
    target = torch.cat([h[2].reshape(-1, 64) for h in hidden])
    torch.testing.assert_close(x.pow(2).mean(0).sqrt(), target.pow(2).mean(0).sqrt(), rtol=1e-4, atol=1e-5)


def test_teacher_hooks_shapes_and_frozen():
    from src.models.teacher import Teacher
    teacher = Teacher(model=tiny_llama(), dtype=torch.float32)
    ids = torch.randint(0, 101, (2, 9))
    targets = teacher.attention_targets(ids, [0, 2])
    assert set(targets) == {0, 2}
    for value in targets.values():
        assert value['h'].shape == value['attn'].shape == (2, 9, 64)
    assert teacher.logits(ids).shape == (2, 9, 101)
    torch.testing.assert_close(teacher.final_hidden(ids) @ teacher.head_weight().T, teacher.logits(ids))
    assert not any(p.requires_grad for p in teacher.parameters())
    teacher.train()
    assert not teacher.model.training
    # The attention output plus the residual is the next residual stream before the MLP.
    layer = teacher.layers[0]
    with torch.no_grad():
        h1 = targets[0]['h'] + targets[0]['attn']
        h1 = h1 + layer.mlp(layer.post_attention_layernorm(h1))
    torch.testing.assert_close(h1, teacher.hidden_states(ids)[1], atol=1e-5, rtol=1e-5)


# --------------------------------------------------------------------------- softmax-attention blocks

def test_attention_blocks_reproduce_donor_layers_exactly():
    """Prelude/coda blocks that keep the donor's softmax attention are exact copies of the donor
    layers: the prelude output equals the donor's residual stream after the same layers."""
    hf = tiny_llama(layers=6, seed=1)
    tensors = donor_tensors(hf)
    layer_map = {'prelude': [0, 1, 2], 'core': [3, 4], 'coda': [5]}
    model, report = convert(donor_config(6), tensors, layer_map, attention_blocks=['prelude', 'coda'])
    assert model.config.rope_theta == 10000.0
    assert not any('prelude' in k or 'coda' in k for k in report['new_parameters'])   # nothing new to learn
    ids = torch.randint(0, 101, (2, 40))
    with torch.no_grad():
        hidden = hf.model(input_ids=ids, output_hidden_states=True).hidden_states
        h = model.embed(ids)
        for block in model.prelude:
            h, _ = block(h)
        torch.testing.assert_close(h, hidden[3], atol=1e-5, rtol=1e-5)
        # the coda block applied to the donor's stream entering layer 5 gives the donor's layer-5 output
        out, _ = model.coda[0](hidden[5])
        reference = hf.model.layers[5](hidden[5], position_embeddings=hf.model.rotary_emb(hidden[5], torch.arange(40)[None]))
        reference = reference[0] if isinstance(reference, tuple) else reference
        torch.testing.assert_close(out, reference, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize('window', [0, 5])
def test_attention_state_continues_exactly_across_chunks_and_steps(window):
    from src.models.equilibrium import EQConfig, EquilibriumLM
    torch.manual_seed(0)
    model = EquilibriumLM(EQConfig(vocab_size=97, d_model=32, num_heads=2, d_ff=48, damping=0.5,
                                   attention_blocks=['prelude', 'core', 'coda.1'], attention_window=window)).eval()
    ids = torch.randint(0, 97, (2, 17))
    with torch.no_grad():
        for iters in (1, 3):
            parallel, _ = model.logits(ids, max_iters=iters, tol=0)
            state = model.init_state(2, iterations=iters)
            out, state, _ = model.prefill(ids[:, :6], state)
            _, state, _ = model.prefill(ids[:, 6:11], state)
            outputs = []
            for t in range(11, 17):
                out, state, _ = model.step(ids[:, t], state)
                outputs.append(out)
            torch.testing.assert_close(torch.stack(outputs, 1), parallel[:, 11:], atol=1e-5, rtol=0)
            cache = state.prelude[0]
            assert cache.position == 17 and cache.k.shape[2] == (window or 17)


def test_attention_block_names_are_validated():
    from src.models.equilibrium import EQConfig
    with pytest.raises(ValueError, match='unknown attention block'):
        EQConfig(attention_blocks=['coda.9'])
    with pytest.raises(ValueError, match='unknown attention block'):
        EQConfig(attention_blocks=['middle'])
    config = EQConfig(n_coda=3, attention_blocks=['prelude', 'coda.2'])
    assert config.is_attention('prelude.1') and config.is_attention('coda.2') and not config.is_attention('coda.0')


def test_full_depth_feedback_conversion_is_the_donor_at_any_iteration_count():
    """core_mode='feedback' with every donor layer and softmax attention starts exactly at the
    donor: W_fb = 0 makes every iterate one plain pass of the core."""
    hf = tiny_llama(layers=6, seed=2)
    layer_map = {'prelude': [0, 1, 2], 'core': [3, 4], 'coda': [5]}
    model, report = convert(donor_config(6), donor_tensors(hf), layer_map,
                            attention_blocks=['prelude', 'core', 'coda'], core_mode='feedback')
    assert 'feedback.weight' in report['new_parameters'] and float(model.feedback.weight.detach().abs().max()) == 0
    ids = torch.randint(0, 101, (2, 24))
    with torch.no_grad():
        donor = hf(input_ids=ids).logits
        for iters in (1, 3, 8):
            logits, info = model.logits(ids, max_iters=iters, tol=0)
            torch.testing.assert_close(logits, donor, atol=1e-4, rtol=1e-4)
        # token-by-token decoding gives the donor's logits too, in both decoding modes
        for state in (model.init_state(2), model.init_state(2, iterations=3)):
            outputs = []
            for t in range(ids.shape[1]):
                out, state, _ = model.step(ids[:, t], state, None if state.iterations else 3, 0)
                outputs.append(out)
            torch.testing.assert_close(torch.stack(outputs, 1), donor, atol=1e-4, rtol=1e-4)
        assert info['residual_trace'][-1] == 0.0          # already at the fixed point
    # a nonzero feedback changes the function and is still decoded exactly
    with torch.no_grad():
        model.feedback.weight.normal_(std=0.05)
        parallel, _ = model.logits(ids, max_iters=3, tol=0)
        state, outputs = model.init_state(2, iterations=3), []
        for t in range(ids.shape[1]):
            out, state, _ = model.step(ids[:, t], state)
            outputs.append(out)
        assert float((parallel - donor).abs().max()) > 1e-3
        torch.testing.assert_close(torch.stack(outputs, 1), parallel, atol=1e-4, rtol=1e-4)
