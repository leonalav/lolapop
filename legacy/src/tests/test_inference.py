"""Small CPU correctness tests; real-checkpoint verification is a separate CLI."""
import sys
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.architecture import SpikingGLATransformer
from models.quantized_linear import AdaptiveIFLinear


@pytest.fixture
def model():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    return SpikingGLATransformer(vocab_size=97, d_model=32, d_ff=64, num_heads=4).eval()


def engine(model, **kwargs):
    from inference.engine import InferenceEngine
    return InferenceEngine(model, **kwargs)


@pytest.mark.parametrize('ticks', [1, 4])
def test_prefill_decode_matches_full_sequence(model, ticks):
    ids = torch.randint(0, 97, (2, 19))
    with torch.no_grad():
        expected = model(ids, K=ticks)['logits']
    runner = engine(model, K=ticks, chunk_size=5)
    out = runner.prefill(ids[:, :7])
    actual = [out.logits]
    state = out.state
    for position in range(7, ids.shape[1]):
        out = runner.step(ids[:, position], state)
        state = out.state
        actual.append(out.logits)
    torch.testing.assert_close(torch.stack(actual, dim=1), expected[:, 6:], atol=1e-4, rtol=1e-5)


def test_state_storage_is_constant_and_fp32(model):
    runner = engine(model, K=4, chunk_size=7)
    out = runner.prefill(torch.ones(2, 3, dtype=torch.long))
    before = out.state.nbytes
    assert len(out.state.prelude) == 2 and len(out.state.core) == 4
    assert before == (2 + 3 * 4) * 2 * 4 * 8 * 8 * 4 + 2 * 8
    for _ in range(35):
        out = runner.step(torch.ones(2, dtype=torch.long), out.state)
    assert before == out.state.nbytes
    assert all(t.dtype == torch.float32 for t in out.state.matrices())
    assert out.state.positions.tolist() == [38, 38]


@pytest.mark.parametrize('ticks', [1, 4])
def test_greedy_determinism_across_batches(model, ticks):
    runner = engine(model, K=ticks)
    ids = torch.randint(0, 97, (3, 8))
    batched = runner.generate(ids, max_new_tokens=8, temperature=0)
    assert torch.equal(batched, runner.generate(ids, max_new_tokens=8, temperature=0))
    for row in range(3):
        assert torch.equal(batched[row:row+1], runner.generate(ids[row:row+1], max_new_tokens=8, temperature=0))


@pytest.mark.parametrize('ticks', [1, 4])
def test_causality(model, ticks):
    ids = torch.randint(0, 97, (2, 9))
    changed = ids.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % 97
    runner = engine(model, K=ticks)
    with torch.no_grad():
        a = model(ids, K=ticks)['logits']
        b = model(changed, K=ticks)['logits']
    torch.testing.assert_close(a[:, :5], b[:, :5], atol=1e-5, rtol=0)
    torch.testing.assert_close(runner.prefill(ids[:, :5]).logits, a[:, 4], atol=1e-4, rtol=1e-5)


def test_quantization_is_training_fake_quant(model):
    for layer in model.modules():
        if not isinstance(layer, AdaptiveIFLinear):
            continue
        x = torch.randn(2, 3, layer.in_features)
        threshold = (x.abs().mean(-1, keepdim=True) / layer.k).clamp_min(layer.v_th_min)
        quantized = (x / threshold).round().clamp(-layer.d, layer.d) * threshold
        expected = F.linear(quantized, layer.weight, layer.bias)
        torch.testing.assert_close(layer(x), expected)
        torch.testing.assert_close(layer(x[:, :1]), expected[:, :1])


@pytest.mark.parametrize('kind', ['attention', 'adaptive'])
def test_cpu_projection_is_identical_across_token_batches(kind):
    from models.gla_attention import KeyTiedGLA
    torch.set_num_threads(1)
    torch.manual_seed(19)
    layer = (KeyTiedGLA(128, num_heads=4).q_proj if kind == 'attention'
             else AdaptiveIFLinear(128, 256)).eval()
    x = torch.randn(27, 128)
    with torch.no_grad():
        batched = layer(x)
        alone = torch.cat([layer(token[None]) for token in x])
    # Hard IF rounding makes even sub-micro projection drift observable later.
    assert torch.equal(batched, alone)


def test_prefill_projects_only_last_position(model):
    runner = engine(model, K=4, chunk_size=3)
    seen = []
    hook = model.coda.register_forward_pre_hook(lambda module, args: seen.append(args[0].shape))
    out = runner.prefill(torch.ones(2, 21, dtype=torch.long))
    hook.remove()
    assert out.logits.shape == (2, 97)
    assert seen == [torch.Size([2, 1, 32])]


@pytest.mark.parametrize('signal', ['hidden', 'kl'])
def test_halting_and_inactive_rows_preserve_states(model, signal):
    runner = engine(model, K=4, halt=signal, halt_threshold=1e9)
    out = runner.prefill(torch.ones(2, 4, dtype=torch.long))
    assert out.ticks.tolist() == [2, 2]
    for tick in out.state.core[2:]:
        assert all(torch.count_nonzero(s) == 0 for s in tick)
    snapshot = [s[1].clone() for s in out.state.matrices()]
    out = runner.step(torch.tensor([4, 5]), out.state, active_mask=torch.tensor([True, False]))
    assert out.ticks.tolist() == [2, 0]
    assert out.state.positions.tolist() == [5, 4]
    for s, previous in zip(out.state.matrices(), snapshot):
        assert torch.equal(s[1], previous)


def test_mixed_halting_matches_independent_sequences(model):
    ids = torch.randint(0, 97, (8,))
    runner = engine(model, K=4, halt='hidden', halt_threshold=.01)
    batched = runner.step(ids, runner.new_state(8))
    assert len(batched.ticks.unique()) > 1  # Actually exercise mixed live/halted rows.
    for row in range(8):
        alone = runner.step(ids[row:row+1], runner.new_state(1))
        assert batched.ticks[row] == alone.ticks[0]
        torch.testing.assert_close(batched.logits[row], alone.logits[0], atol=1e-5, rtol=1e-5)
        for batch_state, single_state in zip(batched.state.matrices(), alone.state.matrices()):
            torch.testing.assert_close(batch_state[row], single_state[0], atol=1e-6, rtol=1e-5)
        next_alone = runner.step(torch.tensor([11]), alone.state)
        # Save each independent second-step result for comparison after the batch.
        if row == 0:
            independent = []
        independent.append(next_alone)
    batched = runner.step(torch.full((8,), 11), batched.state)
    for row, alone in enumerate(independent):
        assert batched.ticks[row] == alone.ticks[0]
        torch.testing.assert_close(batched.logits[row], alone.logits[0], atol=1e-5, rtol=1e-5)


def test_halting_prefill_matches_token_policy(model):
    ids = torch.randint(0, 97, (3, 7))
    runner = engine(model, K=4, halt='hidden', halt_threshold=.01)
    prefilled = runner.prefill(ids)
    state = runner.new_state(3)
    for token in ids.unbind(1):
        decoded = runner.step(token, state)
    torch.testing.assert_close(prefilled.logits, decoded.logits)
    for a, b in zip(prefilled.state.matrices(), decoded.state.matrices()):
        torch.testing.assert_close(a, b)


def test_small_kl_threshold_is_batch_independent(model):
    ids = torch.randint(0, 97, (4, 12))
    runner = engine(model, K=4, halt='kl', halt_threshold=1e-6)
    batched_state = runner.new_state(4)
    single_states = [runner.new_state(1) for _ in range(4)]
    for tokens in ids.unbind(1):
        batched = runner.step(tokens, batched_state)
        for row in range(4):
            alone = runner.step(tokens[row:row+1], single_states[row])
            assert batched.ticks[row] == alone.ticks[0]
            torch.testing.assert_close(batched.logits[row], alone.logits[0], atol=1e-5, rtol=1e-5)


def test_sampling_filters_before_normalization():
    from inference.sampling import filter_logits, sample
    logits = torch.tensor([[4., 3., 2., 1.]])
    assert filter_logits(logits, top_k=2).isfinite().sum() == 2
    assert filter_logits(logits, top_p=.7).isfinite().sum() == 2
    assert filter_logits(logits, top_p=.01).isfinite().sum() == 1
    assert torch.equal(sample(logits, temperature=0), torch.tensor([0]))
    assert torch.equal(logits, torch.tensor([[4., 3., 2., 1.]]))
    with pytest.raises(ValueError):
        sample(logits, temperature=-1)


def test_old_generate_uses_prompt_context(model):
    ids = torch.randint(0, 97, (1, 5))
    expected = engine(model, K=4).generate(ids, max_new_tokens=4, temperature=0)
    actual = model.generate(ids, max_new_tokens=4, K_max=4, temperature=0)
    assert torch.equal(actual, expected)


def test_evaluation_shifts_targets_and_separates_padding(model):
    from inference.evaluation import Example, evaluate
    ids = torch.tensor([8, 7, 6, 5, 5, 5])
    valid = torch.tensor([True, True, True, True, False, False])
    runner = engine(model, K=4, chunk_size=2)
    scores = evaluate(runner, [Example(ids, valid)], head_chunk_size=1)
    with torch.no_grad():
        logits = model(ids[:-1][None], K=4)['logits'][0]
        losses = F.cross_entropy(logits, ids[1:], reduction='none')
    assert scores['real']['tokens'] == 3
    assert scores['padding']['tokens'] == 2
    assert scores['real']['cross_entropy'] == pytest.approx(losses[:3].mean().item(), abs=1e-5)
    assert scores['padding']['cross_entropy'] == pytest.approx(losses[3:].mean().item(), abs=1e-5)


def test_evaluation_rejects_no_real_targets(model):
    from inference.evaluation import Example, evaluate
    example = Example(torch.tensor([1, 2, 3]), torch.zeros(3, dtype=torch.bool))
    with pytest.raises(ValueError, match='real targets'):
        evaluate(engine(model), [example])


def test_checkpoint_loading_is_strict_and_preserves_fake_quant(model, tmp_path):
    from inference.checkpoints import load_checkpoint
    path = tmp_path / 'model_1.pt'
    torch.save(model.state_dict(), path)
    loaded, info = load_checkpoint(path, num_heads=4)
    assert info['parameters'] == sum(p.numel() for p in model.parameters())
    assert all(layer.k == .5 for layer in loaded.modules() if isinstance(layer, AdaptiveIFLinear))
    ids = torch.tensor([[3, 4, 5]])
    torch.testing.assert_close(engine(model).prefill(ids).logits, engine(loaded).prefill(ids).logits)
    weights = model.state_dict()
    weights.pop('coda.final_norm.scale')
    torch.save(weights, path)
    with pytest.raises(RuntimeError, match='Missing key'):
        load_checkpoint(path, num_heads=4)


def test_real_checkpoint_rounding_boundary():
    from inference.checkpoints import DEFAULT_CHECKPOINT_DIR, load_checkpoint
    path = DEFAULT_CHECKPOINT_DIR / 'model_900.pt'
    if not path.exists():
        pytest.skip('Optional integration regression needs the supplied model_900.pt')
    torch.set_num_threads(1)
    data = json.loads((Path(__file__).parent / 'fixtures/rounding_boundary_ids.json').read_text())
    ids = torch.tensor([data['input_ids']])
    model, _ = load_checkpoint(path)
    runner = engine(model, K=4)
    with torch.no_grad():
        reference = model(ids, K=4)['logits']
    out = runner.prefill(ids[:, :7])
    logits = [out.logits]
    for token in ids[:, 7:].unbind(1):
        out = runner.step(token, out.state)
        logits.append(out.logits)
    torch.testing.assert_close(torch.stack(logits, 1), reference[:, 6:], atol=1e-4, rtol=1e-5)
