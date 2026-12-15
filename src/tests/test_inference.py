"""WP7: engine, CLI generate/verify on a CPU checkpoint, legacy checkpoints refused."""
import json

import pytest
import torch

from src.inference.__main__ import main as cli
from src.inference.checkpoints import LegacyCheckpointError, load_checkpoint, save_checkpoint
from src.inference.engine import InferenceEngine
from src.models.equilibrium import EQConfig, EquilibriumLM


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(0)
    model = EquilibriumLM(EQConfig(vocab_size=97, d_model=32, num_heads=2, d_ff=48, damping=0.5, eos_id=3))
    model.spike_schedule(['coda'])
    return save_checkpoint(tmp_path / 'smoke.pt', model, spikes=['coda.0', 'coda.1'])


def test_round_trip_keeps_weights_config_and_spikes(checkpoint):
    model, state = load_checkpoint(checkpoint)
    assert model.config.eos_id == 3 and state['format'] == 'lolapop-eq-v1'
    assert model.coda[0].ffn.gate.quantize and not model.core[0].ffn.gate.quantize


def test_engine_matches_parallel_greedy_and_stops_at_eos(checkpoint):
    model, _ = load_checkpoint(checkpoint)
    engine = InferenceEngine(model, max_iters=200, tol=1e-7, chunk_size=3)
    prompt = torch.tensor([[5, 6, 7, 8, 9]])
    out, stats = engine.generate(prompt, max_new_tokens=6, temperature=0)
    for t in range(prompt.shape[1], out.shape[1]):  # each greedy token is the parallel argmax
        logits, _ = model.logits(out[:, :t], max_iters=200, tol=1e-7)
        assert int(logits[0, -1].argmax()) == int(out[0, t])
    assert stats.state_bytes == model.init_state(1).nbytes and len(stats.prefill_iterations) == 2
    eos = int(out[0, prompt.shape[1]])
    stopped, _ = InferenceEngine(model, 200, 1e-7).generate(prompt, max_new_tokens=6, eos_token_id=eos)
    assert stopped.shape[1] == prompt.shape[1] + 1


def test_multiple_trajectories_keep_lowest_residual(checkpoint):
    model, _ = load_checkpoint(checkpoint)
    with pytest.raises(ValueError):
        InferenceEngine(model, trajectories=3)
    engine = InferenceEngine(model, max_iters=5, tol=0, trajectories=3, spike_noise=0.5)
    _, state = engine.prefill(torch.tensor([[1, 2, 3]]))
    _, _, info = engine.step(torch.tensor([4]), state, torch.Generator().manual_seed(0))
    single = model.step(torch.tensor([4]), state, 5, 0)[2]
    assert float(info['residual'].max()) <= float(single['residual'].max()) + 1e-12


def test_cli_generate_and_verify(checkpoint, tmp_path, capsys):
    record = cli(['generate', '--checkpoint', str(checkpoint), '--prompt-ids', '5,6,7', '--max-new-tokens', '4',
                  '--max-iters', '50', '--tol', '1e-6', '--output', str(tmp_path / 'g.json')])
    assert len(record['token_ids']) == 4 and len(record['iterations']) == 3
    assert json.loads((tmp_path / 'g.json').read_text())['state_bytes'] == record['state_bytes']
    result = cli(['verify', '--checkpoint', str(checkpoint), '--tokens', '10'])
    assert result['verification']['passed'], result['verification']


@pytest.mark.parametrize('iters', [1, 2, 3, 8])
def test_exact_decoding_matches_fixed_count_parallel_solve(checkpoint, iters):
    model, _ = load_checkpoint(checkpoint)
    ids = torch.tensor([[5, 6, 7, 8, 9, 10, 11, 12, 13]])
    parallel, _ = model.logits(ids, max_iters=iters, tol=0)
    state, outputs = model.init_state(1, iterations=iters), []
    for t in range(ids.shape[1]):
        out, state, info = model.step(ids[:, t], state)
        assert info['iterations'] == iters      # no halting in exact mode
        outputs.append(out)
    torch.testing.assert_close(torch.stack(outputs, 1), parallel, atol=1e-4, rtol=0)
    # chunked prefill continues exactly too
    _, state, _ = model.prefill(ids[:, :4], model.init_state(1, iterations=iters))
    out, state, _ = model.prefill(ids[:, 4:7], state)
    rest = [out]
    for t in range(7, ids.shape[1]):
        out, state, _ = model.step(ids[:, t], state)
        rest.append(out)
    torch.testing.assert_close(torch.stack(rest, 1), parallel[:, 6:], atol=1e-4, rtol=0)
    assert state.iterations == iters and state.position == ids.shape[1]
    one = model.init_state(1)
    core = sum(t.numel() * t.element_size() for slot in one.core for t in slot)
    assert state.nbytes == one.nbytes + (iters - 1) * core


def test_exact_state_rejects_other_iteration_counts(checkpoint):
    model, _ = load_checkpoint(checkpoint)
    state = model.init_state(1, iterations=3)
    with pytest.raises(ValueError, match='built for 3 iterations'):
        model.step(torch.tensor([4]), state, max_iters=5)
    with pytest.raises(ValueError):
        model.init_state(1, iterations=0)


def test_engine_exact_greedy_matches_parallel(checkpoint):
    model, _ = load_checkpoint(checkpoint)
    engine = InferenceEngine(model, max_iters=3, chunk_size=2, exact=True)
    prompt = torch.tensor([[5, 6, 7, 8, 9]])
    out, stats = engine.generate(prompt, max_new_tokens=5, temperature=0)
    for t in range(prompt.shape[1], out.shape[1]):
        logits, _ = model.logits(out[:, :t], max_iters=3, tol=0)
        assert int(logits[0, -1].argmax()) == int(out[0, t])
    assert set(stats.iterations) == {3}


def test_cli_generate_exact_and_verify_reports_exact(checkpoint):
    record = cli(['generate', '--checkpoint', str(checkpoint), '--prompt-ids', '5,6,7', '--max-new-tokens', '4',
                  '--exact', '--temperature', '0.8', '--top-k', '20'])
    assert record['exact'] and record['max_iters'] == 8 and set(record['iterations']) == {8}
    result = cli(['verify', '--checkpoint', str(checkpoint), '--tokens', '10', '--exact-iters', '3'])
    assert result['exact_decoding']['passed'] and result['exact_decoding']['iterations'] == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA only')
def test_cli_samples_on_cuda(checkpoint):
    """Regression: sampling on CUDA used to get a CPU generator and crash."""
    record = cli(['generate', '--checkpoint', str(checkpoint), '--device', 'cuda', '--prompt-ids', '5,6,7',
                  '--max-new-tokens', '3', '--temperature', '0.8', '--exact', '--max-iters', '2'])
    assert len(record['token_ids']) == 3


def test_verify_fails_loudly_on_legacy_checkpoint(tmp_path):
    legacy = tmp_path / 'model_900.pt'
    torch.save({'model_state_dict': {'embeddings.weight': torch.zeros(4, 2),
                                     'core_layers.0.ffn.up.weight': torch.zeros(2, 2)}}, legacy)
    with pytest.raises(LegacyCheckpointError, match='legacy v0'):
        cli(['verify', '--checkpoint', str(legacy)])
    torch.save({'something': torch.zeros(1)}, tmp_path / 'other.pt')
    with pytest.raises(ValueError, match='not a lolapop-eq-v1'):
        load_checkpoint(tmp_path / 'other.pt')
