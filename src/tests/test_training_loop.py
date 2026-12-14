"""Trainer correctness on tiny CPU networks and uneven packed targets."""

import importlib
import json
import math
from dataclasses import replace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def api():
    return importlib.import_module('src.training.train')


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = nn.Embedding(3, 3)
        with torch.no_grad():
            self.embeddings.weight.copy_(torch.eye(3))

    def forward(self, input_ids, K=1, return_hidden=False, **kwargs):
        h = self.embeddings(input_ids) * K
        if return_hidden:
            return {'hidden': h}
        return {'logits': h @ self.embeddings.weight.T}


def loader(batch_size=2, shuffle=False):
    return DataLoader(TensorDataset(
        torch.tensor([[0, 1], [1, 2], [2, 0]]),
        torch.tensor([[0, 1], [2, -100], [0, -100]]),
    ), batch_size=batch_size, shuffle=shuffle)


def config(**kwargs):
    return api().TrainConfig(d_model=3, d_ff=6, num_heads=1, vocab_size=3,
                             seq_len=2, batch_size=2, max_steps=4, warmup_steps=2,
                             device='cpu', backend='reference', data_hash='fixture',
                             eval_interval=2, checkpoint_interval=2, **kwargs)


def trainer(tmp_path, cfg=None, model=None):
    return api().Trainer(model or TinyLM(), loader(), loader(), loader(),
                         cfg or config(), checkpoint_dir=tmp_path,
                         log_dir=tmp_path)


def test_evaluation_weights_tokens_and_scores_eos_like_any_target(tmp_path):
    tr = trainer(tmp_path)
    metrics = tr.evaluate(loader(), K=1)
    # Two targets match, two do not. Tail -100 is the sole ignored label.
    expected = math.log(math.e + 2) - 0.5
    assert metrics['tokens'] == 4
    assert metrics['ce'] == pytest.approx(expected, abs=1e-6)
    assert tr.model.training
    assert tr.evaluate(loader(1), K=1)['ce'] == pytest.approx(expected, abs=1e-6)


def test_lr_warmup_and_cosine_use_configured_horizon():
    factor = api().learning_rate_factor
    assert [factor(i, 4, 2) for i in (0, 1, 2, 3, 4)] == pytest.approx([.5, 1, 1, .5, 0])
    assert factor(10, 10, 0) == 0


def test_warmup_updates_weights_and_fit_stops_exactly_at_max_steps(tmp_path):
    tr = trainer(tmp_path)
    before = tr.model.embeddings.weight.detach().clone()
    tr.fit(until_step=1)
    assert tr.global_step == 1
    assert not torch.equal(before, tr.model.embeddings.weight)
    tr.fit()
    assert tr.global_step == 4
    assert tr.batch_in_epoch == 2  # Last, smaller batch is not dropped.
    assert (tmp_path / 'checkpoint_step_2.pt').exists()
    assert (tmp_path / 'checkpoint_final.pt').exists()
    assert (tmp_path / 'best_k1.pt').exists()
    assert (tmp_path / 'best_k4.pt').exists()
    checkpoint = torch.load(tmp_path / 'best.pt', weights_only=False)
    assert checkpoint['selected_K'] in (1, 4)
    assert checkpoint['config']['num_heads'] == 1
    assert checkpoint['config']['if_k'] == .5
    assert checkpoint['config']['data_hash'] == 'fixture'
    logs = [json.loads(line) for line in (tmp_path / 'metrics.jsonl').read_text().splitlines()]
    evaluations = [row for row in logs if row['event'] == 'validation']
    assert {row['K'] for row in evaluations} == {1, 4}
    assert all(row['gap'] == pytest.approx(0) for row in evaluations)


@pytest.mark.parametrize('shuffle', [False, True])
def test_resume_restores_exact_next_batch_optimizer_and_rng(tmp_path, shuffle):
    first = trainer(tmp_path / 'first', config(depth_mode='random'))
    first.train_loader = loader(shuffle=shuffle)
    first.fit(until_step=1)
    path = first.save_checkpoint('interrupted.pt')
    first.fit()
    expected = first.model.embeddings.weight.detach().clone()
    resumed = trainer(tmp_path / 'resumed', config(depth_mode='random'))
    resumed.train_loader = loader(shuffle=shuffle)
    resumed.load_checkpoint(path)
    assert resumed.global_step == 1
    resumed.fit()
    torch.testing.assert_close(resumed.model.embeddings.weight, expected, rtol=0, atol=0)
    for changed in ({'data_hash': 'different'}, {'max_steps': 5}, {'seq_len': 3}, {'lr': .02}):
        invalid = trainer(tmp_path / 'invalid', replace(config(depth_mode='random'), **changed))
        with pytest.raises(ValueError, match='resume|provenance|config'):
            invalid.load_checkpoint(path)


def test_tiled_head_loss_matches_dense_parameter_gradients(tmp_path):
    dense = trainer(tmp_path / 'dense', config(head_chunk_size=0))
    tiled = trainer(tmp_path / 'tiled', config(head_chunk_size=1))
    x, y = next(iter(loader()))
    dense_loss, dense_tokens = dense.loss_sum(x, y, K=4)
    tiled_loss, tiled_tokens = tiled.loss_sum(x, y, K=4)
    dense_loss.backward()
    tiled_loss.backward()
    assert dense_tokens == tiled_tokens == 3
    torch.testing.assert_close(tiled_loss, dense_loss)
    torch.testing.assert_close(tiled.model.embeddings.weight.grad, dense.model.embeddings.weight.grad)


def test_gradient_accumulation_normalizes_all_real_tokens(tmp_path):
    single = trainer(tmp_path / 'single', replace(config(depth_mode='fixed'), batch_size=3), TinyLM())
    single.train_loader = loader(3)
    accumulated = trainer(tmp_path / 'accumulated', config(depth_mode='fixed', gradient_accumulation=2), TinyLM())
    single.fit(until_step=1)
    accumulated.fit(until_step=1)
    torch.testing.assert_close(single.model.embeddings.weight, accumulated.model.embeddings.weight)


def test_config_rejects_silent_gpu_reference_and_invalid_depth():
    with pytest.raises(ValueError, match='FLA|fla|CUDA'):
        replace(config(), device='cuda', backend='reference')
    with pytest.raises(ValueError, match='K|depth'):
        replace(config(), fixed_K=8)


def test_only_cuda_bf16_mixed_precision_is_accepted():
    # bf16 keeps IF spike decisions in fp32 (see AdaptiveIFLinear._forward_folded).
    assert replace(config(), device='cuda', backend='fla', precision='bf16').precision == 'bf16'
    with pytest.raises(ValueError, match='fp16'):
        replace(config(), device='cuda', backend='fla', precision='fp16')
    with pytest.raises(ValueError, match='bf16|reference'):
        replace(config(), device='cpu', backend='reference', precision='bf16')


def test_manifest_rejects_stale_provenance_and_changed_binary(tmp_path):
    import hashlib
    payload = b'\x01\x00\x02\x00'
    (tmp_path / 'tokens.bin').write_bytes(payload)
    split = {'bin': 'tokens.bin', 'tokens': 2, 'stories': 1,
             'sha256': hashlib.sha256(payload).hexdigest()}
    manifest = {'seed': 42, 'source': 'fixture',
                'splits': {name: split for name in ('train', 'validation', 'train_probe')}}
    manifest['data_hash'] = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(manifest))
    assert api().load_manifest(path)['data_hash'] == manifest['data_hash']
    manifest['source'] = 'different'
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='provenance|hash'):
        api().load_manifest(path)
    manifest['source'] = 'fixture'
    path.write_text(json.dumps(manifest))
    (tmp_path / 'tokens.bin').write_bytes(b'\x01\x00\x03\x00')
    with pytest.raises(ValueError, match='checksum'):
        api().load_manifest(path)


def test_checkpoint_loads_with_strict_inference_loader(tmp_path):
    from src.models.architecture import SpikingGLATransformer
    from src.inference.checkpoints import load_checkpoint
    model = SpikingGLATransformer(vocab_size=3, d_model=3, d_ff=6, num_heads=1)
    tr = trainer(tmp_path, config(if_k=.7), model)
    path = tr.save_checkpoint()
    torch.load(path, weights_only=True)
    loaded, metadata = load_checkpoint(path)
    assert metadata['num_heads'] == 1
    assert metadata['if_k'] == .7
    for module in tr.model.modules():
        if type(module).__name__ == 'AdaptiveIFLinear':
            assert module.k == .7
    for name, value in tr.model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], value)


def test_cpu_cli_requires_explicit_small_smoke(capsys):
    with pytest.raises(SystemExit) as exit_info:
        api().main(['--device', 'cpu', '--backend', 'reference', '--smoke'])
    assert exit_info.value.code == 2
    assert 'small' in capsys.readouterr().err


def test_manifest_binds_audit_jsonl_to_the_training_corpus(tmp_path):
    from src.data.dataset import prepare_from_records
    path = prepare_from_records(['a story', 'another story'], ['held out', 'validation'], tmp_path,
                                train_stories=2, validation_stories=2, train_probe_stories=2,
                                smoke_allow_small=True)
    manifest = api().load_manifest(path)
    assert manifest['splits']['validation']['jsonl_sha256']
    (tmp_path / 'validation.jsonl').write_text((tmp_path / 'train_probe.jsonl').read_text())
    with pytest.raises(ValueError, match='checksum|JSONL'):
        api().load_manifest(path)


def test_resume_per_depth_best_preserves_overall_selection(tmp_path):
    tr = trainer(tmp_path / 'first')
    tr.fit()
    assert tr.selected_K == 1
    restored = trainer(tmp_path / 'restored')
    restored.load_checkpoint(tmp_path / 'first' / 'best_k4.pt')
    assert restored.selected_K == 1
