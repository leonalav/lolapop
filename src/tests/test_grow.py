"""Function-preserving depth growth (src.convert.grow) and per-block LR scaling in the trainer."""
from pathlib import Path

import pytest
import torch

from src.convert.grow import ZEROED, grow, max_logit_difference
from src.convert.smollm2 import convert
from src.inference.checkpoints import load_checkpoint, read_checkpoint, save_checkpoint
from src.tests.test_resume_robust import base, with_output  # noqa: F401  (module fixture)
from src.training.distill import build_tiny_donor, run_stage

pytest.importorskip('transformers')


def tiny_donor(layers=10, vocab=300):
    model = build_tiny_donor(vocab, layers=layers)
    keys = ('hidden_size', 'intermediate_size', 'num_attention_heads', 'num_key_value_heads', 'num_hidden_layers',
            'vocab_size', 'rms_norm_eps', 'tie_word_embeddings', 'hidden_act', 'bos_token_id', 'eos_token_id')
    config = {k: getattr(model.config, k) for k in keys}
    config['attention_bias'] = False
    tensors = {k: v.detach().clone() for k, v in model.state_dict().items() if k != 'lm_head.weight'}
    return config, tensors


def trained_state(tmp_path, donor, tensors, layer_map):
    """A converted model with every tensor perturbed (stands in for training), saved and read back."""
    model, report = convert(donor, tensors, layer_map)
    torch.manual_seed(1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))
    path = save_checkpoint(tmp_path / 'trained.pt', model, layer_map=layer_map, conversion=report,
                           trainer={'data': {'cursor': 7, 'epoch': 0, 'seed': 42, 'data_hash': 'abc'}})
    return read_checkpoint(path), path


def test_grown_model_computes_the_same_logits(tmp_path):
    donor, tensors = tiny_donor()
    state, path = trained_state(tmp_path, donor, tensors, {'prelude': [0], 'core': [4, 5], 'coda': [9]})
    grown, layer_map, report = grow(state, donor, tensors, prelude_add=[1, 2], coda_add=[7, 8])
    assert layer_map == {'prelude': [0, 1, 2], 'core': [4, 5], 'coda': [7, 8, 9]}
    assert report['new_blocks'] == ['prelude.1', 'prelude.2', 'coda.0', 'coda.1']
    assert (grown.config.n_prelude, grown.config.n_core, grown.config.n_coda) == (3, 2, 3)
    for block in report['new_blocks']:
        for suffix in ZEROED:
            assert not grown.state_dict()[f'{block}.{suffix}'].any()
    assert grown.state_dict()['prelude.1.mix.q.weight'].abs().sum() > 0          # donor init kept inside
    old, _ = load_checkpoint(path, backend='reference')
    grown.set_backend('reference')
    ids = torch.randint(0, 300, (2, 40), generator=torch.Generator().manual_seed(0))
    assert max_logit_difference(old, grown.eval(), ids, iters=(1, 3, 8)) == 0.0     # bit-identical
    trained = old.state_dict()
    assert torch.equal(grown.state_dict()['coda.2.ffn.down.weight'], trained['coda.0.ffn.down.weight'])
    assert torch.equal(grown.state_dict()['inject_norm.scale'], trained['inject_norm.scale'])


def test_new_blocks_receive_gradients_and_leave_identity(tmp_path):
    donor, tensors = tiny_donor()
    state, _ = trained_state(tmp_path, donor, tensors, {'prelude': [0], 'core': [4, 5], 'coda': [9]})
    grown, _, _ = grow(state, donor, tensors, prelude_add=[1], coda_add=[8])
    grown.set_backend('reference')
    grown.train()
    optimizer = torch.optim.AdamW(grown.parameters(), lr=1e-2)
    ids = torch.randint(0, 300, (2, 24), generator=torch.Generator().manual_seed(1))
    for _ in range(2):
        hidden = grown(ids, n_solve=1, grad_steps=1)['hiddens'][-1]
        loss = torch.nn.functional.cross_entropy(grown.head(hidden[:, :-1]).flatten(0, 1), ids[:, 1:].flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    weights = grown.state_dict()
    for block in ('prelude.1', 'coda.0'):
        assert weights[f'{block}.mix.o.weight'].abs().sum() > 0 and weights[f'{block}.ffn.down.weight'].abs().sum() > 0


def test_growth_rejects_used_layers_and_broken_order(tmp_path):
    donor, tensors = tiny_donor()
    state, _ = trained_state(tmp_path, donor, tensors, {'prelude': [0], 'core': [4, 5], 'coda': [9]})
    with pytest.raises(ValueError, match='already holds'):
        grow(state, donor, tensors, coda_add=[9])
    with pytest.raises(ValueError, match='donor order'):
        grow(state, donor, tensors, prelude_add=[6])
    with pytest.raises(ValueError, match='does not match'):
        grow(state, *tiny_donor(vocab=301), prelude_add=[1])


def test_training_continues_from_a_grown_checkpoint_with_scaled_lr(base, tmp_path):  # noqa: F811
    _, config, teachers = base
    trained = with_output(config, tmp_path / 'trained')
    run_stage(trained, 2, teachers=teachers)
    state = read_checkpoint(Path(trained['run']['output_dir']) / 'stage2' / 'final.pt')
    # The fixture model uses all 6 layers of its tiny donor; relabel its map onto a 10-layer donor
    # (same shapes) so there are unused layers to grow from.
    state['layer_map'] = {'prelude': [0, 1], 'core': [4, 5], 'coda': [8, 9]}
    donor, tensors = tiny_donor()
    grown, layer_map, report = grow(state, donor, tensors, prelude_add=[2], coda_add=[7])
    init = save_checkpoint(tmp_path / 'grown.pt', grown, layer_map=layer_map, growth=report,
                           trainer={'data': state['trainer']['data']})
    settings = dict(lr_scale=[[r'^(prelude\.2|coda\.0)\.', 3.0]])
    run = dict(with_output(config, tmp_path / 'grown_run', **settings), stages={**config['stages'], 2: {'tokens': 384, 'solve_max': 2}})
    trainer, result = run_stage(run, 2, init=str(init), teachers=teachers)
    assert result is not None and trainer.model.config.n_prelude == 3 and trainer.model.config.n_coda == 3
    scales = sorted({g['lr_scale'] for g in trainer.optimizer.param_groups})
    assert scales == [1.0, 3.0]
    names = {id(p): n for n, p in trainer.model.named_parameters()}
    for group in trainer.optimizer.param_groups:
        grown_params = [names[id(p)].startswith(('prelude.2.', 'coda.0.')) for p in group['params']]
        assert all(grown_params) if group['lr_scale'] == 3.0 else not any(grown_params)
    assert trainer.data.cursor > state['trainer']['data']['cursor']          # data position carried over
