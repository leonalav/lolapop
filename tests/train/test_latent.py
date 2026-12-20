from dataclasses import replace
import json

import pytest

from jepa_interp.data.build import read_split
from jepa_interp.eval import evaluate
from jepa_interp.train import interp, latent

pytestmark = pytest.mark.gpu


def test_latent_smoke_loss_decreases(built, tmp_path):
    """Gate G2's trainer, both latent stages and the evaluation, end to end at smoke size."""
    examples, val = read_split(built.data_dir, 'train'), read_split(built.data_dir, 'val_D1')
    config = replace(built, arm='latent', train=replace(built.train, batch_size=32, epochs=20, max_steps=100, lr=3e-4))
    interp.train(replace(config, train=replace(config.train, max_steps=20)), 'slots', 12, examples, val, tmp_path / 'g2')
    target = {'mode': 'slots', 'layer': 12, 'interpreter': str(tmp_path / 'g2' / 'interpreter.pt')}
    report = latent.train(config, examples, val, tmp_path / 'run', target)
    assert report['val_loss'][8] < 0.7 * report['val_loss_before'][8]
    evaluate.main(['--run', str(tmp_path / 'run'), '--split', 'val_D1', '--k', '1', '16'])
    summary = json.loads((tmp_path / 'run' / 'summary_val_D1_k16.json').read_text())
    assert summary['n'] == 32 and 0 <= summary['latent_nn_em'] <= 100 and summary['mean_gen_tokens'] <= 24
