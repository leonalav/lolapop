"""End-to-end CLI smoke: stages 1 -> 2 -> 3 as separate processes, then `infer.py verify`.

Each stage is a fresh `python -m src.training.distill` process, so it can only use what the
previous stage wrote to disk (checkpoint, data cursor, layer map).
"""
from pathlib import Path
import json
import os
import subprocess
import sys

import pytest
import yaml

from src.data.dataset import prepare_stream
from src.tests.test_data import CORPUS, make_tokenizer

ROOT = Path(__file__).resolve().parents[2]


def run(args, cwd):
    env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS='2')
    completed = subprocess.run([sys.executable, '-X', 'utf8', *args], cwd=cwd, env=env, capture_output=True,
                               text=True, encoding='utf-8', timeout=600)
    assert completed.returncode == 0, completed.stdout[-3000:] + completed.stderr[-3000:]
    return completed.stdout


def test_cli_runs_all_three_stages_from_disk(tmp_path):
    pytest.importorskip('transformers')
    tokenizer = make_tokenizer(tmp_path / 'tok', vocab_size=300)
    docs = [f'doc {i}: ' + ' '.join(CORPUS[(i + j) % 5] for j in range(6)) for i in range(300)]
    manifest = prepare_stream(docs, tmp_path / 'data', tokenizer, seq_len=32, train_tokens=None,
                              validation_documents=10, train_probe_documents=10)
    config = yaml.safe_load((ROOT / 'configs/smoke_cpu.yaml').read_text())
    config['data']['manifest'] = str(manifest)
    config['run']['output_dir'] = str(tmp_path / 'out')
    config['train'].update(seq_len=32, tokens_per_step=128, kl_chunk=64)
    config['stages'] = {1: {'tokens': 256}, 2: {'tokens': 256, 'solve_max': 2}, 3: {'tokens': 384, 'solve_max': 2}}
    path = tmp_path / 'smoke.yaml'
    path.write_text(yaml.safe_dump(config))
    for stage in ('1', '2', '3'):
        run(['-m', 'src.training.distill', '--config', str(path), '--stage', stage], tmp_path)
        assert (tmp_path / 'out' / f'stage{stage}' / 'final.pt').exists()
    # A rerun of a finished stage is a no-op (resumable pipeline).
    assert 'already complete' in run(['-m', 'src.training.distill', '--config', str(path), '--stage', '3'], tmp_path)
    out = run([str(ROOT / 'infer.py'), 'verify', '--checkpoint', str(tmp_path / 'out/stage3/final.pt'),
               '--tokens', '6', '--output', str(tmp_path / 'verify.json')], tmp_path)
    record = json.loads((tmp_path / 'verify.json').read_text())
    assert record['verification']['state_size_passed']
    assert record['config']['vocab_size'] == 300 and out
