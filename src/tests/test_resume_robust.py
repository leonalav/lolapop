"""Robust continued training: rolling checkpoints, validated resume, preemption, NaN rollback,
stage extension and Hub sync (against an in-memory fake Hub; no network)."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest
import torch
import yaml

from src.data.dataset import prepare_stream
from src.inference.checkpoints import read_checkpoint
from src.tests.test_data import CORPUS, make_tokenizer
from src.training.distill import newest_valid_checkpoint, read_pointer, run_stage

pytest.importorskip('transformers')
ROOT = Path(__file__).resolve().parents[2]


def make_config(root, **train):
    tokenizer = make_tokenizer(root / 'tok', vocab_size=300)
    docs = [f'document {i}: ' + ' '.join(CORPUS[(i + j) % len(CORPUS)] for j in range(6)) for i in range(400)]
    manifest = prepare_stream(docs, root / 'data', tokenizer, seq_len=32, train_tokens=None,
                              validation_documents=20, train_probe_documents=20)
    settings = dict(device='cpu', precision='fp32', micro_batch=2, seq_len=32, tokens_per_step=128, kl_chunk=40,
                    eval_interval_steps=1000, eval_sequences=4, log_interval_steps=1, checkpoint_minutes=1e9)
    settings.update(train)
    return {'run': {'output_dir': str(root / 'out')}, 'data': {'manifest': str(manifest)},
            'model': {'init': 'tiny-random'}, 'teacher': {'donor': 'tiny-random', 'logits': 'tiny-random'},
            'train': settings,
            'stages': {1: {'tokens': 256}, 2: {'tokens': 640, 'solve_max': 2}, 3: {'tokens': 256, 'solve_max': 2}}}


@pytest.fixture(scope='module')
def base(tmp_path_factory):
    root = tmp_path_factory.mktemp('robust')
    config = make_config(root)
    teachers = {}
    run_stage(config, 1, teachers=teachers)
    return root, config, teachers


def with_output(config, path, **train):
    stage1 = Path(config['run']['output_dir']) / 'stage1'
    out = Path(path)
    (out / 'stage1').mkdir(parents=True, exist_ok=True)
    for name in ('final.pt', 'latest.json'):
        target = out / 'stage1' / name
        if not target.exists():
            target.write_bytes((stage1 / name).read_bytes())
    return dict(config, run={'output_dir': str(out)}, train=dict(config['train'], **train))


def stage2_files(config):
    return sorted(p.name for p in (Path(config['run']['output_dir']) / 'stage2').glob('*.pt'))


def test_rolling_checkpoints_keep_newest_and_pointer(base, tmp_path):
    _, config, teachers = base
    config = with_output(config, tmp_path / 'roll', checkpoint_steps=1, keep_checkpoints=2)
    trainer, final = run_stage(config, 2, teachers=teachers)
    assert final is not None and trainer.step == 5
    assert stage2_files(config) == ['ckpt_0000004.pt', 'ckpt_0000005.pt', 'final.pt']
    pointer = read_pointer(Path(config['run']['output_dir']) / 'stage2')
    assert pointer == {'file': 'final.pt', 'step': 5, 'tokens': 640, 'final': True}


def test_auto_resume_skips_corrupt_and_nonfinite_checkpoints(base, tmp_path):
    _, config, teachers = base
    config = with_output(config, tmp_path / 'corrupt', checkpoint_steps=1, keep_checkpoints=5)
    trainer, _ = run_stage(config, 2, max_steps=3, teachers=teachers)
    stage_dir = Path(config['run']['output_dir']) / 'stage2'
    (stage_dir / 'ckpt_0000003.pt').write_bytes(b'truncated')               # pointer target: corrupt
    state = read_checkpoint(stage_dir / 'ckpt_0000002.pt')
    state['model']['coda.0.n1.scale'][0] = float('nan')                      # next one: non-finite
    torch.save(state, stage_dir / 'ckpt_0000002.pt')
    data_hash = trainer.data.manifest['data_hash']
    assert newest_valid_checkpoint(stage_dir, 2, data_hash) == stage_dir / 'ckpt_0000001.pt'
    resumed, final = run_stage(config, 2, resume='auto', teachers=teachers)
    assert final is not None and resumed.tokens == 640
    log = [json.loads(l) for l in (Path(config['run']['output_dir']) / 'logs/stage2.jsonl').read_text().splitlines()]
    assert sum(r['event'] == 'invalid_checkpoint' for r in log) == 2
    assert [r['from_step'] for r in log if r['event'] == 'resume'] == [1]
    assert run_stage(config, 2, resume='auto', teachers=teachers) == (None, None)   # finished: no-op


def test_nonfinite_steps_are_skipped_then_rolled_back(base, tmp_path):
    _, config, teachers = base
    config = with_output(config, tmp_path / 'nan', max_bad_steps=2, checkpoint_steps=1)
    trainer, _ = run_stage(config, 2, max_steps=1, teachers=teachers)   # ckpt_0000001.pt exists
    with torch.no_grad():
        trainer.model.core[0].ffn.up.weight.fill_(float('nan'))
    final = trainer.fit()
    assert final is not None and trainer.tokens == 640
    assert trainer.rollbacks == 1 and trainer.skipped_steps == 2
    assert all(torch.isfinite(p).all() for p in trainer.model.parameters())


def test_extend_a_finished_stage_rewarms_and_keeps_old_final(base, tmp_path):
    _, config, teachers = base
    config = with_output(config, tmp_path / 'extend')
    trainer, _ = run_stage(config, 2, teachers=teachers)
    peak = trainer.settings['lr']
    extended, final = run_stage(config, 2, extend=256, teachers=teachers)
    assert final is not None and extended.tokens == 896 and extended.step == 7
    assert extended.segments[-1] == {'start': 640, 'end': 896, 'peak': peak * 0.3, 'warmup_fraction': 0.02,
                                     'extension': True}
    assert {'final.pt', 'final_640.pt'} <= set(stage2_files(config))
    log = [json.loads(l) for l in (Path(config['run']['output_dir']) / 'logs/stage2.jsonl').read_text().splitlines()]
    lrs = [r['lr'] for r in log if r['event'] == 'train' and r['step'] > 5]
    assert max(lrs) <= peak * 0.3 + 1e-12


def test_sigterm_saves_state_and_exits_75_then_resumes(base, tmp_path):
    _, config, _ = base
    config = with_output(config, tmp_path / 'sigterm')
    config['stages'] = {**config['stages'], 2: {'tokens': 128 * 400, 'solve_max': 2}}
    path = tmp_path / 'sigterm.yaml'
    path.write_text(yaml.safe_dump(config))
    env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS='2')
    command = [sys.executable, '-m', 'src.training.distill', '--config', str(path), '--stage', '2']
    process = subprocess.Popen(command, cwd=tmp_path, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True)
    log = Path(config['run']['output_dir']) / 'logs/stage2.jsonl'
    deadline = time.time() + 300
    while time.time() < deadline:
        if log.exists() and sum(json.loads(l)['event'] == 'train' for l in log.read_text().splitlines()) >= 3:
            break
        time.sleep(0.5)
    process.send_signal(signal.SIGTERM)
    output, _ = process.communicate(timeout=300)
    assert process.returncode == 75, output[-2000:]
    pointer = read_pointer(Path(config['run']['output_dir']) / 'stage2')
    assert pointer and pointer['step'] >= 3 and not pointer['final']
    events = [json.loads(l)['event'] for l in log.read_text().splitlines()]
    assert 'preempted' in events
    # Rerun with a short budget: resumes from the saved step instead of restarting.
    config['stages'][2]['tokens'] = (pointer['step'] + 2) * 128
    path.write_text(yaml.safe_dump(config))
    finished = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600)
    assert finished.returncode == 0, finished.stdout[-2000:] + finished.stderr[-2000:]
    resumes = [json.loads(l) for l in log.read_text().splitlines() if json.loads(l)['event'] == 'resume']
    assert resumes[-1]['from_step'] == pointer['step']


class FakeHub:
    """Minimal HfApi stand-in: stores committed files in memory."""

    def __init__(self):
        self.files, self.commits = {}, []

    def whoami(self):
        return {'name': 'tester'}

    def create_repo(self, repo_id, repo_type='model', private=True, exist_ok=True):
        self.repo = (repo_id, private)

    def create_commit(self, repo_id, repo_type, operations, commit_message):
        for op in operations:
            source = op.path_or_fileobj
            self.files[op.path_in_repo] = Path(source).read_bytes() if isinstance(source, str) else bytes(source)
        self.commits.append((commit_message, sorted(op.path_in_repo for op in operations)))


def test_hub_uploads_and_resume_from_hub(base, tmp_path, monkeypatch):
    _, config, teachers = base
    config = with_output(config, tmp_path / 'hub', checkpoint_steps=1, keep_checkpoints=1)
    config['hub'] = {'repo_id': 'someone/lolapop-eq', 'upload_every_minutes': 0, 'retry_seconds': 0}
    fake = FakeHub()
    trainer, _ = run_stage(config, 2, max_steps=3, teachers=teachers, hub_api=fake)
    trainer.hub.wait(60)
    assert fake.repo == ('someone/lolapop-eq', True)
    assert fake.commits[0][1] == ['logs/stage2.jsonl', 'stage2/ckpt_0000001.pt', 'stage2/latest.json']
    assert len(fake.commits) == 3   # one atomic commit per checkpoint (upload_every_minutes = 0)
    assert json.loads(fake.files['stage2/latest.json'])['step'] == 3
    # Lose the local volume, then resume from the Hub copy.
    import huggingface_hub

    def download(repo_id, filename, local_dir=None, **kwargs):
        target = Path(local_dir or tmp_path / 'hfcache') / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(fake.files[filename])
        return str(target)

    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', download)
    for path in (Path(config['run']['output_dir']) / 'stage2').iterdir():
        path.unlink()
    resumed, final = run_stage(config, 2, resume='auto', teachers=teachers, hub_api=fake)
    assert final is not None and resumed.tokens == 640
    resumed.hub.wait(60)
    assert json.loads(fake.files['stage2/latest.json']) | {'uploaded_at': None} == \
        {'file': 'final.pt', 'step': 5, 'tokens': 640, 'final': True, 'uploaded_at': None}
    assert 'stage2/final.pt' in fake.files
