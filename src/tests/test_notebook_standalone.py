"""The uploaded notebook must carry the fixes into an otherwise empty runtime."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


def bootstrap_cells():
    notebook = json.loads((ROOT / 'notebook.ipynb').read_text(encoding='utf-8'))
    return [cell for cell in notebook['cells']
            if 'standalone-bootstrap' in cell.get('metadata', {}).get('tags', [])]


def extract_notebook(destination):
    cells = bootstrap_cells()
    assert cells, 'Notebook must embed and extract its complete fixed source'
    namespace = {'NOTEBOOK_WORKDIR': destination}
    for cell in cells:
        exec(compile(''.join(cell['source']), '<notebook-bootstrap>', 'exec'), namespace)
    return namespace


def test_notebook_embeds_exact_current_sources_and_bootstraps_empty_directory(tmp_path):
    namespace = extract_notebook(tmp_path / 'empty-runtime')
    embedded = namespace['EMBEDDED_FILES']
    required = ['src/data/dataset.py', 'src/training/train.py', 'src/models/training_gla.py',
                'src/training/assessment.py', 'scripts/audit_training.py',
                'scripts/compare_training_backends.py', 'requirements-gpu.txt']
    for relative in required:
        assert relative in embedded
    for relative, content in embedded.items():
        assert content == (ROOT / relative).read_text(encoding='utf-8')
        assert content == (namespace['REPO'] / relative).read_text(encoding='utf-8')
        assert namespace['EMBEDDED_SHA256'][relative] == hashlib.sha256(content.encode()).hexdigest()
    assert not (namespace['REPO'] / '.git').exists()


def test_extracted_notebook_runs_fixed_training_without_repository(tmp_path):
    namespace = extract_notebook(tmp_path / 'isolated-training')
    workdir = namespace['REPO']
    # Exercise the embedded source with a genuine, small GPT-2/EOS pipeline.
    smoke = '''
import torch
from src.data.dataset import prepare_from_records
from src.training.train import main
from src.inference.checkpoints import load_checkpoint
torch.set_num_threads(1)
manifest = prepare_from_records(['A bird flew.', 'A fox ran.'], ['A cat slept.'],
    'data/smoke', train_stories=2, validation_stories=1, train_probe_stories=2,
    smoke_allow_small=True, seq_len=8)
main(['--manifest',str(manifest),'--device','cpu','--backend','reference','--smoke',
    '--d-model','8','--d-ff','16','--num-heads','2','--seq-len','8','--batch-size','2',
    '--max-steps','1','--warmup-steps','1','--eval-interval','1','--checkpoint-interval','1',
    '--checkpoint-dir','checkpoints/smoke','--log-dir','logs/smoke'])
model, settings = load_checkpoint('checkpoints/smoke/best.pt')
assert settings['num_heads'] == 2 and settings['if_k'] == .5
assert torch.load('checkpoints/smoke/best.pt', weights_only=True)['step'] == 1
print('STANDALONE_TRAINING_VERIFIED')
'''
    completed = subprocess.run([sys.executable, '-X', 'utf8', '-c', smoke], cwd=workdir,
                               capture_output=True, text=True, encoding='utf-8', timeout=120)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert 'STANDALONE_TRAINING_VERIFIED' in completed.stdout


def test_notebook_requires_no_external_code_or_old_checkpoint_to_train():
    notebook = json.loads((ROOT / 'notebook.ipynb').read_text(encoding='utf-8'))
    assert notebook['metadata'].get('lolapop', {}).get('self_contained') is True
    code = '\n'.join(''.join(cell['source']) for cell in notebook['cells']
                     if cell['cell_type'] == 'code' and 'standalone-bootstrap' not in cell.get('metadata', {}).get('tags', []))
    assert 'assert OLD_CHECKPOINT.is_file()' not in code
    assert 'git clone' not in code
    assert 'extractall' not in code
