"""Build the standalone GPU notebook from the canonical, tested source files.

The notebook contains readable source cells and verifies their hashes before
writing them into a fresh runtime. This avoids a second divergent trainer.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def markdown(text):
    return dict(cell_type='markdown', metadata={}, source=text.splitlines(keepends=True))


def code(text, bootstrap=False):
    return dict(cell_type='code', execution_count=None,
                metadata={'tags': ['standalone-bootstrap']} if bootstrap else {},
                outputs=[], source=text.splitlines(keepends=True))


def literal(text):
    # Readable multiline source, without changing its escapes or quantization code.
    for quote in ("'''", '"""'):
        if quote not in text and not text.endswith('\\'):
            return 'r' + quote + text + quote
    return repr(text)


def main():
    sources = sorted(p for p in (ROOT / 'src').rglob('*.py')
                     if '__pycache__' not in p.parts and p.name != 'test_notebook_standalone.py')
    sources += sorted((ROOT / 'src/tests/fixtures').glob('*.json'))
    sources += [ROOT / 'scripts/compare_training_backends.py', ROOT / 'scripts/audit_training.py',
                ROOT / 'requirements-gpu.txt']
    embedded = {p.relative_to(ROOT).as_posix(): p.read_text(encoding='utf-8') for p in sources}
    cells = [markdown('''# Lolapop — standalone training notebook

**Upload this `.ipynb` alone, select a Linux CUDA GPU runtime, and Run all.**
All fixed model, data, training, validation and audit code is embedded below as
readable source. No Git clone, separate Python files, or ZIP bundle is required.
Setup writes the embedded code into the runtime and checks its hashes. It then
installs dependencies and downloads/prepares TinyStories automatically.

Defaults: 100,000 unique training stories, 2,000 fixed validation stories,
EOS separators and real EOS targets, token-weighted K1/K4 validation every 100
updates, checkpoints every 50, best-by-validation saves, full checkpoint provenance,
and FLA chunked CUDA training. Warmup backpropagates. No INT8 path is introduced.

The default model has 46,144,000 parameters. GPU parity and generalization are
measured by this notebook, not assumed. Source and data require disk space;
dependencies and the initial dataset download require internet access.
'''), code('''# Configuration: edit here, then Run all.
from pathlib import Path
import os, sys, json, hashlib, subprocess

# Optional: set NOTEBOOK_WORKDIR to a persistent mounted-drive directory.
if 'NOTEBOOK_WORKDIR' not in globals():
    NOTEBOOK_WORKDIR = (Path('/content/lolapop') if Path('/content').is_dir()
                        else Path.cwd() / 'lolapop_training_runtime')
REPO = Path(NOTEBOOK_WORKDIR).expanduser().resolve()
TRAIN_STORIES = 100_000  # None prepares the full training split
VALIDATION_STORIES = 2_000
TRAIN_PROBE_STORIES = 2_000
SEED = 42
SEQ_LEN = 512
BATCH_SIZE = 8
GRAD_ACCUM = 1
MAX_STEPS = 10_000
WARMUP_STEPS = 100
EVAL_INTERVAL = 100
SAVE_INTERVAL = 50
HEAD_CHUNK_SIZE = 256
D_MODEL, D_FF, NUM_HEADS, IF_K = 512, 1408, 8, 0.5
LEARNING_RATE, WEIGHT_DECAY = 0.001, 0.1
DEPTH_MODE, FIXED_K = 'random', 4
RUN_NAME = 'tinystories_100k'
RESUME = False  # True resumes this run's checkpoint_latest.pt, exact config required.
OLD_CHECKPOINT = None  # Optional path to model_900.pt for the historical comparison.
PARITY_STORIES, AUDIT_STORIES = 500, 500
AUDIT_TOKEN_CAP = 512
EMBEDDED_FILES = {}
''', bootstrap=True), markdown('''## Embedded fixes

These cells hold the exact canonical source used by the local tests. Run them
in order; they collect source text without starting training. Setup verifies and
writes the files afterward. Expand a source cell to inspect any implementation.
''')]
    for relative, content in embedded.items():
        cells.append(code(f'# Embedded source: {relative}\nEMBEDDED_FILES[{relative!r}] = {literal(content)}\n', bootstrap=True))
    hashes = {name: hashlib.sha256(value.encode()).hexdigest() for name, value in embedded.items()}
    publish = '''# Materialize only the code embedded in this notebook; preserve data/checkpoints.
EMBEDDED_SHA256 = HASH_LITERAL
REPO.mkdir(parents=True, exist_ok=True)
for relative, source in EMBEDDED_FILES.items():
    target = (REPO / relative).resolve()
    assert REPO in target.parents, f'Invalid embedded path: {relative}'
    assert hashlib.sha256(source.encode()).hexdigest() == EMBEDDED_SHA256[relative], relative
    if relative.endswith('.py'):
        compile(source, relative, 'exec')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding='utf-8', newline='\\n')
(REPO / 'embedded_sources.json').write_text(json.dumps(EMBEDDED_SHA256, indent=2) + '\\n')
os.chdir(REPO)
if str(REPO) in sys.path:
    sys.path.remove(str(REPO))
sys.path.insert(0, str(REPO))
print(f'Loaded and verified {len(EMBEDDED_FILES)} embedded files into {REPO}')
'''.replace('HASH_LITERAL', repr(hashes))
    cells += [code(publish, bootstrap=True), markdown('''## Install dependencies and verify the CUDA kernel

Use a Linux CUDA runtime with PyTorch >=2.7, such as Colab A100. The notebook
checks CUDA before installing GPU dependencies. FLA uses `logsigmoid(-k)`,
query scale 1.0 and fp32 recurrent state. Mixed precision remains disabled until
separately verified. The CUDA test exercises outputs, final state and gradients.
'''), code('''import torch
assert torch.cuda.is_available(), 'Select a CUDA GPU runtime, then rerun from the top.'
assert sys.platform.startswith('linux'), 'Use a Linux CUDA runtime for FLA/Triton.'
assert tuple(map(int, torch.__version__.split('+')[0].split('.')[:2])) >= (2, 7)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', str(REPO / 'requirements-gpu.txt')], check=True)
from src.models.training_gla import backend_environment, configure_fp32_cuda
configure_fp32_cuda()
print(json.dumps(backend_environment(), indent=2))
subprocess.run([sys.executable, '-m', 'pytest', 'src/tests/test_training_gla.py', '-q'], cwd=REPO, check=True)
'''), markdown('''## Prepare the packed corpus automatically

Reads the official `text` column at an immutable revision. Complete stories get
EOS separators/targets; only missing tail labels are -100. The seeded validation
split and training probe have binary and JSONL checksums. All official validation
texts are excluded from training. Existing data is reused only after verification.
'''), code('''from src.data.dataset import prepare_tinystories
from src.training.train import load_manifest
DATA = REPO / 'data/tinystories'
MANIFEST = DATA / 'manifest.json'
if not MANIFEST.exists():
    MANIFEST = prepare_tinystories(DATA, seq_len=SEQ_LEN, train_stories=TRAIN_STORIES,
        validation_stories=VALIDATION_STORIES, train_probe_stories=TRAIN_PROBE_STORIES, seed=SEED)
manifest = load_manifest(MANIFEST)
assert manifest['splits']['train']['stories'] >= 100_000
assert TRAIN_STORIES is None or manifest['splits']['train']['stories'] == TRAIN_STORIES
assert manifest['splits']['validation']['stories'] == VALIDATION_STORIES
assert manifest['splits']['train_probe']['stories'] == TRAIN_PROBE_STORIES
assert manifest['seed'] == SEED and not manifest['smoke_allow_small']
print(json.dumps(manifest, indent=2))
'''), markdown('''## Numerical parity before training

At K1/K4, compare ordinary CUDA model CE against CPU scan CE (<=0.05 nats), then
FLA against CPU (<=0.02). The same fixed documents and EOS targets are used.
The CPU part of this 500-story check can take several minutes.

If `model_900.pt` is supplied, its historical comparison runs too. If it is absent,
that historical check is explicitly recorded as unavailable and **does not prevent
fresh training**. A newly initialized model still runs the mandatory numerical
preflight. This does not claim historical checkpoint parity or generalization.
'''), code('''from src.models.architecture import SpikingGLATransformer
from src.models.quantized_linear import AdaptiveIFLinear
PREFLIGHT = REPO / 'checkpoints/kernel_preflight.pt'
PREFLIGHT.parent.mkdir(parents=True, exist_ok=True)
torch.manual_seed(SEED)
preflight_model = SpikingGLATransformer(d_model=D_MODEL, d_ff=D_FF, num_heads=NUM_HEADS)
for module in preflight_model.modules():
    if isinstance(module, AdaptiveIFLinear):
        module.k = IF_K
torch.save({'model': preflight_model.state_dict(), 'config': {
    'num_heads': NUM_HEADS, 'if_k': IF_K, 'seed': SEED, 'data_hash': manifest['data_hash'],
    'purpose': 'initialized-model numerical preflight; not a trained checkpoint'}}, PREFLIGHT)
del preflight_model
def run_parity(checkpoint, report):
    subprocess.run([sys.executable, 'scripts/compare_training_backends.py',
        '--checkpoint', str(checkpoint), '--data', str(DATA / 'validation.jsonl'),
        '--stories', str(PARITY_STORIES), '--max-tokens', str(AUDIT_TOKEN_CAP),
        '--output', str(report)], cwd=REPO, check=True)
    result = json.loads(report.read_text())
    assert result['status'] == 'measured' and result['passed']
    return result
parity = run_parity(PREFLIGHT, REPO / 'reports/kernel_preflight.json')
historical_path = Path(OLD_CHECKPOINT).expanduser() if OLD_CHECKPOINT else REPO / 'src/models/lolapop_checkpoints/model_900.pt'
if historical_path.is_file():
    historical_parity = run_parity(historical_path, REPO / 'reports/checkpoint900_parity.json')
else:
    historical_parity = {'status': 'unavailable', 'passed': False,
        'reason': 'Optional model_900.pt was not supplied; historical parity is unmeasured.'}
    (REPO / 'reports/checkpoint900_parity.json').write_text(json.dumps(historical_parity, indent=2))
    print(historical_parity['reason'])
'''), markdown('''## Train with all fixes

This uses the embedded canonical trainer: no duplicate training implementation.
Warmup updates weights. Validation is token weighted at fixed K1/K4 every 100
updates, with a fixed training-probe gap; periodic saves occur every 50 updates
and best files track validation CE. Configuration, seed, data hash and exact resume
state are saved. Head loss is tiled/checkpointed to avoid retaining B*T*V logits.
CUDA requires FLA; missing kernels cannot silently fall back to a Python loop.

For exact resume, set `RESUME=True` in the first cell and retain the same config.
To save across runtime resets, put NOTEBOOK_WORKDIR on your mounted persistent
drive. This notebook does not claim a target GPU throughput in advance.
'''), code('''RUN = REPO / 'checkpoints' / RUN_NAME
LOG = REPO / 'logs' / RUN_NAME
command = [sys.executable, '-m', 'src.training.train', '--manifest', str(MANIFEST),
    '--device', 'cuda', '--backend', 'fla', '--precision', 'fp32',
    '--d-model', str(D_MODEL), '--d-ff', str(D_FF), '--num-heads', str(NUM_HEADS),
    '--if-k', str(IF_K), '--seq-len', str(SEQ_LEN), '--batch-size', str(BATCH_SIZE),
    '--gradient-accumulation', str(GRAD_ACCUM), '--head-chunk-size', str(HEAD_CHUNK_SIZE),
    '--max-steps', str(MAX_STEPS), '--warmup-steps', str(WARMUP_STEPS),
    '--depth-mode', DEPTH_MODE, '--fixed-K', str(FIXED_K), '--seed', str(SEED),
    '--lr', str(LEARNING_RATE), '--weight-decay', str(WEIGHT_DECAY),
    '--eval-interval', str(EVAL_INTERVAL), '--checkpoint-interval', str(SAVE_INTERVAL),
    '--checkpoint-dir', str(RUN), '--log-dir', str(LOG)]
if RESUME:
    assert (RUN / 'checkpoint_latest.pt').is_file(), 'No checkpoint exists for this run.'
    command += ['--resume', str(RUN / 'checkpoint_latest.pt')]
else:
    assert not (RUN / 'checkpoint_latest.pt').exists(), 'Set RESUME=True or choose a new RUN_NAME.'
assert parity['passed'], 'The initialized-model kernel CE preflight must pass first.'
subprocess.run(command, cwd=REPO, check=True)
'''), markdown('''## Audit the new checkpoint and test stopping

Score at least 500 held-out and candidate training stories with a 512-token cap,
sweep K1/2/3/4, and test greedy EOS completion on eight prompts. Acceptance requires
a train/validation gap below 0.3 nats and all tested generations ending with EOS.
If K4 does not beat K1, use shallow fixed K for the next run. Failed gates are
reported honestly; passing tooling tests does not establish model quality.
'''), code('''NEW_CHECKPOINT = RUN / 'best.pt'
assert NEW_CHECKPOINT.is_file()
completed = subprocess.run([sys.executable, 'scripts/audit_training.py',
    '--checkpoint', str(NEW_CHECKPOINT), '--manifest', str(MANIFEST),
    '--stories', str(AUDIT_STORIES), '--max-tokens', str(AUDIT_TOKEN_CAP),
    '--K', '1', '2', '3', '4', '--device', 'cuda', '--eos-prompts', '8',
    '--max-new-tokens', '256', '--output', 'reports/retraining_audit.json'], cwd=REPO, check=False)
audit = json.loads((REPO / 'reports/retraining_audit.json').read_text())
print(json.dumps(audit.get('acceptance', {}), indent=2))
if audit.get('acceptance', {}).get('drop_to_shallow'):
    shallow_command = list(command)
    for flag in ('--resume', '--init-weights'):
        if flag in shallow_command:
            index = shallow_command.index(flag)
            del shallow_command[index:index+2]
    shallow_command[shallow_command.index('--depth-mode') + 1] = 'fixed'
    shallow_command[shallow_command.index('--fixed-K') + 1] = '1'
    shallow_command[shallow_command.index('--checkpoint-dir') + 1] = str(REPO / 'checkpoints/tinystories_shallow')
    shallow_command[shallow_command.index('--log-dir') + 1] = str(REPO / 'logs/tinystories_shallow')
    print('K4 did not beat K1. Fresh shallow training command:')
    print(' '.join(shallow_command))
    # To perform that new run deliberately: subprocess.run(shallow_command, cwd=REPO, check=True)
assert completed.returncode == 0 and audit['passed'], 'Checkpoint acceptance gates failed; inspect the saved audit.'
'''), markdown('''## Save the evidence

Keep the data manifest, metrics JSONL, embedded-source hashes, kernel preflight,
optional checkpoint-900 comparison, periodic/best checkpoints and final audit.
Everything needed to create the training code is inside this notebook. Data is
downloaded automatically; old checkpoint weights are optional external diagnostic
inputs. GPU parity, retraining throughput and generalization remain unmeasured
until this notebook actually runs on your GPU.
''')]
    for i, cell in enumerate(cells):
        cell['id'] = f'lolapop-standalone-{i:03d}'
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), cell['id'], 'exec')
    notebook = dict(cells=cells, metadata={
        'kernelspec': dict(display_name='Python 3', language='python', name='python3'),
        'language_info': dict(name='python', version='3.12'), 'accelerator': 'GPU',
        'colab': dict(name='lolapop_training.ipynb', provenance=[]),
        'lolapop': dict(self_contained=True, embedded_files=len(embedded),
                        builder='scripts/build_training_notebook.py')}, nbformat=4, nbformat_minor=5)
    target = ROOT / 'notebook.ipynb'
    target.write_text(json.dumps(notebook, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'Built {target}: {len(embedded)} embedded files, {target.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()
