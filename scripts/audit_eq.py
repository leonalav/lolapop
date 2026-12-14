"""Final audit, gates G4-G9 (plan §5), and export.

    python scripts/audit_eq.py --config configs/l40s_6h.effective.yaml --output reports/eq/audit.json

G4  held-out CE at 8 iterations within 0.6 nats of SmolLM2-135M (measured here) and
    <= the distilled truncated-donor baseline (needs --truncated-baseline; otherwise provisional)
G5  CE at iterations 1, 2, 4, 8, 16 non-increasing and CE(8) < CE(1) - 0.05
G6  CE(stage 3) - CE(stage 2) <= 0.10 nats at 8 iterations
G7  validation - train-probe CE gap < 0.3 nats
G8  recall probes: EQ vs SmolLM2-135M (upper reference); vs the truncated baseline is provisional
G9  CPU: parallel == recurrent (<= 1e-3 logits at the fixed point), state bytes independent of iterations

A failed gate is reported as failed; nothing is waived. Exit code 1 if any measured gate fails.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.recall import plain_recall_probes  # noqa: E402
from src.data.tokenizer import load_tokenizer  # noqa: E402
from src.inference.__main__ import verify  # noqa: E402
from src.inference.checkpoints import load_checkpoint  # noqa: E402
from src.models.teacher import Teacher  # noqa: E402
from src.training.assessment import ce_by_iterations, depth_gate, recall_eq, recall_hf, teacher_ce  # noqa: E402
from src.training.distill import fixed_windows, load_config  # noqa: E402

ITERATIONS = [1, 2, 4, 8, 16]


def export(checkpoint_path, directory):
    from safetensors.torch import save_file
    model, state = load_checkpoint(checkpoint_path)
    directory.mkdir(parents=True, exist_ok=True)
    weights = {k: v.contiguous() for k, v in model.state_dict().items()}
    save_file(weights, str(directory / 'model.safetensors'))
    (directory / 'config.json').write_text(json.dumps({'architecture': 'lolapop-eq', **state['config'],
                                                       'spikes': state.get('spikes'),
                                                       'layer_map': state.get('layer_map')}, indent=2) + '\n')
    for name in ('LICENSE', 'NOTICE'):
        shutil.copyfile(name, directory / name)
    return str(directory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--stage2', type=Path, help='default: <output_dir>/stage2/final.pt')
    parser.add_argument('--stage3', type=Path, help='default: <output_dir>/stage3/final.pt')
    parser.add_argument('--output', type=Path, default=Path('reports/eq/audit.json'))
    parser.add_argument('--sequences', type=int, default=256)
    parser.add_argument('--recall-probes', type=int, default=200)
    parser.add_argument('--truncated-baseline', type=Path, help='audit.json of the distilled truncated donor (§5.1)')
    parser.add_argument('--export-dir', type=Path, default=Path('checkpoints/export/lolapop-eq-smol'))
    args = parser.parse_args(argv)
    config = load_config(args.config)
    output = Path(config['run']['output_dir'])
    stage2 = args.stage2 or output / 'stage2' / 'final.pt'
    stage3 = args.stage3 or output / 'stage3' / 'final.pt'
    manifest = config['data']['manifest']
    seq_len = config['train'].get('seq_len', 2048)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    precision = config['train'].get('precision', 'bf16') if device == 'cuda' else 'fp32'
    validation = fixed_windows(manifest, 'validation', seq_len, args.sequences, 8)
    probe = fixed_windows(manifest, 'train_probe', seq_len, args.sequences, 8)
    started = time.time()
    audit = {'config': str(args.config), 'stage2': str(stage2), 'stage3': str(stage3), 'sequences': args.sequences,
             'seq_len': seq_len, 'iterations_definition': 'total Φ evaluations (first from u=0 included)'}

    model3, state3 = load_checkpoint(stage3, device=device)
    eq = ce_by_iterations(model3, validation, ITERATIONS, device, precision)
    audit['stage3_validation'] = eq
    eq_probe = ce_by_iterations(model3, probe, [8], device, precision)[8]
    model2, _ = load_checkpoint(stage2, device=device)
    eq2 = ce_by_iterations(model2, validation, [8], device, precision)[8]
    del model2
    donor = Teacher(config['teacher'].get('donor', 'HuggingFaceTB/SmolLM2-135M'), dtype=torch.float32, device=device)
    donor_ce = teacher_ce(donor, validation, device)
    gates = {}
    gates['G4'] = {'ce_eq_iters8': eq[8]['ce'], 'ce_smollm2_135m': donor_ce,
                   'gap_to_135m': eq[8]['ce'] - donor_ce, 'max_gap': 0.6,
                   'within_0_6_of_135m': eq[8]['ce'] - donor_ce <= 0.6}
    if args.truncated_baseline:
        baseline = json.loads(args.truncated_baseline.read_text())['stage3_validation']['8']['ce']
        gates['G4'].update(truncated_baseline_ce=baseline, beats_truncated=eq[8]['ce'] <= baseline,
                           passed=gates['G4']['within_0_6_of_135m'] and eq[8]['ce'] <= baseline)
    else:
        gates['G4'].update(truncated_baseline_ce=None, passed=None, provisional=True,
                           note='truncated-donor baseline (§5.1) not trained yet; only the 135M half is measured')
    gates['G5'] = depth_gate({k: v['ce'] for k, v in eq.items()})
    gates['G6'] = {'ce_stage2': eq2['ce'], 'ce_stage3': eq[8]['ce'], 'cost': eq[8]['ce'] - eq2['ce'],
                   'max_cost': 0.10, 'passed': eq[8]['ce'] - eq2['ce'] <= 0.10, 'spikes': state3.get('spikes')}
    gap = eq[8]['ce'] - eq_probe['ce']
    gates['G7'] = {'validation_ce': eq[8]['ce'], 'train_probe_ce': eq_probe['ce'], 'gap': gap,
                   'max_abs_gap': 0.3, 'passed': abs(gap) < 0.3}
    tokenizer = load_tokenizer(config['teacher'].get('donor', 'HuggingFaceTB/SmolLM2-135M'))
    probes = plain_recall_probes(args.recall_probes)
    recall_model = recall_eq(model3, tokenizer, probes, device, max_iters=8, tol=1e-3)
    recall_donor = recall_hf(donor, tokenizer, probes, device)
    gates['G8'] = {'eq': recall_model, 'smollm2_135m_full': recall_donor, 'passed': None, 'provisional': True,
                   'note': 'pass rule compares to the truncated-donor baseline (§5.1), not trained yet'}
    del donor
    cpu_model, _ = load_checkpoint(stage3, device='cpu')
    torch.manual_seed(0)
    ids = torch.randint(0, cpu_model.config.vocab_size, (1, 24))
    gates['G9'] = verify(cpu_model, ids)
    trained = Path('reports/eq/parity_trained.json')
    if trained.exists():   # G2 measured on the trained stage-2 model (the gate of record)
        parity = json.loads(trained.read_text())
        gates['G2_trained'] = {'max_delta': parity['G2']['max_delta'], 'tolerance': 0.02,
                               'passed': parity['G2']['passed'], 'checkpoint': parity['checkpoint']}
    audit['gates'] = gates
    audit['export'] = export(stage3, args.export_dir)
    audit['seconds'] = time.time() - started
    measured = [g['passed'] for g in gates.values() if g.get('passed') is not None]
    audit['all_measured_passed'] = all(measured)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2, default=float) + '\n')
    print(json.dumps({k: (v.get('passed'), v.get('provisional', False)) for k, v in gates.items()}))
    sys.exit(0 if audit['all_measured_passed'] else 1)


if __name__ == '__main__':
    main()
