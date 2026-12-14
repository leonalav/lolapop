"""WP5: choose the donor core pair by a short convert -> stage 1 -> stage 2 run per candidate.

    python scripts/layer_sweep.py --config configs/l40s_6h.yaml --output reports/eq/layer_sweep.json

Per candidate: calibrated conversion, ``--stage1-steps`` attention-transfer steps, then
``--stage2-steps`` distillation steps with grad_steps = 1 and n_solve = 0, then held-out
KL to the KL teacher (360M) at one iteration. Lowest KL wins; if the spread across
candidates is < 0.05 nats the middle pair (12, 13) is taken. The sweep reads its data from
a separate seeded permutation (seed + 4242), so it does not advance the main run's cursor.
"""
import argparse
import copy
import json
from pathlib import Path
import shutil
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.convert_smollm2 import build  # noqa: E402
from src.inference.checkpoints import save_checkpoint  # noqa: E402
from src.training.assessment import heldout_kl  # noqa: E402
from src.training.distill import fixed_windows, load_config, run_stage  # noqa: E402

CANDIDATES = [(8, 9), (12, 13), (16, 17), (20, 21)]
DEFAULT_PAIR = (12, 13)
SPREAD_NATS = 0.05


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('reports/eq/layer_sweep.json'))
    parser.add_argument('--candidates', type=str, default=';'.join(f'{a},{b}' for a, b in CANDIDATES))
    parser.add_argument('--stage1-steps', type=int, default=400)
    parser.add_argument('--stage2-steps', type=int, default=300)
    parser.add_argument('--tokens-per-step', type=int, default=16384)
    parser.add_argument('--eval-sequences', type=int, default=32)
    parser.add_argument('--work-dir', type=Path, default=Path('checkpoints/sweep'))
    args = parser.parse_args(argv)
    candidates = [tuple(int(x) for x in pair.split(',')) for pair in args.candidates.split(';')]
    config = load_config(args.config)
    manifest = config['data']['manifest']
    seq_len = config['train'].get('seq_len', 2048)
    micro = config['train'].get('micro_batch', 4)
    report = {'candidates': {}, 'settings': vars(args) | {'config': str(args.config)}}
    report['settings'] = {k: str(v) for k, v in report['settings'].items()}
    held = fixed_windows(manifest, 'validation', seq_len, args.eval_sequences, micro)
    teachers = {}
    for pair in candidates:
        started = time.time()
        name = f'core_{pair[0]}_{pair[1]}'
        work = args.work_dir / name
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        model, conversion = build(pair, manifest, eval_sequences=0)
        init = save_checkpoint(work / 'init.pt', model, conversion={k: v for k, v in conversion.items() if k != 'mapping'})
        cfg = copy.deepcopy(config)
        cfg['run']['output_dir'] = str(work)
        cfg['hub'] = None   # probes/sweeps never upload
        cfg['train'] = dict(cfg['train'], seed=cfg['train'].get('seed', 42) + 4242, tokens_per_step=args.tokens_per_step,
                            eval_interval_steps=10**9, checkpoint_minutes=10**9, eval_sequences=4, log_interval_steps=50)
        budget1 = args.stage1_steps * args.tokens_per_step
        budget2 = args.stage2_steps * args.tokens_per_step
        cfg['stages'] = {1: dict(cfg['stages'].get(1, {}), tokens=budget1),
                         2: dict(cfg['stages'].get(2, {}), tokens=budget2, grad_steps=1, solve_max=0,
                                 curriculum_fraction=0.0, gamma=0.0, lambda_fp=0.0)}
        trainer1, final1 = run_stage(cfg, 1, init=str(init), teachers=teachers)
        del trainer1
        trainer2, _ = run_stage(cfg, 2, teachers=teachers)
        teacher = trainer2.teacher
        measured = heldout_kl(trainer2.model, teacher, held, 'cuda', iterations=1)
        report['candidates'][name] = {'core': list(pair), 'heldout_kl': measured['kl'], 'heldout_ce': measured['ce'],
                                      'tokens': measured['tokens'], 'stage1_g3_max_nmse': final1['g3_max_nmse'],
                                      'calibration': conversion['calibration'], 'minutes': (time.time() - started) / 60}
        print(json.dumps({name: report['candidates'][name]}, default=float), flush=True)
        del trainer2
        torch.cuda.empty_cache()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, default=float) + '\n')
    kls = {name: c['heldout_kl'] for name, c in report['candidates'].items()}
    best = min(kls, key=kls.get)
    spread = max(kls.values()) - min(kls.values())
    chosen = tuple(report['candidates'][best]['core'])
    rule = 'lowest held-out KL'
    if spread < SPREAD_NATS and DEFAULT_PAIR in candidates:
        chosen, rule = DEFAULT_PAIR, f'spread {spread:.4f} < {SPREAD_NATS} nats: middle pair'
    report.update(chosen=list(chosen), rule=rule, spread_nats=spread, lowest=best)
    args.output.write_text(json.dumps(report, indent=2, default=float) + '\n')
    print(json.dumps({'chosen': chosen, 'rule': rule, 'kl': kls}, default=float))


if __name__ == '__main__':
    main()
