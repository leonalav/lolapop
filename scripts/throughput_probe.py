"""WP8 throughput probe: measure stage-1/2 tokens/s and memory, then set stage token budgets.

    python scripts/throughput_probe.py --config configs/l40s_6h.yaml --init checkpoints/converted_init.pt \
        --write-config configs/l40s_6h.effective.yaml

Stage 2 is probed with the full curriculum range (n_solve uniform in 0..solve_max) and the
Jacobian cadence it will train with, so the rate is the steady-state average. Budgets are
measured rate x the plan's wall-clock slot x ``--efficiency`` (evaluation/checkpoint
overhead); stage 1 is capped at its planned token budget and its spare time moves to stage 2. Plan rule: if stage-2 tokens/s x 3.5 h < 250M, switch the KL teacher to the
135M donor and re-probe.
"""
import argparse
import copy
import json
from pathlib import Path
import shutil
import statistics
import sys
import tempfile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import parse_count  # noqa: E402
from src.training.distill import load_config, run_stage  # noqa: E402

SLOTS_HOURS = {1: 0.5, 2: 3.25, 3: 1.0}       # plan §4 schedule
FALLBACK_TOKENS, FALLBACK_HOURS = 250e6, 3.5


def probe(config, stage, init, steps, warmup):
    work = Path(tempfile.mkdtemp(prefix='probe-', dir='checkpoints'))
    try:
        cfg = copy.deepcopy(config)
        cfg['run']['output_dir'] = str(work)
        cfg['hub'] = None   # probes/sweeps never upload
        cfg['train'] = dict(cfg['train'], eval_interval_steps=10**9, checkpoint_minutes=10**9, log_interval_steps=1)
        override = {'eval_sequences': 4}
        if stage == 2:
            override.update(curriculum_fraction=0.0, gamma_start_fraction=0.0)
        trainer, _ = run_stage(cfg, stage, init=str(init), resume=None, max_steps=steps + warmup,
                               settings_override=override)
        records = [json.loads(line) for line in trainer.log_path.read_text().splitlines()]
        rates = [r['tokens_per_second'] for r in records if r['event'] == 'train'][warmup:]
        result = {'steps': len(rates), 'tokens_per_step': trainer.settings['tokens_per_step'],
                  'tokens_per_second_mean': statistics.mean(rates),
                  'tokens_per_second_min': min(rates), 'tokens_per_second_max': max(rates),
                  'mfu_mean': statistics.mean(r['mfu'] for r in records if r['event'] == 'train'),
                  'peak_memory_gb': torch.cuda.max_memory_allocated() / 2**30,
                  'micro_batch': trainer.settings['micro_batch']}
        if stage == 2:
            result['n_solve_samples'] = [r['n_solve'] for r in records if r['event'] == 'train'][warmup:]
        del trainer
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        return result
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--init', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('reports/eq/throughput.json'))
    parser.add_argument('--write-config', type=Path)
    parser.add_argument('--stage1-steps', type=int, default=15)
    parser.add_argument('--stage2-steps', type=int, default=30)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--efficiency', type=float, default=0.9)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        print(json.dumps({'status': 'unavailable', 'reason': 'CUDA unavailable'}))
        sys.exit(2)
    config = load_config(args.config)
    report = {'device': torch.cuda.get_device_name(), 'teacher': config['teacher'].get('logits'),
              'slots_hours': SLOTS_HOURS, 'efficiency': args.efficiency}
    report['stage1'] = probe(config, 1, args.init, args.stage1_steps, args.warmup)
    report['stage2'] = probe(config, 2, args.init, args.stage2_steps, args.warmup)
    rate2 = report['stage2']['tokens_per_second_mean']
    report['fallback_rule'] = {'stage2_tokens_in_3_5h': rate2 * FALLBACK_HOURS * 3600, 'threshold': FALLBACK_TOKENS,
                               'triggered': rate2 * FALLBACK_HOURS * 3600 < FALLBACK_TOKENS}
    if report['fallback_rule']['triggered'] and config['teacher'].get('logits') != config['teacher'].get('donor'):
        config['teacher']['logits'] = config['teacher']['donor']
        report['teacher'] = config['teacher']['logits']
        report['stage2_after_fallback'] = probe(config, 2, args.init, args.stage2_steps, args.warmup)
        rate2 = report['stage2_after_fallback']['tokens_per_second_mean']
    rates = {1: report['stage1']['tokens_per_second_mean'], 2: rate2, 3: rate2}
    step = config['train'].get('tokens_per_step', 131072)
    seconds = {stage: hours * 3600 * args.efficiency for stage, hours in SLOTS_HOURS.items()}
    # Stage 1 needs only its planned budget (layer-local, fast); its spare slot time goes to stage 2.
    planned1 = parse_count(config['stages'].get(1, {}).get('tokens', '100M'))
    stage1_seconds = min(seconds[1], planned1 / rates[1])
    seconds[2] += seconds[1] - stage1_seconds
    seconds[1] = stage1_seconds
    budgets = {stage: int(max(step, rates[stage] * seconds[stage] // step * step)) for stage in SLOTS_HOURS}
    report['budgets'] = budgets
    report['seconds'] = seconds
    report['planned_budgets'] = {s: config['stages'].get(s, {}).get('tokens') for s in (1, 2, 3)}
    if args.write_config:
        import yaml
        effective = copy.deepcopy(config)
        for stage, tokens in budgets.items():
            effective['stages'].setdefault(stage, {})['tokens'] = tokens
        effective['provenance'] = {'budgets_from': str(args.output), 'base_config': str(args.config)}
        args.write_config.write_text(yaml.safe_dump(effective, sort_keys=False))
        report['effective_config'] = str(args.write_config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('stage2',)}, indent=2))


if __name__ == '__main__':
    main()
