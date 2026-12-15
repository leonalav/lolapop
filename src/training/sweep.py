"""Short, comparable stage-2 runs from one checkpoint: an LR sweep, then distillation variants.

    python -m src.training.sweep --spec configs/sweep_grow84m.yaml          # run (resumable)
    python -m src.training.sweep --spec configs/sweep_grow84m.yaml --plan   # show what would run

Every variant starts from the same checkpoint (weights + data cursor, fresh optimizer) and trains
the same number of tokens on the same windows, so their final held-out CE is directly comparable.
Phases run in order; a phase with ``from_best: true`` applies its overrides on top of the best variant
so far (any earlier phase). Each variant runs in its own process (GPU memory, compile caches) and is
skipped once its final.pt exists with the same settings (changed settings retrain it, keeping the old
run aside), so an interrupted sweep continues where it stopped. The result is
``summary.json`` / ``summary.md`` plus ``best.yaml``: the base config with the winning overrides, ready
for ``scripts/extend_stage.sh`` (CONFIG=best.yaml INIT=<the sweep's init>).

Spec keys: base_config, init ('latest' = newest valid checkpoint of base_config's run, local or Hub;
or a path), output_dir, tokens (per variant), metric (default val_ce_iters8), settings (overrides for
every variant), phases: [{name, from_best, variants: [{name, overrides: {dotted.key: value}}]}].
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Dict, List

import yaml

SWEEP_DEFAULTS = {               # applied to every variant before its own overrides
    'data.start_fresh': True, 'hub.enabled': False,
    'train.checkpoint_minutes': 1e9, 'train.keep_checkpoints': 1, 'train.eval_interval_steps': 50,
    'stages.2.warmup_fraction': 0.05, 'stages.2.curriculum_fraction': 0.0, 'stages.2.gamma_start_fraction': 0.0,
}


def set_dotted(config: Dict, key: str, value):
    node, parts = config, key.split('.')
    for part in parts[:-1]:
        part = int(part) if part.isdigit() else part
        node = node.setdefault(part, {})
    last = int(parts[-1]) if parts[-1].isdigit() else parts[-1]
    node[last] = value


def variant_config(base: Dict, output: Path, tokens: int, overrides: Dict) -> Dict:
    config = copy.deepcopy(base)
    for key, value in {**SWEEP_DEFAULTS, **overrides}.items():
        set_dotted(config, key, value)
    set_dotted(config, 'run.output_dir', str(output))
    set_dotted(config, 'stages.2.tokens', int(tokens))
    return config


def resolve_init(spec: Dict, base: Dict, sweep_dir: Path) -> Path:
    """Copy the init checkpoint into the sweep directory once, so later runs cannot prune it."""
    frozen = sweep_dir / 'init.pt'
    if frozen.exists():
        return frozen
    init = spec.get('init', 'latest')
    if init == 'latest':
        from src.data.dataset import load_manifest
        from src.training.distill import newest_valid_checkpoint
        stage_dir = Path(base['run']['output_dir']) / 'stage2'
        data_hash = load_manifest(base['data']['manifest'], verify_bins=False)['data_hash']
        source = newest_valid_checkpoint(stage_dir, 2, data_hash)
        if source is None and (base.get('hub') or {}).get('repo_id'):
            from src.training.hub import make_hub
            hub = make_hub(base)
            if hub is not None:
                source = hub.fetch_latest(2, stage_dir)
        if source is None:
            raise FileNotFoundError(f'no valid stage-2 checkpoint in {stage_dir} or on the Hub')
    else:
        source = Path(init)
    sweep_dir.mkdir(parents=True, exist_ok=True)
    temporary = frozen.with_suffix('.tmp')
    shutil.copyfile(source, temporary)
    temporary.replace(frozen)
    digest = hashlib.sha256(frozen.read_bytes()).hexdigest()
    (sweep_dir / 'init.json').write_text(json.dumps({'source': str(source), 'sha256': digest}, indent=1) + '\n')
    return frozen


def final_eval(output: Path) -> Dict:
    log = output / 'logs' / 'stage2.jsonl'
    finals = [json.loads(l) for l in log.read_text().splitlines()
              if '"final": true' in l and '"event": "eval"' in l] if log.exists() else []
    return finals[-1] if finals else {}


def run_variant(name: str, config: Dict, init: Path, output: Path, python=sys.executable) -> Dict:
    path = output / 'config.yaml'
    text = yaml.safe_dump(config, sort_keys=False)
    if path.exists() and path.read_text() != text:
        # Same name, different settings (e.g. a distillation variant whose base LR changed after
        # new LR variants were added): keep the old run aside and train this one fresh.
        output.rename(output.with_name(f"{output.name}.stale-{time.strftime('%Y%m%d-%H%M%S')}"))
    output.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    if not (output / 'stage2' / 'final.pt').exists():
        started = time.time()
        command = [python, '-m', 'src.training.distill', '--config', str(path), '--stage', '2',
                   '--init', str(init), '--resume', 'auto']
        with (output / 'train.out').open('a') as out:
            status = subprocess.run(command, stdout=out, stderr=subprocess.STDOUT).returncode
        if status != 0:
            return {'name': name, 'status': f'failed ({status})', 'seconds': round(time.time() - started)}
    result = final_eval(output)
    return {'name': name, 'status': 'done' if result else 'no final eval', **result}


def summarize(results: List[Dict], metric: str) -> str:
    keys = [metric] + [k for k in ('val_ce_iters1', 'val_math_ce_iters8', 'gap', 'val_residual_iters8') if k != metric]
    lines = ['| phase | variant | status | ' + ' | '.join(keys) + ' |', '|' + '---|' * (len(keys) + 3)]
    for r in results:
        values = [f"{r[k]:.4f}" if isinstance(r.get(k), (int, float)) else '' for k in keys]
        lines.append(f"| {r['phase']} | {r['name']} | {r['status']} | " + ' | '.join(values) + ' |')
    return '\n'.join(lines) + '\n'


def run_sweep(spec: Dict, plan_only=False, runner=run_variant) -> Dict:
    base = yaml.safe_load(Path(spec['base_config']).read_text())
    sweep_dir = Path(spec['output_dir'])
    metric = spec.get('metric', 'val_ce_iters8')
    common = dict(spec.get('settings') or {})
    init = None if plan_only else resolve_init(spec, base, sweep_dir)
    results, best_overrides = [], dict(common)
    for phase in spec['phases']:
        start = dict(best_overrides) if phase.get('from_best') else dict(common)
        phase_results = []
        for variant in phase['variants']:
            overrides = {**start, **(variant.get('overrides') or {})}
            output = sweep_dir / phase['name'] / variant['name']
            config = variant_config(base, output, spec['tokens'], overrides)
            if plan_only:
                print(json.dumps({'phase': phase['name'], 'variant': variant['name'], 'overrides': overrides}))
                continue
            result = {'phase': phase['name'], 'overrides': overrides,
                      **runner(variant['name'], config, init, output)}
            phase_results.append(result)
            results.append(result)
            (sweep_dir / 'summary.json').write_text(json.dumps(results, indent=1, default=str) + '\n')
            (sweep_dir / 'summary.md').write_text(summarize(results, metric))
            print(json.dumps({k: result.get(k) for k in ('phase', 'name', 'status', metric)}), flush=True)
        scored = [r for r in results if isinstance(r.get(metric), (int, float))]   # best so far, any phase
        if scored:
            best_overrides = min(scored, key=lambda r: r[metric])['overrides']
    if plan_only:
        return {}
    scored = [r for r in results if isinstance(r.get(metric), (int, float))]
    if not scored:
        raise RuntimeError('no variant finished with a final eval')
    best = min(scored, key=lambda r: r[metric])
    final = copy.deepcopy(base)
    for key, value in best['overrides'].items():
        set_dotted(final, key, value)
    set_dotted(final, 'run.output_dir', str(Path(base['run']['output_dir']).parent /
                                            (Path(base['run']['output_dir']).name + '_' + best['name'])))
    set_dotted(final, 'hub.path_prefix', f"{(base.get('hub') or {}).get('path_prefix', 'run')}_{best['name']}")
    final.setdefault('provenance', {})['sweep'] = (f"{sweep_dir}: best of {len(scored)} variants by {metric} "
                                                   f"({best['phase']}/{best['name']}, {best[metric]:.4f})")
    (sweep_dir / 'best.yaml').write_text(yaml.safe_dump(final, sort_keys=False))
    return {'best': best['name'], metric: best[metric], 'best_config': str(sweep_dir / 'best.yaml'),
            'init': str(init)}


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--plan', action='store_true', help='print the variants and overrides, run nothing')
    args = parser.parse_args(argv)
    print(json.dumps(run_sweep(yaml.safe_load(args.spec.read_text()), plan_only=args.plan), indent=1))


if __name__ == '__main__':
    main()
