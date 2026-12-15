"""Function-preserving depth growth of a trained Lolapop-EQ checkpoint.

New prelude/coda blocks are converted from donor layers the layer map does not use yet (the same
mapping as ``convert``), then made exact identities by zeroing their two residual write-backs,
``mix.o`` and ``ffn.down``: a pre-norm block computes h + o(...) then h + down(...), so with both
zero it returns h unchanged. Every trained tensor (embedding/head, all trained blocks, inject/f
norms, final norm) is copied as is, so the grown model computes the same logits as the trained one
and training continues from the same loss. The core is never grown: it is iterated to a fixed
point and is left exactly as trained.

    python -m src.convert.grow --checkpoint checkpoints/l40s_6h_math30/stage2/final.pt \
        --prelude-add 2 3 4 5 --coda-add 24 25 26 27 --output checkpoints/grow84m_init.pt --verify
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Dict, Sequence

import torch

from ..inference.checkpoints import load_checkpoint, read_checkpoint, save_checkpoint
from ..models.equilibrium import EQConfig, EquilibriumLM, count_parameters
from .smollm2 import convert

BLOCK_KEY = re.compile(r'^(prelude|coda)\.(\d+)\.(.+)$')
ZEROED = ('mix.o.weight', 'ffn.down.weight')        # the residual write-backs of a Block


def _merged(old: Sequence[int], new: Sequence[int], group: str):
    clash = sorted(set(old) & set(new))
    if clash:
        raise ValueError(f'{group} already holds donor layers {clash}')
    if len(set(new)) != len(new):
        raise ValueError(f'duplicate donor layers in the {group} addition {list(new)}')
    return sorted([*old, *new])


def grow(state: Dict, donor: Dict, tensors: Dict[str, torch.Tensor], prelude_add=(), coda_add=()):
    """-> (grown EquilibriumLM, new layer map, growth report). ``state`` is a read checkpoint."""
    old_map = state.get('layer_map') or (state.get('conversion') or {}).get('layer_map')
    if old_map is None:
        raise ValueError('checkpoint records no donor layer map')
    old_map = {k: list(v) for k, v in old_map.items()}
    new_map = {'prelude': _merged(old_map['prelude'], prelude_add, 'prelude'), 'core': list(old_map['core']),
               'coda': _merged(old_map['coda'], coda_add, 'coda')}
    if not max(new_map['prelude']) < min(new_map['core']) <= max(new_map['core']) < min(new_map['coda']):
        raise ValueError(f'grown layer map {new_map} breaks donor order prelude < core < coda')
    old_config = EQConfig(**state['config'])
    for key in ('vocab_size', 'd_model', 'num_heads', 'd_ff'):
        donor_key = {'vocab_size': 'vocab_size', 'd_model': 'hidden_size', 'num_heads': 'num_attention_heads',
                     'd_ff': 'intermediate_size'}[key]
        if getattr(old_config, key) != donor[donor_key]:
            raise ValueError(f'donor {donor_key}={donor[donor_key]} does not match the checkpoint {key}')
    overrides = {k: v for k, v in state['config'].items()
                 if k not in ('vocab_size', 'd_model', 'num_heads', 'd_ff', 'n_prelude', 'n_core', 'n_coda',
                              'norm_eps', 'bos_id', 'eos_id')}
    grown, _ = convert(donor, tensors, new_map, **overrides)   # donor init for every block, EQ init for new params
    target = grown.state_dict()
    index = {group: {layer: i for i, layer in enumerate(new_map[group])} for group in ('prelude', 'coda')}
    copied = set()
    for key, tensor in state['model'].items():
        match = BLOCK_KEY.match(key)
        if match:
            group, position, rest = match.group(1), int(match.group(2)), match.group(3)
            key = f'{group}.{index[group][old_map[group][position]]}.{rest}'
        if key not in target or target[key].shape != tensor.shape:
            raise ValueError(f'trained tensor {key} has no place in the grown model')
        target[key] = tensor.to(target[key].dtype)
        copied.add(key)
    new_blocks = [f'{group}.{index[group][layer]}' for group, added in (('prelude', prelude_add), ('coda', coda_add))
                  for layer in sorted(added)]
    for block in new_blocks:
        for suffix in ZEROED:
            target[f'{block}.{suffix}'].zero_()
    fresh = sorted(k for k in target if k not in copied)
    if any(not any(k.startswith(b + '.') for b in new_blocks) for k in fresh):
        raise ValueError('a non-new tensor was left at its donor/EQ initialisation')
    grown.load_state_dict(target, strict=True)
    report = {'old_layer_map': old_map, 'layer_map': new_map, 'new_blocks': new_blocks,
              'zeroed': list(ZEROED), 'parameters_before': sum(t.numel() for t in state['model'].values()
                                                               if t.dtype.is_floating_point),
              'parameters_after': count_parameters(grown), 'copied_tensors': len(copied),
              'new_tensors': len(fresh)}
    return grown, new_map, report


@torch.no_grad()
def max_logit_difference(a: EquilibriumLM, b: EquilibriumLM, ids: torch.Tensor, iters: Sequence[int] = (1, 8)):
    """Largest |logit difference| over the parallel solve at each iteration count."""
    worst = 0.
    for n in iters:
        logits = []
        for model in (a, b):
            solved = model.solve(ids, max_iters=n, tol=0)
            logits.append(model.head(model.decode(solved['y'])[0]).float())
        worst = max(worst, float((logits[0] - logits[1]).abs().max()))
    return worst


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        while block := file.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    import argparse
    from .smollm2 import DONOR_REPO, load_donor
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', type=Path, required=True, help='trained checkpoint to grow')
    parser.add_argument('--prelude-add', type=int, nargs='*', default=[], help='donor layers to add to the prelude')
    parser.add_argument('--coda-add', type=int, nargs='*', default=[], help='donor layers to add to the coda')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--donor-repo', default=DONOR_REPO)
    parser.add_argument('--donor-revision')
    parser.add_argument('--verify', action='store_true', help='check the logits are unchanged (CPU, fp32)')
    parser.add_argument('--verify-tokens', type=int, default=256)
    args = parser.parse_args(argv)
    if not args.prelude_add and not args.coda_add:
        parser.error('nothing to add')
    state = read_checkpoint(args.checkpoint)
    donor, tensors, provenance = load_donor(args.donor_repo, revision=args.donor_revision)
    grown, layer_map, report = grow(state, donor, tensors, args.prelude_add, args.coda_add)
    report.update(source=str(args.checkpoint), source_sha256=_sha256(args.checkpoint), donor=provenance)
    if args.verify:
        old, _ = load_checkpoint(args.checkpoint, backend='reference')
        grown.set_backend('reference')
        ids = torch.randint(0, grown.config.vocab_size, (2, args.verify_tokens), generator=torch.Generator().manual_seed(0))
        report['verify_max_logit_difference'] = max_logit_difference(old, grown.eval(), ids)
        if report['verify_max_logit_difference'] != 0.0:
            raise SystemExit(f"grown model differs: max |Δlogit| = {report['verify_max_logit_difference']}")
        grown.set_backend(state['config'].get('backend', 'auto'))
    trainer = state.get('trainer') or {}
    extra = {'layer_map': layer_map, 'conversion': {**(state.get('conversion') or {}), 'layer_map': layer_map},
             'growth': report}
    if trainer.get('data'):
        extra['trainer'] = {'data': trainer['data'], 'step': trainer.get('step'), 'tokens': trainer.get('tokens')}
    save_checkpoint(args.output, grown, **extra)
    print(json.dumps(report, indent=1, default=str))


if __name__ == '__main__':
    main()
