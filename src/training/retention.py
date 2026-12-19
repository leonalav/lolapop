"""Train and score retention gates (bounded K/V caches) on the attention layers a hybrid keeps.

    python -m src.training.retention train --config configs/l4_qwen35.yaml --variant ret_m256
    python -m src.training.retention score --config configs/l4_qwen35.yaml --variant ret_m256

The student is the donor with every attention layer outside ``keep`` replaced by its transferred Gated DeltaNet
mixer (or a finished distillation run, ``start_from``), plus a gate on each kept layer. Only the gates train:

    loss = KL(teacher || student) + lambda_ntp CE on real text    (teacher: the same model without gates, or the donor)
         + the same two terms on the answers of lookup windows    (``src.data.lookup``)
         + lambda_cap sum over gated layers of the capacity loss  (``src.models.retention``)

With ``fold`` the gates come frozen from ``gates_from`` and only the fold-ins (``src.models.fold``) train, without the
capacity loss and with the evictions of inference; 'soft' and 'gate' scores are then the same model run two ways.

``score`` stores at most ``budget`` tokens per K/V head while it reads in chunks, with the gate and with the
'recent' and 'sink' (first tokens + recent) baselines, against the same model with its full cache: recall and KL/CE on long windows.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
from typing import Dict

import torch

from ..convert.qwen35 import (DONOR_REPO, add_retention, attention_layers, layers_to_convert, load_hybrid, read_hybrid,
                              replace_attention, save_hybrid)
from ..data.dataset import parse_count
from ..data.lookup import lookup_window
from ..data.tokenizer import load_tokenizer
from ..models.retention import POLICIES, capacity_loss
from .hybrid import TRAIN, Run, load_config, load_transferred, recall_probes
from .losses import shared_head_kl

RETENTION = dict(keep=[3, 7, 11, 15], budget=256, buffer=128, power=1.0, window=0,
                 fade_power=1.0, fade_window=0, fold=False, gates_from=None, scalar_lr_scale=1.0, hidden=512, bias=12.0, start_from=None, teacher='ungated',
                 tokens='5M', tokens_per_step=32768, seq_len=8192, micro_batch=1, lr=5e-4, weight_decay=1e-6,
                 lambda_ntp=1.0, lambda_cap=1.0, cap_stride=8, lookup_share=0.5, lookup_facts=8, checkpoint_blocks=False,
                 eval_sequences=8, eval_every=40, chunk=128, probes=200, distances=[1024, 4096, 8192])


def settings_for(config: Dict, variant: str) -> Dict:
    section = dict(config.get('retention') or {})
    variants = section.pop('variants', {})
    if variant not in variants:
        raise ValueError(f'unknown retention variant {variant!r}; choose from {sorted(variants)}')
    shared = {k: v for k, v in (config.get('train') or {}).items() if k not in RETENTION}
    s = {**TRAIN, **shared, **RETENTION, **section, **(variants[variant] or {})}
    unknown = set(s) - set(TRAIN) - set(RETENTION)
    if unknown:
        raise ValueError(f'unknown retention settings {sorted(unknown)}')
    s['tokens'] = parse_count(s['tokens'])
    if s['tokens_per_step'] % (s['micro_batch'] * s['seq_len']):
        raise ValueError('tokens_per_step must be a multiple of micro_batch * seq_len')
    if s['teacher'] not in ('ungated', 'donor'):
        raise ValueError("teacher must be 'ungated' or 'donor'")
    s['accum'] = s['tokens_per_step'] // (s['micro_batch'] * s['seq_len'])
    return s


def build(run: Run, transferred=None):
    """-> (ungated hybrid, the same model with gates). All weights but the gates are shared and frozen."""
    s = run.s
    if s['start_from']:
        path = run.output / s['start_from'] / 'final.pt'
        if not path.exists() and run.hub is not None:
            run.hub.fetch_latest(s['start_from'], path.parent)
        base, _ = load_hybrid(path, device=run.device, dtype=run.dtype)
        if attention_layers(base) != sorted(s['keep']):
            raise ValueError(f"{s['start_from']!r} keeps attention layers {attention_layers(base)}, not {s['keep']}")
    else:
        mixers = load_transferred(run, transferred)
        base = replace_attention(run.donor, {i: mixers[i].to(run.dtype) for i in layers_to_convert(run.donor, s['keep'])})
    base.eval().requires_grad_(False)
    base.set_compiled(run.s['compiled'] and run.device.type == 'cuda')
    torch.manual_seed(s['seed'])
    gated = add_retention(base, chunk=s['chunk'], **{k: s[k] for k in ('hidden', 'bias', 'budget', 'buffer', 'power', 'window', 'fade_power',
                                                  'fade_window', 'fold')})
    if s['gates_from']:                                        # frozen gates of a finished run
        path = run.output / s['gates_from'] / 'final.pt'
        if not path.exists() and run.hub is not None:
            run.hub.fetch_latest(s['gates_from'], path.parent)
        restore_gates(gated, read_hybrid(path), parts=('retention',))
    return base, gated


def gates(model):
    return {i: model.layers[i].mixer.retention for i in model.config.retention_layers}


# ------------------------------------------------------------------ bounded-cache evaluation

@torch.no_grad()
def stream_hidden(model, ids, chunk: int):
    """Hidden states of a sequence read ``chunk`` tokens at a time, so evictions apply between chunks."""
    state, parts = None, []
    for part in ids.split(chunk, 1):
        out = model(part, state=state, output_state=True)
        state = out['state']
        parts.append(out['hidden'])
    return torch.cat(parts, 1)


class Cache:
    """Temporarily set what the gated layers store: ``with Cache(model, budget, policy): ...``.
    ``power`` and ``window`` stay the model's own unless given."""

    def __init__(self, model, budget: int, policy: str = 'gate', power: float = None, window: int = None):
        self.config = model.config
        self.new = dict(retention_budget=budget, retention_policy=policy)
        self.new.update({f'retention_{k}': v for k, v in (('power', power), ('window', window)) if v is not None})

    def __enter__(self):
        self.old = {name: getattr(self.config, name) for name in self.new}
        vars(self.config).update(self.new)

    def __exit__(self, *_):
        vars(self.config).update(self.old)


@torch.no_grad()
def text_scores(run: Run, base, gated, budget: int, policies=POLICIES):
    """Held-out CE and KL: the ungated model against the donor; soft gates and both policies against the ungated model."""
    totals, count = defaultdict(float), 0
    weight, head = run.donor.embed_tokens.weight, run.s['head_chunk']
    for ids, labels in run.validation:
        ids, labels = ids.to(run.device), labels.to(run.device)
        with run.autocast():
            donor, full = run.donor(ids)['hidden'], base(ids)['hidden']
            rows = {'full': (full, donor), 'soft': (gated(ids)['hidden'], full)}
            for policy in policies:
                with Cache(gated, budget, policy):
                    rows[policy] = (stream_hidden(gated, ids, run.s['chunk']), full)
            for name, (hidden, target) in rows.items():
                _, ce, kl, _ = shared_head_kl(hidden, target, weight, labels, chunk=head)
                totals[f'ce_{name}'] += float(ce)
                totals[f'kl_{name}'] += float(kl)
        count += int((labels != -100).sum())
    return {k: v / count for k, v in totals.items()}


def lower_bound(right: int, total: int, z: float = 1.96):
    """Wilson 95% lower bound of a success rate."""
    p = right / total
    return (p + z * z / (2 * total) - z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))) / (1 + z * z / total)


@torch.no_grad()
def streamed_recall(run: Run, model, probes, chunk: int, batch: int = 8) -> Dict:
    """Share of probes whose whole answer is the argmax, reading in chunks. Equal-length probes share a batch."""
    groups, exact = defaultdict(list), 0
    for ids, start in probes:
        groups[len(ids), start].append(ids)
    for (_, start), rows in groups.items():
        for i in range(0, len(rows), batch):
            ids = torch.tensor(rows[i:i + batch], device=run.device)
            with run.autocast():
                hidden = stream_hidden(model, ids, chunk)[:, start - 1:-1]
                predicted = torch.nn.functional.linear(hidden, run.donor.embed_tokens.weight).argmax(-1)
            exact += int((predicted == ids[:, start:]).all(-1).sum())
    return {'exact': exact / len(probes), 'at_least': lower_bound(exact, len(probes)), 'probes': len(probes)}


# ------------------------------------------------------------------ training

def train(config: Dict, variant: str, donor=None, max_steps=None, transferred=None, tokenizer=None, hub_api=None):
    s = settings_for(config, variant)
    run = Run(config, variant, s, donor)
    if run.connect_hub(hub_api):
        run.log('already_finished')
        return run, None, None
    base, gated = build(run, transferred)
    tokenizer = tokenizer or load_tokenizer(DONOR_REPO)
    gated.checkpoint_blocks = s['checkpoint_blocks']
    layers, teacher = gates(gated), run.donor if s['teacher'] == 'donor' else base
    if s['fold']:                                              # the gates stay as they are, only the fold-ins train
        for gate in layers.values():
            gate.requires_grad_(False)
    trained = [gated.layers[i].mixer.fold for i in layers] if s['fold'] else list(layers.values())
    parameters = [p for module in trained for p in module.parameters()]
    # A fold-in's per-head biases and decays sit far from 0: at the matrices' rate they could move < 0.1 in a whole run.
    groups = [{'params': parameters}]
    if s['fold'] and s['scalar_lr_scale'] != 1:
        groups = [{'params': [p for p in parameters if p.dim() > 1]},
                  {'params': [p for p in parameters if p.dim() == 1], 'scale': s['scalar_lr_scale']}]
    optimizer = torch.optim.AdamW(groups, lr=s['lr'], betas=(0.9, 0.95), eps=1e-10, weight_decay=s['weight_decay'],
                                  fused=run.device.type == 'cuda')     # gate gradients start at 1 - β ~ 1e-6
    # Layers below ``first`` run once, in the teacher: the student's are the same ones. That holds below the first gate
    # for the ungated model; the donor can differ from layer 0 on. A shared prefix must end before the loop.
    first = 0 if s['teacher'] == 'donor' else min([*layers, *([gated.config.loop_start] if gated.config.has_loop else [])])
    rng = random.Random(s['seed'])
    shared = sorted((set(gated.state_dict()) & set(run.donor.state_dict())) - {'loop_gain'}) if not s['start_from'] else \
        [k for k in gated.state_dict() if k.startswith('embed_tokens.')]

    def save(filename):
        extra = {'progress': run.progress(), 'variant': variant}
        if filename == 'latest.pt':
            extra.update(optimizer=optimizer.state_dict(), rng=rng.getstate())
        save_hybrid(run.directory / filename, gated, skip=shared, **extra)

    latest = run.directory / 'latest.pt'
    if latest.exists():
        state = read_hybrid(latest)
        restore_gates(gated, state)
        optimizer.load_state_dict(state['optimizer'])
        version, internal, gauss = state['rng']
        rng.setstate((version, tuple(internal), gauss))
        run.restore(state['progress'])
    run.log('start', variant=variant, kept=list(s['keep']), budget=s['budget'], trainable=sum(p.numel() for p in parameters))

    def train_step():
        totals = defaultdict(float)
        for group in optimizer.param_groups:
            group['lr'] = run.lr(s['lr']) * group.get('scale', 1.)
        for _ in range(s['accum']):
            ids, labels = run.batch()
            lookup = rng.random() < s['lookup_share']
            if lookup:
                rows = [lookup_window(row, tokenizer, rng, s['lookup_facts']) for row in ids.cpu()]
                ids, labels = (torch.stack(part).to(run.device) for part in zip(*rows))
            count = int((labels != -100).sum())
            with run.autocast():
                record = {}
                with torch.no_grad():
                    target = teacher(ids, record=record)['hidden']
                    below = record[first - 1] if first else torch.nn.functional.embedding(
                        ids, run.donor.embed_tokens.weight).float()
                hidden = gated(ids, prefix=(first, below))['hidden']
                loss, ce, kl, _ = shared_head_kl(hidden, target, run.donor.embed_tokens.weight, labels, 1. / count,
                                                 s['lambda_ntp'] / count, s['head_chunk'])
            cap = torch.zeros((), device=run.device) if s['fold'] else sum(capacity_loss(gated.layers[i].mixer.log_beta, s['budget'], s['cap_stride'], s['fade_power'],
                                    s['fade_window']) for i in layers)
            ((loss + s['lambda_cap'] * cap) / s['accum']).backward()
            kind = 'lookup' if lookup else 'text'
            for key, value in ((f'kl_{kind}', kl / count), (f'ce_{kind}', ce / count), (f'n_{kind}', 1.),
                               ('capacity', cap / s['accum'])):
                totals[key] = totals[key] + (value.detach() if torch.is_tensor(value) else value)
        for kind in ('lookup', 'text'):
            n = totals.pop(f'n_{kind}', 0)
            for key in (f'kl_{kind}', f'ce_{kind}'):
                if n:
                    totals[key] = totals[key] / n
        norm = torch.nn.utils.clip_grad_norm_(parameters, s['grad_clip'])
        finite = bool(torch.isfinite(norm))
        if finite:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return {**totals, 'grad_norm': norm, 'lr': run.lr(s['lr']), 'skipped': not finite}

    def evaluate():
        return text_scores(run, base, gated, s['budget'], ('gate',) if s['fold'] else POLICIES)

    return run, gated, run.loop(train_step, evaluate, save, max_steps)


def restore_gates(model, state, parts=('retention', 'fold')):
    """Load the gates, and the fold-ins when the model has them, from a checkpoint."""
    for i in gates(model):
        for part in parts:
            module, prefix = getattr(model.layers[i].mixer, part), f'layers.{i}.self_attn.{part}.'
            if module is not None:
                module.load_state_dict({k[len(prefix):]: v for k, v in state['model'].items() if k.startswith(prefix)})


def score(config: Dict, variant: str, donor=None, transferred=None, tokenizer=None, budgets=None) -> Dict:
    """Recall and text scores of a finished variant at its budget (or several), for both policies and the full cache."""
    s = settings_for(config, variant)
    run = Run(config, f'score_{variant}', s, donor)
    base, gated = build(run, transferred)
    path = run.output / variant / 'final.pt'
    trained = path.exists()
    if trained:
        restore_gates(gated, read_hybrid(path))
    base.set_compiled(False)                                   # every chunk and probe length would recompile
    gated.set_compiled(False)
    tokenizer = tokenizer or load_tokenizer(DONOR_REPO)
    filler = torch.cat([ids.flatten() for ids, _ in run.validation]).tolist()
    probes = {d: recall_probes(tokenizer, filler, d, s['probes']) for d in s['distances']}
    result = {'variant': variant, 'trained': trained, 'kept': list(s['keep']), 'chunk': s['chunk'],
              'power': s['power'], 'window': s['window'], 'rows': []}

    def measure(policy, budget, scores):
        with Cache(gated, budget, policy):
            recall = {str(d): streamed_recall(run, gated, p, s['chunk']) for d, p in probes.items()}
        result['rows'].append({'policy': policy if budget else 'full', 'budget': budget, 'recall': recall, **scores})
        run.log('score', policy=policy if budget else 'full', budget=budget, **scores,
                **{f'exact_{d}': r['exact'] for d, r in recall.items()})
    for n, budget in enumerate(budgets or [s['budget']]):
        text = text_scores(run, base, gated, budget)
        if n == 0:
            measure('gate', 0, {'ce': text['ce_full'], 'kl_donor': text['kl_full']})
        for policy in ('recent', 'sink', 'gate') if trained else ('recent', 'sink'):
            measure(policy, budget, {'ce': text[f'ce_{policy}'], 'kl_ungated': text[f'kl_{policy}']})
    (run.directory / 'score.json').write_text(json.dumps(result, indent=1) + '\n')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('train', 'score'))
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--variant', required=True)
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--budgets', type=int, nargs='+', help='score: budgets to test (default: the variant\'s own)')
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.command == 'train':
        train(config, args.variant, max_steps=args.max_steps)
    else:
        score(config, args.variant, budgets=args.budgets)


if __name__ == '__main__':
    main()
