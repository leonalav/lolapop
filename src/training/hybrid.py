"""Attention -> Gated DeltaNet conversion of the Qwen3.5 donor: transfer, sensitivity, distillation.

    python -m src.training.hybrid transfer    --config configs/l4_qwen35.yaml
    python -m src.training.hybrid sensitivity --config configs/l4_qwen35.yaml
    python -m src.training.hybrid distill     --config configs/l4_qwen35.yaml --variant all_loop
    python -m src.training.hybrid recall      --config configs/l4_qwen35.yaml

transfer     Only the new mixers train. Each one receives the donor's own input to the attention layer it
             will replace and matches that layer's output (``losses.transfer_loss``). Layers are independent.
sensitivity  Held-out CE and KL to the donor with each attention layer replaced alone, then cumulatively
             from the least to the most harmful. No training.
distill      The converted model, initialised from the donor plus the transferred mixers, against the donor:
             KL over the full vocabulary + lambda_hidden x relative layer-output error + the top-gain penalty
             lambda_gain x relu(top gain - target)^2 on the looped core. ``loop_iters: 1`` is the no-loop
             control: same model, data and budget; the loop gain is never used. Looped runs can give steps
             with 2+ iterations their own loss (``lambda_kl_loop``, ``lambda_ce_loop``: real next tokens) and
             drop the layer-output error inside the core (``hidden_in_core: false``); ``single_pass: true`` is
             the control for that: same draws and losses, one iteration. ``start_from`` continues from another
             run's final weights with a new optimizer and loop gain ``gain_init``. The embedding/head stays
             frozen and is shared with the donor, as are the layers before the first converted one.
recall       Facts stated up to 8K tokens earlier, looked up by name: what held-out CE does not show about
             removing K/V caches.

Transfer and distillation resume from their newest checkpoint; metrics go to <output>/logs/*.jsonl.
With a ``hub`` section in the config, both also upload checkpoints and logs in the background, and a run
with no local state continues from its Hub copy (or is skipped if it already finished there).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import time
from typing import Dict, List

import torch

from ..convert.qwen35 import (attention_layers, convert, delta_init, layers_to_convert, load_donor, read_hybrid,
                              replace_attention, save_hybrid)
from ..data.dataset import load_manifest, parse_count
from ..models.hybrid import GatedDeltaNet, top_gain
from . import schedule
from .distill import TrainStream, fixed_windows
from .hub import make_hub
from .losses import shared_head_kl, transfer_loss

TRAIN = dict(device='cuda', precision='bf16', compiled=True, seq_len=2048, micro_batch=2, tokens_per_step=32768,
             grad_clip=1.0, warmup_fraction=0.05, min_lr_ratio=0.1, weight_decay=0.01, seed=42, log_every=10,
             eval_every=100, eval_sequences=32, checkpoint_minutes=15.0, head_chunk=512)
TRANSFER = dict(tokens='20M', lr=1e-3, micro_batch=4, weight_decay=0.0, init='neighbour')
DISTILL = dict(tokens='10M', lr=2e-5, lr_new=2e-4, lr_loop=3e-3, keep=[], loop_iters=4, grad_steps=2,
               lambda_hidden=1.0, lambda_ce=0.0, lambda_gain=1.0, gain_target=0.9, gain_every=4, gain_tokens=512,
               gain_rounds=2, gain_init=0.0, lambda_kl_loop=None, lambda_ce_loop=None, hidden_in_core=True,
               single_pass=False, start_from=None)


def load_config(path) -> Dict:
    import yaml
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


def settings_for(config: Dict, command: str, variant: str = None) -> Dict:
    s = {**TRAIN, **(config.get('train') or {}), **(TRANSFER if command == 'transfer' else DISTILL),
         **(config.get(command) or {})}
    if variant is not None:
        variants = config.get('variants') or {}
        if variant not in variants:
            raise ValueError(f'unknown variant {variant!r}; choose from {sorted(variants)}')
        s.update(variants[variant] or {})
    s['tokens'] = parse_count(s['tokens'])
    if s['tokens_per_step'] % (s['micro_batch'] * s['seq_len']):
        raise ValueError('tokens_per_step must be a multiple of micro_batch * seq_len')
    s['accum'] = s['tokens_per_step'] // (s['micro_batch'] * s['seq_len'])
    return s


class Run:
    """Donor, data, logging, checkpoint timing and the stop signal, shared by the three commands."""

    def __init__(self, config: Dict, name: str, settings: Dict, donor=None):
        self.config, self.name, self.s = config, name, settings
        self.device = torch.device(settings['device'])
        self.output = Path(config['run']['output_dir'])
        self.directory = self.output / name
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.output / 'logs').mkdir(parents=True, exist_ok=True)
        self.log_path = self.output / 'logs' / f'{name}.jsonl'
        if self.device.type == 'cuda':
            torch.backends.cuda.matmul.allow_tf32 = True
        loop = (config.get('model') or {}).get('loop', [12, 16])
        if donor is None:
            donor_config, tensors, _ = load_donor()
            donor, _ = convert(donor_config, tensors, tuple(loop) if loop else None, dtype=self.dtype)
        self.donor = donor.to(self.device).eval().requires_grad_(False)
        self.donor.set_compiled(settings['compiled'] and self.device.type == 'cuda')
        manifest = config['data']['manifest']
        self.data = TrainStream(manifest, settings['seq_len'], settings['seed'])
        self.data_hash = load_manifest(manifest, verify_bins=False)['data_hash']
        self.validation = fixed_windows(manifest, 'validation', settings['seq_len'], settings['eval_sequences'],
                                        settings['micro_batch'])
        self.step = self.tokens = 0
        self.elapsed, self.saved, self.stop = 0.0, time.time(), False
        self.hub = None

    @property
    def dtype(self):
        return torch.bfloat16 if self.s['precision'] == 'bf16' and self.device.type == 'cuda' else torch.float32

    def autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.dtype == torch.bfloat16)

    def batch(self):
        ids, labels = self.data.next_batch(self.s['micro_batch'])
        return ids.to(self.device, non_blocking=True), labels.to(self.device, non_blocking=True)

    def log(self, event, **values):
        record = {'event': event, 'step': self.step, 'tokens': self.tokens, **values}
        with self.log_path.open('a', encoding='utf-8') as file:
            file.write(json.dumps(record, default=float) + '\n')
        print(json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in record.items()}, default=float),
              flush=True)

    def lr(self, peak):
        return schedule.lr_at(self.tokens, self.s['tokens'], peak, self.s['warmup_fraction'], self.s['min_lr_ratio'])

    def progress(self):
        return {'step': self.step, 'tokens': self.tokens, 'elapsed': self.elapsed, 'data': self.data.state(),
                'settings': {k: v for k, v in self.s.items()}}

    def restore(self, progress):
        if progress['data']['data_hash'] != self.data_hash:
            raise ValueError('checkpoint belongs to a different data manifest')
        self.step, self.tokens, self.elapsed = progress['step'], progress['tokens'], progress['elapsed']
        self.data = TrainStream(self.config['data']['manifest'], self.s['seq_len'], progress['data']['seed'],
                                progress['data']['cursor'], progress['data']['epoch'])

    def connect_hub(self, api=None):
        """Start Hub sync (if configured) and fetch this run's newest state when none exists locally.
        -> True when the run has already finished."""
        self.hub = make_hub(self.config, log=self.log, api=api)
        local = [self.directory / name for name in ('final.pt', 'latest.pt')]
        if self.hub is not None and not any(path.exists() for path in local) \
                and self.config['hub'].get('resume_from_hub', True):
            fetched = self.hub.fetch_latest(self.name, self.directory)
            if fetched is not None:
                if not self.log_path.exists():       # keep the earlier metrics: the log is re-uploaded whole
                    from huggingface_hub import hf_hub_download
                    remote = f'{self.hub.prefix}logs/{self.log_path.name}'
                    shutil.copyfile(hf_hub_download(self.hub.repo_id, remote), self.log_path)
                self.log('hub_fetch', file=fetched.name)
        return local[0].exists()

    def upload(self, filename, wait_seconds=None):
        """Queue a checkpoint and the log. The upload reads a hard link, because ``latest.pt`` is replaced by
        the next save and removed at the end of the run."""
        if self.hub is None:
            return
        staging = self.directory / '.upload'
        pending = self.hub.pending()
        for old in staging.glob('*/*.pt'):
            if old.resolve() not in pending:
                shutil.rmtree(old.parent)
        target = staging / f'{self.step:07d}_{filename[:-3]}' / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.unlink(missing_ok=True)
        os.link(self.directory / filename, target)
        self.hub.submit(self.name, target, self.step, self.tokens, final=filename == 'final.pt',
                        log_file=self.log_path)
        if wait_seconds is not None:
            if self.hub.wait(wait_seconds):
                shutil.rmtree(staging, ignore_errors=True)
            else:
                self.log('hub_wait_timeout', seconds=wait_seconds)

    def loop(self, train_step, evaluate, save, max_steps=None):
        def on_signal(*_):
            self.stop = True
        handlers = {sig: signal.signal(sig, on_signal) for sig in (signal.SIGTERM, signal.SIGINT)}
        done = 0
        try:
            if self.step == 0:
                self.log('eval', **evaluate())
            while self.tokens < self.s['tokens'] and (max_steps is None or done < max_steps):
                started = time.perf_counter()
                metrics = train_step()
                if self.device.type == 'cuda':
                    torch.cuda.synchronize()
                seconds = time.perf_counter() - started
                self.step += 1
                done += 1
                self.tokens += self.s['tokens_per_step']
                self.elapsed += seconds
                if self.step % self.s['log_every'] == 0 or done == 1:
                    peak = torch.cuda.max_memory_allocated() / 2**30 if self.device.type == 'cuda' else 0.
                    self.log('train', tokens_per_second=self.s['tokens_per_step'] / seconds, gpu_memory_gb=peak,
                             **{k: float(v) for k, v in metrics.items()})
                finished = self.tokens >= self.s['tokens']
                if self.step % self.s['eval_every'] == 0 and not finished:
                    self.log('eval', **evaluate())
                if self.stop or (not finished and time.time() - self.saved > 60 * self.s['checkpoint_minutes']):
                    save('latest.pt')
                    self.saved = time.time()
                    if self.hub is not None and not self.stop and self.hub.due():
                        self.upload('latest.pt')
                if self.stop:
                    self.log('stopped')
                    self.upload('latest.pt', wait_seconds=300)
                    return None
            if self.tokens < self.s['tokens']:
                return None
            result = evaluate()
            self.log('eval', final=True, **result)
            save('final.pt')
            (self.directory / 'latest.pt').unlink(missing_ok=True)
            self.upload('final.pt', wait_seconds=1800)
            return result
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


# ------------------------------------------------------------------ evaluation

@torch.no_grad()
def compare(run: Run, models: Dict[str, tuple], windows=None) -> Dict[str, Dict]:
    """{name: (model, iters)} -> {name: {ce, kl, agreement, residual}} on held-out windows, all against the donor."""
    totals = {name: [0., 0., 0., 0.] for name in models}
    count = donor_ce = 0.
    for ids, labels in (run.validation if windows is None else windows):
        ids, labels = ids.to(run.device), labels.to(run.device)
        with run.autocast():
            target = run.donor(ids)['hidden']
            weight = run.donor.embed_tokens.weight
            donor_ce += float(shared_head_kl(target, target, weight, labels, chunk=run.s['head_chunk'])[1])
            for name, (model, iters) in models.items():
                out = model(ids, iters=iters)
                _, ce, kl, agree = shared_head_kl(out['hidden'], target, weight, labels, chunk=run.s['head_chunk'])
                residual = 0. if out['residual'] is None else float(out['residual'].mean()) * int((labels != -100).sum())
                for i, value in enumerate((ce, kl, agree, residual)):
                    totals[name][i] += float(value)
        count += int((labels != -100).sum())
    result = {name: {'ce': t[0] / count, 'kl': t[1] / count, 'agreement': t[2] / count, 'residual': t[3] / count}
              for name, t in totals.items()}
    result['donor'] = {'ce': donor_ce / count}
    return result


# ------------------------------------------------------------------ transfer

def capture_attention(run: Run, ids, layers: List[int]):
    """The donor's mixer input, residual input and mixer output at each attention layer."""
    captured, hooks = {}, []
    for i in layers:
        block = run.donor.layers[i]

        def hook(module, args, output, i=i):
            captured.setdefault(i, {}).update(x=args[0].detach(), target=output[0].detach())

        def before(module, args, i=i):
            captured.setdefault(i, {})['h'] = args[0].detach()
        hooks += [block.mixer.register_forward_hook(hook), block.register_forward_pre_hook(before)]
    try:
        with torch.no_grad(), run.autocast():
            run.donor(ids)
    finally:
        for handle in hooks:
            handle.remove()
    return captured


def new_mixers(run: Run, layers, init) -> Dict[int, GatedDeltaNet]:
    """``init``: one ``delta_init`` name, or {layer: name, 'default': name}."""
    donor32 = run.donor
    if isinstance(init, dict):
        choose = {i: init.get(i, init.get('default', 'neighbour')) for i in layers}
    else:
        choose = {i: init for i in layers}
    mixers = {}
    for i in layers:
        mixers[i] = delta_init(donor32, i, choose[i]).float().requires_grad_(True)
        mixers[i].compiled = donor32.layers[0].mixer.compiled
    return mixers


def transfer(config: Dict, donor=None, max_steps=None, overrides: Dict = None, name='transfer', hub_api=None):
    s = {**settings_for(config, 'transfer'), **(overrides or {})}
    run = Run(config, name, s, donor)
    finished = run.connect_hub(hub_api)
    layers = attention_layers(run.donor)
    mixers = new_mixers(run, layers, s['init'])
    optimizer = torch.optim.AdamW([{'params': list(m.parameters())} for m in mixers.values()], lr=s['lr'],
                                  betas=(0.9, 0.95), weight_decay=s['weight_decay'], fused=run.device.type == 'cuda')

    def save(filename):
        torch.save({'mixers': {i: m.state_dict() for i, m in mixers.items()}, 'progress': run.progress(),
                    **({'optimizer': optimizer.state_dict()} if filename == 'latest.pt' else {})},
                   run.directory / (filename + '.tmp'))
        (run.directory / (filename + '.tmp')).replace(run.directory / filename)

    latest = run.directory / 'latest.pt'
    if finished:
        run.log('already_finished')
        return run, load_transferred(run, run.directory / 'final.pt'), None
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=True)
        for i, weights in state['mixers'].items():
            mixers[i].load_state_dict(weights)
        optimizer.load_state_dict(state['optimizer'])
        run.restore(state['progress'])

    def errors(ids):
        captured = capture_attention(run, ids, layers)
        result = {}
        for i in layers:
            c = captured[i]
            with run.autocast():
                predicted, _ = mixers[i](c['x'])
            result[i] = transfer_loss(predicted, c['target'], c['h'])
        return result

    def train_step():
        totals = {i: 0. for i in layers}
        for group in optimizer.param_groups:
            group['lr'] = run.lr(s['lr'])
        for _ in range(s['accum']):
            losses = errors(run.batch()[0])
            (sum(losses.values()) / s['accum']).backward()
            for i, value in losses.items():
                totals[i] = totals[i] + value.detach() / s['accum']
        for m in mixers.values():                       # independent problems: clip each on its own
            torch.nn.utils.clip_grad_norm_(m.parameters(), s['grad_clip'])
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return {f'error{i}': v for i, v in totals.items()} | {'lr': run.lr(s['lr'])}

    @torch.no_grad()
    def evaluate():
        total = {i: 0. for i in layers}
        for ids, _ in run.validation:
            for i, value in errors(ids.to(run.device)).items():
                total[i] += float(value) / len(run.validation)
        return {f'error{i}': v for i, v in total.items()} | {'mean_error': sum(total.values()) / len(total)}

    return run, mixers, run.loop(train_step, evaluate, save, max_steps)


def load_transferred(run: Run, path=None) -> Dict[int, GatedDeltaNet]:
    path = Path(path or run.output / 'transfer' / 'final.pt')
    state = torch.load(path, map_location='cpu', weights_only=True)
    mixers = new_mixers(run, sorted(state['mixers']), 'neighbour')
    for i, mixer in mixers.items():
        mixer.load_state_dict(state['mixers'][i])
    return mixers


# ------------------------------------------------------------------ sensitivity

def sensitivity(config: Dict, donor=None) -> Dict:
    run = Run(config, 'sensitivity', settings_for(config, 'distill'), donor)
    mixers = load_transferred(run)
    single = compare(run, {str(i): (replace_attention(run.donor, {i: m}), 1) for i, m in mixers.items()})
    order = sorted(mixers, key=lambda i: single[str(i)]['kl'])
    cumulative = compare(run, {'+'.join(map(str, order[:n])):
                               (replace_attention(run.donor, {i: mixers[i] for i in order[:n]}), 1)
                               for n in range(2, len(order) + 1)})
    result = {'donor_ce': single.pop('donor')['ce'], 'single': single, 'order_least_harmful_first': order,
              'cumulative': {k: v for k, v in cumulative.items() if k != 'donor'},
              'validation_sequences': run.s['eval_sequences'], 'seq_len': run.s['seq_len']}
    run.log('sensitivity', **result)
    (run.directory / 'sensitivity.json').write_text(json.dumps(result, indent=1) + '\n')
    return result


# ------------------------------------------------------------------ long-range recall

def recall_probes(tokenizer, filler, distance: int, count: int, facts: int = 4, seed: int = 0):
    """Key-value recall across ``distance`` tokens of real text. -> list of (ids, first answer position).

    ``facts`` statements "The access code for <name> is <5 digits>." come first, then ``distance`` held-out
    tokens, then the statement for one of the names again up to its code. Several facts make it a lookup:
    repeating the latest code scores about 1/facts. The codes are random, so nothing is known beforehand.
    """
    from ..data.recall import NAMES
    rng = random.Random(seed + distance)
    probes = []
    for _ in range(count):
        names = rng.sample(sorted(set(NAMES)), facts)
        codes = [''.join(rng.choice('0123456789') for _ in range(5)) for _ in names]
        asked = rng.randrange(facts)
        start = rng.randrange(0, len(filler) - distance)
        head = tokenizer.encode(' '.join(f'The access code for {n} is {c}.' for n, c in zip(names, codes)) + '\n\n')
        question = tokenizer.encode(f'\n\nThe access code for {names[asked]} is')
        answer = tokenizer.encode(f' {codes[asked]}')
        ids = [int(t) for part in (head, filler[start:start + distance], question, answer) for t in part]
        probes.append((ids, len(ids) - len(answer)))
    return probes


@torch.no_grad()
def recall_accuracy(run: Run, model, iters: int, probes) -> Dict:
    """Teacher-forced: the share of probes whose every answer token is the argmax, and per-token accuracy."""
    exact = right = total = 0
    for ids, start in probes:
        ids = torch.tensor([ids], device=run.device)
        with run.autocast():
            hidden = model(ids, iters=iters)['hidden'][0, start - 1:-1]
            predicted = torch.nn.functional.linear(hidden, run.donor.embed_tokens.weight).argmax(-1)
        hits = predicted == ids[0, start:]
        exact += bool(hits.all())
        right += int(hits.sum())
        total += hits.numel()
    return {'exact': exact / len(probes), 'token': right / total}


def recall(config: Dict, donor=None, distances=(256, 1024, 4096, 8192), count: int = 50, tokenizer=None) -> Dict:
    """Long-range recall of the donor, the converted model before distillation and every finished variant."""
    from ..convert.qwen35 import DONOR_REPO, load_hybrid
    from ..data.tokenizer import load_tokenizer
    run = Run(config, 'recall', settings_for(config, 'distill'), donor)
    tokenizer = tokenizer or load_tokenizer(DONOR_REPO)
    filler = torch.cat([ids.flatten() for ids, _ in run.validation]).tolist()
    probes = {d: recall_probes(tokenizer, filler, d, count) for d in distances}
    mixers = load_transferred(run)
    result = {'probes_per_distance': count, 'facts': 4}

    def measure(name, model, iters):
        model.set_compiled(False)                # every probe length would recompile
        result[name] = {str(d): recall_accuracy(run, model, iters, p) for d, p in probes.items()}
        run.log('recall', model=name, **{f'exact_{d}': v['exact'] for d, v in result[name].items()})
    measure('donor', run.donor, 1)
    measure('converted, before distillation', replace_attention(run.donor, mixers), 1)
    for variant, overrides in (config.get('variants') or {}).items():
        path = run.output / variant / 'final.pt'
        if path.exists() and donor is None:
            model, _ = load_hybrid(path, device=run.device)
            for iters in sorted({1, settings_for(config, 'distill', variant)['loop_iters']}):
                measure(f'{variant} @{iters}', model, iters)
            del model
    (run.directory / 'recall.json').write_text(json.dumps(result, indent=1) + '\n')
    return result


# ------------------------------------------------------------------ distillation

def build_student(run: Run, keep: List[int], transferred=None):
    """Donor copy (fp32, trainable) with transferred mixers in place of the attention layers not in ``keep``.
    The embedding/head and every layer before the first converted one stay the donor's own tensors."""
    layers = layers_to_convert(run.donor, keep)
    mixers = load_transferred(run, transferred)
    converted = replace_attention(run.donor, {i: mixers[i] for i in layers})
    first = min([*layers, run.donor.config.loop_start if run.donor.config.has_loop else math.inf])
    for i in range(first, len(converted.layers)):
        block = copy.deepcopy(converted.layers[i]).float().requires_grad_(True)
        converted.layers[i] = block                      # replace_attention made this list its own
    converted.norm = copy.deepcopy(converted.norm).float().requires_grad_(True)
    if converted.config.has_loop:
        converted.loop_gain = torch.nn.Parameter(torch.zeros_like(run.donor.loop_gain, dtype=torch.float32))
    return converted, layers, first


def load_start(run: Run, student, name: str, shared, converted):
    """Copy the final weights of run ``name`` (local or on the Hub) into ``student``, except the loop gain."""
    path = run.output / name / 'final.pt'
    if not path.exists() and run.hub is not None:
        run.hub.fetch_latest(name, path.parent)
    if not path.exists():
        raise FileNotFoundError(f'start_from: {path} does not exist (is {name!r} finished?)')
    state = read_hybrid(path)
    if list(state['converted_layers']) != list(converted):
        raise ValueError(f'start_from: {name!r} converted layers {state["converted_layers"]}, this run {converted}')
    weights = {k: v for k, v in state['model'].items() if k != 'loop_gain'}
    missing = set(student.load_state_dict(weights, strict=False).missing_keys) - {'loop_gain'}
    if missing != set(shared):
        raise ValueError(f'start_from: {name!r} does not fit this variant: {sorted(missing ^ set(shared))[:4]}')


def distill(config: Dict, variant: str, donor=None, max_steps=None, transferred=None, hub_api=None):
    s = settings_for(config, 'distill', variant)
    run = Run(config, variant, s, donor)
    if run.connect_hub(hub_api):
        run.log('already_finished')
        return run, None, None
    student, converted, first = build_student(run, s['keep'], transferred)
    student.train()
    draws = student.config.has_loop and s['loop_iters'] > 1      # steps draw an iteration count
    looped = draws and not s['single_pass']
    if looped and s['gain_init']:
        limit = student.config.loop_gain_max
        with torch.no_grad():
            student.loop_gain.fill_(limit * math.atanh(s['gain_init'] / limit))
    if student.config.has_loop and not looped:
        student.loop_gain.requires_grad_(False)
    new = {id(p) for i in converted for p in student.layers[i].mixer.parameters()}
    groups = {}
    for name, p in student.named_parameters():
        if p.requires_grad:
            peak = s['lr_loop'] if name == 'loop_gain' else s['lr_new'] if id(p) in new else s['lr']
            decay = s['weight_decay'] if p.ndim >= 2 and name != 'loop_gain' else 0.0
            groups.setdefault((peak, decay), []).append(p)
    optimizer = torch.optim.AdamW([{'params': ps, 'lr': peak, 'peak': peak, 'weight_decay': decay}
                                   for (peak, decay), ps in groups.items()],
                                  betas=(0.9, 0.95), fused=run.device.type == 'cuda')
    trainable = [p for group in optimizer.param_groups for p in group['params']]
    shared = [k for k in student.state_dict() if k.startswith('embed_tokens.')
              or any(k.startswith(f'layers.{i}.') for i in range(first))]
    rng = random.Random(s['seed'])

    def save(filename):
        extra = {'progress': run.progress(), 'converted_layers': converted, 'variant': variant}
        if filename == 'latest.pt':
            extra.update(optimizer=optimizer.state_dict(), rng=rng.getstate())
        save_hybrid(run.directory / filename, student, skip=shared, **extra)

    latest = run.directory / 'latest.pt'
    if latest.exists():
        state = read_hybrid(latest)
        missing = student.load_state_dict(state['model'], strict=False).missing_keys
        if sorted(missing) != sorted(shared):
            raise ValueError(f'checkpoint does not fit this variant: {missing[:4]}')
        optimizer.load_state_dict(state['optimizer'])
        version, internal, gauss = state['rng']
        rng.setstate((version, tuple(internal), gauss))
        run.restore(state['progress'])
    elif s['start_from']:
        load_start(run, student, s['start_from'], shared, converted)
    run.log('start', variant=variant, converted=converted, kept=list(s['keep']), first_trained_layer=first,
            trainable=sum(p.numel() for p in trainable), loop=looped)
    core = range(student.config.loop_start, student.config.loop_end) if student.config.has_loop else ()
    matched = [i for i in range(first, len(student.layers)) if s['hidden_in_core'] or i not in core]
    last_gain = {}

    def train_step():
        totals = {}

        def add(key, value):
            totals[key] = totals.get(key, 0.) + value.detach() / s['accum']
        for group in optimizer.param_groups:
            group['lr'] = run.lr(group['peak'])
        drawn = rng.randint(1, s['loop_iters']) if draws else 1
        iters = drawn if looped else 1
        kl_weight, ce_weight = 1., s['lambda_ce']
        if drawn > 1:
            kl_weight = kl_weight if s['lambda_kl_loop'] is None else s['lambda_kl_loop']
            ce_weight = ce_weight if s['lambda_ce_loop'] is None else s['lambda_ce_loop']
        out = None
        for _ in range(s['accum']):
            ids, labels = run.batch()
            tokens = ids.numel()
            with run.autocast():
                targets = {}
                with torch.no_grad():
                    teacher = run.donor(ids, record=targets)['hidden']
                    start = targets[first - 1] if first else torch.nn.functional.embedding(
                        ids, run.donor.embed_tokens.weight).float()
                record = {}
                out = student(ids, iters=iters, grad_steps=s['grad_steps'], record=record, prefix=(first, start))
                loss, ce, kl, agree = shared_head_kl(out['hidden'], teacher, run.donor.embed_tokens.weight, labels,
                                                     kl_weight / tokens, ce_weight / tokens, s['head_chunk'])
            hidden = torch.stack([((record[i].float() - targets[i].float()).pow(2).sum(-1)
                                   / targets[i].float().pow(2).sum(-1).clamp_min(1e-12)).mean()
                                  for i in matched]).mean()
            ((loss + s['lambda_hidden'] * hidden) / s['accum']).backward()
            for key, value in (('kl', kl / tokens), ('ce', ce / tokens), ('agreement', agree / tokens),
                               ('hidden', hidden)):
                add(key, value)
        if looped and run.step % s['gain_every'] == 0:
            x, u = (out[k][:1, :s['gain_tokens']] for k in ('x', 'u'))
            gain = top_gain(student, x, u, rounds=s['gain_rounds'])     # fp32: outside autocast
            penalty = s['lambda_gain'] * torch.relu(gain - s['gain_target']).pow(2).mean()
            if penalty.requires_grad:
                penalty.backward()
            last_gain['top_gain'] = gain.detach().max()   # measured every gain_every steps, logged at any step
        norm = torch.nn.utils.clip_grad_norm_(trainable, s['grad_clip'])
        finite = bool(torch.isfinite(norm))
        if finite:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        metrics = {**totals, **last_gain, 'grad_norm': norm, 'lr': run.lr(s['lr']), 'iters': iters, 'drawn': drawn, 'skipped': not finite}
        if looped:
            g = student.gain().detach().abs()
            metrics.update(gain_max=g.max(), gain_rms=g.pow(2).mean().sqrt())
            if out['residual'] is not None:
                metrics['residual'] = out['residual'].mean()
        return metrics

    def evaluate():
        student.eval()
        counts = sorted({1, s['loop_iters']}) if looped else [1]
        scores = compare(run, {f'iters{k}': (student, k) for k in counts})
        student.train()
        return {'donor_ce': scores['donor']['ce'],
                **{f'{key}_{name}': v for name in scores if name != 'donor' for key, v in scores[name].items()}}

    return run, student, run.loop(train_step, evaluate, save, max_steps)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('transfer', 'sensitivity', 'recall', 'distill'))
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--variant')
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--init', choices=('neighbour', 'attention', 'fresh'), help='transfer: mixer initialisation')
    parser.add_argument('--tokens', help='override the token budget, e.g. 2M')
    parser.add_argument('--name', default='transfer', help='transfer: output subdirectory')
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.command == 'transfer':
        overrides = {k: v for k, v in (('init', args.init), ('tokens', args.tokens and parse_count(args.tokens))) if v}
        transfer(config, max_steps=args.max_steps, overrides=overrides, name=args.name)
    elif args.command == 'sensitivity':
        sensitivity(config)
    elif args.command == 'recall':
        recall(config)
    else:
        if not args.variant:
            parser.error('distill needs --variant')
        if args.tokens:
            config['variants'][args.variant] = {**(config['variants'][args.variant] or {}), 'tokens': args.tokens}
        distill(config, args.variant, max_steps=args.max_steps)


if __name__ == '__main__':
    main()
