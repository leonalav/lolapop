"""The training loop shared by every trainer: schedule, logging, checkpoints and resume."""
from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time

import torch
import yaml

from ..config import Config, config_hash
from ..gates import commit

PEAK_LIMIT_GIB = 22.0


def length_batches(lengths, batch_size: int, seed: int, epoch: int) -> list[list[int]]:
    """Every index once per epoch, in batches of similar length and random order."""
    rng = random.Random(f'{seed}-{epoch}')
    order = list(range(len(lengths)))
    rng.shuffle(order)
    pool, batches = 50 * batch_size, []
    for start in range(0, len(order), pool):
        part = sorted(order[start:start + pool], key=lengths.__getitem__)
        batches += [part[i:i + batch_size] for i in range(0, len(part), batch_size)]
    rng.shuffle(batches)
    return batches


class EpochBatches:
    """``batches(step)`` gives the indices of any step, so a resumed run sees the same data."""

    def __init__(self, lengths, batch_size, seed, epochs):
        self.args, self.epoch, self.current = (lengths, batch_size, seed), None, None
        self.per_epoch = math.ceil(len(lengths) / batch_size)
        self.total = epochs * self.per_epoch

    def __call__(self, step):
        epoch, index = divmod(step, self.per_epoch)
        if epoch != self.epoch:
            self.epoch, self.current = epoch, length_batches(*self.args, epoch)
        return self.current[index]


def start_run(config: Config, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.yaml').write_text(yaml.safe_dump(asdict(config), sort_keys=False))
    (out / 'commit.txt').write_text(f'{commit()} config {config_hash(config)} seed {config.seed}\n')


def trainable_state(modules: dict) -> dict:
    return {name: {k: p.detach().cpu() for k, p in m.named_parameters() if p.requires_grad} for name, m in modules.items()}


def load_trainable(modules: dict, state: dict) -> None:
    for name, module in modules.items():
        parameters = {k: p for k, p in module.named_parameters() if p.requires_grad}
        if parameters.keys() != state[name].keys():
            raise ValueError(f'{name}: checkpoint does not match the model')
        with torch.no_grad():
            for k, p in parameters.items():
                p.copy_(state[name][k])


def save_atomic(path: Path, state) -> None:
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def fit(config: Config, out: Path, modules: dict, batches: EpochBatches, loss_fn, name: str = 'train',
        lr: float | None = None, log_every: int = 25) -> list[float]:
    """Train the trainable parameters of ``modules``. ``loss_fn(step, indices) -> (loss, tokens)``.

    Resumes from <out>/<name>.ckpt when it exists. -> the logged losses. Data order does not depend on resuming.
    """
    t, lr = config.train, lr or config.train.lr
    parameters = [p for m in modules.values() for p in m.parameters() if p.requires_grad]
    decay = [p for p in parameters if p.ndim >= 2]
    optimizer = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.01},
                                   {'params': [p for p in parameters if p.ndim < 2], 'weight_decay': 0.0}], lr=lr)
    total = min(batches.total // t.grad_accum, t.max_steps or batches.total)
    warmup = max(1, round(t.warmup_ratio * total))
    path, step, losses = out / f'{name}.ckpt', 0, []
    if path.exists():
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['config'] != config_hash(config):
            raise ValueError(f'{path} was made with another config; move it away to start over')
        load_trainable(modules, state['modules'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        torch.cuda.set_rng_state(state['cuda_rng'])
        step = state['step']
        print(f'{name}: resumed at step {step}', flush=True)
    torch.cuda.reset_peak_memory_stats()
    saved = logged = time.monotonic()
    sums, count, tokens = torch.zeros((), device='cuda'), 0, 0
    with open(out / 'train_log.jsonl', 'a') as log:
        while step < total:
            scale = min(1.0, (step + 1) / warmup)
            if step >= warmup:
                scale = 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
            for group in optimizer.param_groups:
                group['lr'] = lr * scale
            for micro in range(t.grad_accum):
                with torch.autocast('cuda', torch.bfloat16):
                    loss, used = loss_fn(step, batches(step * t.grad_accum + micro))
                (loss / t.grad_accum).backward()
                sums += loss.detach()
                count, tokens = count + 1, tokens + used
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % log_every == 0 or step == total:
                value, now = float(sums) / count, time.monotonic()
                if not math.isfinite(value):
                    raise FloatingPointError(f'{name}: loss is {value} at step {step}')
                row = {'phase': name, 'step': step, 'total': total, 'loss': value, 'grad_norm': float(norm),
                       'lr': lr * scale, 'tokens_per_s': tokens / (now - logged),
                       'peak_gib': torch.cuda.max_memory_allocated() / 2 ** 30}
                log.write(json.dumps(row) + '\n')
                log.flush()
                print(json.dumps(row), flush=True)
                losses.append(value)
                sums.zero_()
                count, tokens, logged = 0, 0, now
                if row['peak_gib'] > PEAK_LIMIT_GIB:
                    raise MemoryError(f"peak {row['peak_gib']:.1f} GiB is over the {PEAK_LIMIT_GIB} GiB limit")
            if time.monotonic() - saved > 60 * t.checkpoint_minutes and step < total:
                save_atomic(path, {'modules': trainable_state(modules), 'optimizer': optimizer.state_dict(), 'step': step,
                                   'config': config_hash(config), 'rng': torch.get_rng_state(),
                                   'cuda_rng': torch.cuda.get_rng_state()})
                saved = time.monotonic()
    with open(out / 'peak_mem.txt', 'a') as file:
        file.write(f'{name} {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB\n')
    path.unlink(missing_ok=True)
    return losses
