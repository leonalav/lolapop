"""The single Lolapop-EQ trainer: stages 1-3, resumable.

    python -m src.training.distill --config configs/l40s_6h.yaml --stage 1 --init checkpoints/converted_init.pt
    python -m src.training.distill --config configs/l40s_6h.yaml --stage 2   # continues from stage1/final.pt
    python -m src.training.distill --config configs/l40s_6h.yaml --stage 3

Stage 1  attention transfer: only mixers train; layer-local targets from the donor's own
         residual streams, L1 = Σ_i MSE(mix_i(n1_i(h_i)), attn_i) / Var(attn_i).
Stage 2  distillation + equilibrium: KL(teacher||student) on every supervised grad step
         (w_j ∝ j) + λ_ce CE + λ_fp fixed-point + γ Jacobian; n_solve curriculum 0 -> 8.
Stage 3  same loss with IF spikes enabled in FFNs in cumulative phases coda -> core -> prelude.

Each stage starts from the previous stage's final checkpoint (weights + data cursor, fresh
optimizer) and writes ``<output>/stage<k>/latest.pt`` every ``checkpoint_minutes`` and
``final.pt`` at the end. ``--resume auto`` continues an interrupted stage exactly.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional

import numpy as np
import torch

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.dataset import BinaryDataset, load_manifest, parse_count  # noqa: E402
from src.inference.checkpoints import load_checkpoint, read_checkpoint, save_checkpoint  # noqa: E402
from src.models.equilibrium import EquilibriumLM, count_parameters, step_weights, trace_floats  # noqa: E402
from src.training import schedule  # noqa: E402
from src.training.losses import fused_kl_ce, jacobian_fd, kl_ce_sums, stage1_loss, teacher_log_probs  # noqa: E402

PEAK_FLOPS = {'L40S': 362e12}
STAGE_DEFAULTS = {
    1: dict(lr=1e-3, warmup_fraction=0.05, weight_decay=0.0, trainable='mixers'),
    2: dict(lr=3e-4, warmup_fraction=0.02, weight_decay=0.1, trainable='all', grad_steps=2, solve_max=8,
            curriculum_fraction=0.5, lambda_ce=0.1, lambda_fp=0.1, gamma=0.5, gamma_start_fraction=0.2,
            gamma_every=4, gamma_boost=1.0, eval_iters=[1, 8]),
    3: dict(lr=1e-4, warmup_fraction=0.02, weight_decay=0.1, trainable='all', grad_steps=2, solve_max=8,
            curriculum_fraction=0.0, lambda_ce=0.1, lambda_fp=0.1, gamma=0.5, gamma_start_fraction=0.0,
            gamma_every=4, gamma_boost=1.0, eval_iters=[1, 8],
            spike_phases=[['coda'], ['coda', 'core'], ['coda', 'core', 'prelude']]),
}
TRAIN_DEFAULTS = dict(device='cuda', precision='bf16', micro_batch=16, seq_len=2048, tokens_per_step=131072,
                      kl_chunk=2048, grad_clip=1.0, min_lr_ratio=0.1, checkpoint_minutes=15.0,
                      eval_interval_steps=100, eval_sequences=64, log_interval_steps=10, seed=42,
                      temperature=1.0, kd_topk=0,          # distillation KL variant (losses.fused_kl_ce)
                      fused=True, cuda_graphs=True,
                      # robustness / continued training
                      checkpoint_steps=0, keep_checkpoints=3, max_bad_steps=3, max_rollbacks=3,
                      extend_lr_ratio=0.3, extend_warmup_fraction=0.02, shutdown_wait_seconds=60.0,
                      final_wait_minutes=30.0, after_checkpoint_cmd=None,
                      # [[regex on parameter name, LR multiplier], ...]; first match wins (e.g. grown blocks)
                      lr_scale=None,
                      # layer-wise distillation (stage 2/3): normalised MSE between prelude/coda block
                      # outputs and the donor's residual stream after the same donor layer
                      lambda_hidden=0.0, hidden_blocks=('prelude', 'coda'))
PREEMPTED_EXIT_CODE = 75   # EX_TEMPFAIL: state saved on SIGTERM/SIGINT; rerun to continue


# ----------------------------------------------------------------------------- config

def load_config(path) -> Dict:
    import yaml
    config = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    for key in ('run', 'data', 'teacher', 'train', 'stages'):
        config.setdefault(key, {})
    return config


def stage_settings(config: Dict, stage: int) -> Dict:
    settings = dict(TRAIN_DEFAULTS)
    settings.update(config.get('train', {}))
    settings.update(STAGE_DEFAULTS[stage])
    stages = config.get('stages', {})
    settings.update(stages.get(stage, stages.get(str(stage), {})) or {})
    settings['tokens'] = parse_count(settings['tokens'])
    if settings['tokens_per_step'] % (settings['micro_batch'] * settings['seq_len']):
        raise ValueError('tokens_per_step must be a multiple of micro_batch * seq_len')
    settings['grad_accum'] = settings['tokens_per_step'] // (settings['micro_batch'] * settings['seq_len'])
    return settings


# ----------------------------------------------------------------------------- data

class TrainStream:
    """Seeded permutation over packed training windows; the cursor is checkpointed.

    One permutation serves every stage, so stage k+1 continues where stage k stopped and
    no window repeats until the permutation is exhausted (then a new seeded epoch starts).
    """

    def __init__(self, manifest_path, seq_len: int, seed: int, cursor: int = 0, epoch: int = 0):
        manifest = load_manifest(manifest_path, verify_bins=False)
        self.manifest = manifest
        self.dataset = BinaryDataset(Path(manifest_path).parent / manifest['splits']['train']['bin'], seq_len,
                                     pad_id=manifest['eos_token_id'])
        self.seed, self.cursor, self.epoch = seed, cursor, epoch
        self._order = None

    def _permutation(self):
        if self._order is None:
            generator = torch.Generator().manual_seed(self.seed + 1000 * self.epoch)
            self._order = torch.randperm(len(self.dataset), generator=generator)
        return self._order

    def next_batch(self, batch_size: int):
        rows = []
        while len(rows) < batch_size:
            order = self._permutation()
            if self.cursor >= len(order):
                self.epoch, self.cursor, self._order = self.epoch + 1, 0, None
                continue
            rows.append(self.dataset[int(order[self.cursor])])
            self.cursor += 1
        return torch.stack([r[0] for r in rows]), torch.stack([r[1] for r in rows])

    def state(self):
        return {'cursor': self.cursor, 'epoch': self.epoch, 'seed': self.seed,
                'data_hash': self.manifest['data_hash']}


def fixed_windows(manifest_path, split: str, seq_len: int, count: int, batch_size: int):
    manifest = load_manifest(manifest_path, verify_bins=False)
    data = BinaryDataset(Path(manifest_path).parent / manifest['splits'][split]['bin'], seq_len,
                         pad_id=manifest['eos_token_id'])
    rows = [data[i] for i in range(min(count, len(data)))]
    return [(torch.stack([r[0] for r in rows[i:i + batch_size]]), torch.stack([r[1] for r in rows[i:i + batch_size]]))
            for i in range(0, len(rows), batch_size)]


# ----------------------------------------------------------------------------- model / teachers

def build_tiny_donor(vocab_size: int, layers: int = 6, hidden: int = 32, seed: int = 0):
    """In-memory random Llama for CPU smoke runs (no download). Used as donor and teacher."""
    import transformers
    torch.manual_seed(seed)
    config = transformers.LlamaConfig(hidden_size=hidden, intermediate_size=hidden * 2, num_attention_heads=2,
                                      num_key_value_heads=1, num_hidden_layers=layers, vocab_size=vocab_size,
                                      rms_norm_eps=1e-5, tie_word_embeddings=True, bos_token_id=0, eos_token_id=0,
                                      max_position_embeddings=4096)
    return transformers.LlamaForCausalLM(config).float().eval()


def hidden_match_loss(student: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Scale-free hidden-state distance: both streams RMS-normalised per token, then the difference
    standardised per channel by the target's spread, so the calibrated inject/f norm scales and the
    donor's massive-activation channels do not dominate. 0 when the directions match."""
    def unit(h):
        h = h.float()
        return h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    s, t = unit(student), unit(target.detach())
    spread = t.reshape(-1, t.shape[-1]).std(0).clamp_min(1e-3)
    return ((s - t) / spread).pow(2).mean()


def load_teacher(spec, device, dtype, cache: Dict):
    """spec: HF repo id, or 'tiny-random' (CPU smoke)."""
    from src.models.teacher import Teacher
    if spec in cache:
        return cache[spec]
    if spec == 'tiny-random':
        teacher = Teacher(model=cache['_tiny_donor'], dtype=torch.float32, device=device)
    else:
        teacher = Teacher(spec, dtype=dtype, device=device)
    cache[spec] = teacher
    return teacher


# ----------------------------------------------------------------------------- trainer

class DistillTrainer:
    def __init__(self, config: Dict, stage: int, model: EquilibriumLM, layer_map: Dict, output_dir,
                 teachers: Optional[Dict] = None, data_state: Optional[Dict] = None, settings: Optional[Dict] = None):
        self.config, self.stage = config, stage
        self.settings = settings or stage_settings(config, stage)
        s = self.settings
        self.device = torch.device(s['device'])
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        if self.device.type == 'cpu' and s['precision'] != 'fp32':
            raise ValueError('CPU runs use fp32')
        self.model = model.to(self.device)
        self.model.set_backend('fla' if self.device.type == 'cuda' else 'reference')
        # Compiled fused block path on CUDA (src/models/fused.py); eager modules elsewhere.
        self.model.set_fused(self.device.type == 'cuda' and s.get('fused', True))
        # No-grad fixed-point iterations replay captured CUDA graphs (bit-identical results).
        self.model.set_cuda_graphs(self.device.type == 'cuda' and s.get('fused', True) and s.get('cuda_graphs', True))
        if self.device.type == 'cuda':
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.layer_map = layer_map
        self.block_for_layer = {layer: f'{group}.{i}' for group in ('prelude', 'core', 'coda')
                                for i, layer in enumerate(layer_map[group])}
        # Stage-1 attention transfer only trains delta-rule mixers; softmax-attention blocks are
        # already the donor's attention.
        self.stage1_layers = {layer: name for layer, name in self.block_for_layer.items()
                              if not model.config.is_attention(name)}
        self.output = Path(output_dir)
        self.stage_dir = self.output / f'stage{stage}'
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        (self.output / 'logs').mkdir(parents=True, exist_ok=True)
        self.log_path = self.output / 'logs' / f'stage{stage}.jsonl'
        data_state = data_state or {}
        manifest_hash = load_manifest(config['data']['manifest'], verify_bins=False)['data_hash']
        self.data_switch = None
        if data_state.get('data_hash') not in (None, manifest_hash):
            if not config['data'].get('start_fresh'):
                raise ValueError('checkpoint data cursor belongs to a different manifest '
                                 '(set data.start_fresh to start this manifest from its first window)')
            # Continued training on new data (e.g. the math mix): keep the weights, restart the cursor.
            self.data_switch = {'from_data_hash': data_state['data_hash'], 'to_data_hash': manifest_hash}
            data_state = {}
        self.data = TrainStream(config['data']['manifest'], s['seq_len'], s['seed'],
                                data_state.get('cursor', 0), data_state.get('epoch', 0))
        eval_batch = max(1, min(s['micro_batch'], 8))
        self.validation = fixed_windows(config['data']['manifest'], 'validation', s['seq_len'], s['eval_sequences'], eval_batch)
        self.train_probe = fixed_windows(config['data']['manifest'], 'train_probe', s['seq_len'], s['eval_sequences'], eval_batch)
        self.validation_math = (fixed_windows(config['data']['manifest'], 'validation_math', s['seq_len'],
                                              s['eval_sequences'], eval_batch)
                                if 'validation_math' in self.data.manifest['splits'] else None)
        self.teachers = teachers if teachers is not None else {}
        if 'tiny-random' in (config['teacher'].get('donor'), config['teacher'].get('logits')):
            # Seeded, so a later stage in a new process rebuilds the same in-memory donor.
            self.teachers.setdefault('_tiny_donor', build_tiny_donor(model.config.vocab_size))
        teacher_dtype = torch.bfloat16 if s['precision'] == 'bf16' else torch.float32
        if stage == 1:
            self.donor = load_teacher(config['teacher'].get('donor', 'HuggingFaceTB/SmolLM2-135M'),
                                      self.device, teacher_dtype if s['precision'] == 'bf16' else torch.float32,
                                      self.teachers)
            self.teacher = None
            self.model.freeze(except_={'mixers'})
        else:
            self.teacher = load_teacher(config['teacher'].get('logits', 'HuggingFaceTB/SmolLM2-360M'),
                                        self.device, teacher_dtype, self.teachers)
            self.model.unfreeze()
            if self.teacher.vocab_size != self.model.config.vocab_size:
                raise ValueError('teacher and student vocabularies differ; token-level KL needs the same tokenizer')
        self.hidden_targets = {}
        if stage > 1 and s['lambda_hidden']:
            self.donor = load_teacher(config['teacher'].get('donor', 'HuggingFaceTB/SmolLM2-135M'),
                                      self.device, teacher_dtype, self.teachers)
            groups = set(s['hidden_blocks'])
            # donor layer L's output is hidden_states[L + 1]; the core is iterated, so it is not matched
            self.hidden_targets = {name: layer + 1 for layer, name in self.block_for_layer.items()
                                   if name.split('.')[0] in groups and name.split('.')[0] != 'core'}
            blocks = dict(self.model.named_blocks())
            self._captured: Dict[str, torch.Tensor] = {}

            def capture(name):
                def hook(module, args, output):
                    self._captured[name] = output[0] if isinstance(output, tuple) else output
                return hook
            for name in self.hidden_targets:
                blocks[name].register_forward_hook(capture(name))
        if stage == 3:
            self.model.spike_schedule(s['spike_phases'][0])
        else:
            self.model.spike_schedule([])
        rules = [(re.compile(pattern), float(scale)) for pattern, scale in (s['lr_scale'] or [])]
        groups: Dict[tuple, List] = {}
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            scale = next((value for pattern, value in rules if pattern.search(name)), 1.0)
            groups.setdefault((parameter.ndim >= 2, scale), []).append(parameter)
        # Without lr_scale this is the same two groups (decay, no decay) as before, in the same order.
        self.optimizer = torch.optim.AdamW(
            [{'params': params, 'weight_decay': s['weight_decay'] if decay else 0.0, 'lr_scale': scale}
             for (decay, scale), params in sorted(groups.items(), key=lambda item: (item[0][1], not item[0][0]))],
            lr=s['lr'], betas=(0.9, 0.95), fused=self.device.type == 'cuda' or None)
        self.step = 0
        self.tokens = 0
        self.elapsed = 0.0
        self.rng = random.Random(s['seed'] + 17 * stage)
        self.gamma_boosted: Optional[float] = None
        self.residual_history: List[float] = []
        self.eval_history: List[Dict] = []
        self.last_checkpoint_time = time.time()
        self.segments = [{'start': 0, 'end': s['tokens'], 'peak': s['lr'], 'warmup_fraction': s['warmup_fraction']}]
        self.bad_steps = self.rollbacks = self.skipped_steps = 0
        self.stop_signal = None
        self.preempted = False
        self.hub = None
        torch.manual_seed(s['seed'] + stage)

    # -- helpers ----------------------------------------------------------------
    def autocast(self):
        if self.settings['precision'] == 'bf16':
            return torch.autocast('cuda', dtype=torch.bfloat16)
        return nullcontext()

    def log(self, event, **values):
        record = {'event': event, 'stage': self.stage, 'step': self.step, 'tokens': self.tokens, **values}
        with self.log_path.open('a', encoding='utf-8') as file:
            file.write(json.dumps(record, default=float) + '\n')
        return record

    def flops_per_token(self, n_solve: int, jacobian: bool) -> float:
        c, s = self.model.config, self.settings
        block = sum(p.numel() for p in self.model.core[0].parameters())
        head = c.d_model * c.vocab_size
        if self.stage == 1:
            return 6 * block * (c.n_prelude + c.n_core + c.n_coda) + 2 * 135e6
        per_phi = c.n_slots * c.n_core * block
        flops = 2 * n_solve * per_phi + 6 * s['grad_steps'] * per_phi
        flops += 6 * block * c.n_prelude + 6 * s['grad_steps'] * (block * c.n_coda + head)
        flops += 2 * (362e6 if self.teacher is not None else 0)
        if jacobian:
            flops += 2 * 6 * per_phi
        return flops

    # -- one optimizer step -----------------------------------------------------
    def train_step(self):
        s = self.settings
        lr = schedule.lr_segments(self.tokens, self.segments, s['min_lr_ratio'])
        for group in self.optimizer.param_groups:
            group['lr'] = lr * group.get('lr_scale', 1.0)
        if self.stage == 3:
            self.model.spike_schedule(schedule.spike_phase(self.tokens, s['tokens'], s['spike_phases']))
        self.optimizer.zero_grad(set_to_none=True)
        started = time.perf_counter()
        totals: Dict[str, torch.Tensor] = {}   # device tensors; one host sync per optimizer step

        def add(key, value):
            value = value.detach() / s['grad_accum']
            totals[key] = totals[key] + value if key in totals else value

        n_solve = 0
        gamma = 0.0
        jacobian = False
        if self.stage > 1:
            n_solve = schedule.sample_n_solve(self.tokens, s['tokens'], s['solve_max'], s['curriculum_fraction'], self.rng)
            gamma = schedule.gamma_at(self.tokens, s['tokens'], s['gamma_start_fraction'], s['gamma'], self.gamma_boosted)
            jacobian = gamma > 0 and self.step % s['gamma_every'] == 0
        step_tokens = 0
        residual_trace = None
        pin = self.device.type == 'cuda'
        for _ in range(s['grad_accum']):
            ids, labels = self.data.next_batch(s['micro_batch'])
            tokens = max(int((labels != -100).sum()), 1)   # counted on the CPU, before the copy
            step_tokens += ids.numel()
            if pin:
                ids, labels = ids.pin_memory(), labels.pin_memory()
            ids, labels = ids.to(self.device, non_blocking=True), labels.to(self.device, non_blocking=True)
            if self.stage == 1:
                targets = self.donor.attention_targets(ids, self.stage1_layers)
                with self.autocast():
                    loss, parts = stage1_loss(self.model, targets, self.stage1_layers)
                for layer, value in parts.items():
                    add(f'nmse_layer{layer}', value)
                (loss / s['grad_accum']).backward()
                add('loss', loss)
                continue
            # Teacher targets once per micro-batch, shared by every supervised grad step.
            teacher_lp = teacher_log_probs(self.teacher.final_hidden(ids), self.teacher.head_weight(), s['kl_chunk'])
            donor_hidden = self.donor.hidden_states(ids) if self.hidden_targets else None
            with self.autocast():
                out = self.model(ids, n_solve=n_solve, grad_steps=s['grad_steps'])
                weights = step_weights(len(out['hiddens']))
                loss = 0.
                if self.hidden_targets:      # coda captures are from the last grad step (final iterate)
                    terms = [hidden_match_loss(self._captured[name], donor_hidden[index])
                             for name, index in self.hidden_targets.items()]
                    hidden_loss = torch.stack(terms).mean()
                    loss = loss + s['lambda_hidden'] * hidden_loss
                    add('hidden', hidden_loss)
                for j, (w, hidden) in enumerate(zip(weights, out['hiddens'])):
                    head_loss, ce, kl = fused_kl_ce(hidden, self.model.embed.weight, labels, teacher_lp,
                                                    kl_coef=w / tokens, ce_coef=w * s['lambda_ce'] / tokens,
                                                    chunk=s['kl_chunk'], temperature=s['temperature'],
                                                    topk=s['kd_topk'])
                    loss = loss + head_loss
                    add(f'kl_step{j}', kl / tokens)
                    add(f'ce_step{j}', ce / tokens)
                if out['fp_residual'] is not None and s['lambda_fp']:
                    loss = loss + s['lambda_fp'] * out['fp_residual']
                    add('fp', out['fp_residual'])
                if jacobian:
                    penalty = jacobian_fd(self.model, out['u'], out['x'])
                    loss = loss + gamma * penalty
                    add('jacobian', penalty)
            (loss / s['grad_accum']).backward()
            del teacher_lp
            add('loss', loss)
            residual_trace = out['residual_trace']
        norm = torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], s['grad_clip'])
        finite = bool(torch.isfinite(norm) & torch.isfinite(totals['loss']))   # one host sync per step
        if finite:
            self.optimizer.step()
        else:
            self.optimizer.zero_grad(set_to_none=True)   # skip the update; the batch is consumed
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        self.step += 1
        self.tokens += step_tokens
        self.elapsed += seconds
        tps = step_tokens / seconds
        names = list(totals)
        values = torch.stack([totals[k].float() for k in names]).tolist() if names else []
        metrics = dict(zip(names, values))
        metrics.update(lr=lr, grad_norm=float(norm), n_solve=n_solve, gamma=gamma, jacobian_step=jacobian, skipped=not finite,
                       seconds=seconds, tokens_per_second=tps,
                       mfu=self.flops_per_token(n_solve, jacobian) * tps / PEAK_FLOPS['L40S'])
        if residual_trace is not None:
            metrics['residual_trace'] = trace_floats(residual_trace)
        if self.device.type == 'cuda':
            metrics['gpu_memory_gb'] = torch.cuda.max_memory_allocated() / 2**30
        if self.stage == 3:
            metrics['spikes_on'] = schedule.spike_phase(self.tokens - step_tokens, s['tokens'], s['spike_phases'])
        return metrics

    # -- evaluation ----------------------------------------------------------------
    @torch.no_grad()
    def evaluate(self):
        was_training = self.model.training
        self.model.eval()
        result = {}
        try:
            if self.stage == 1:
                per_layer: Dict[int, float] = {}
                for ids, _ in self.validation:
                    targets = self.donor.attention_targets(ids.to(self.device), self.stage1_layers)
                    with self.autocast():
                        _, parts = stage1_loss(self.model, targets, self.stage1_layers)
                    for layer, value in parts.items():
                        per_layer[layer] = per_layer.get(layer, 0.) + float(value) / len(self.validation)
                result['heldout_nmse'] = {str(k): v for k, v in sorted(per_layer.items())}
                result['g3_max_nmse'] = max(per_layer.values())
            else:
                self.model.record_spikes(self.stage == 3)
                for iters in self.settings['eval_iters']:
                    result[f'val_ce_iters{iters}'], residual = self.ce(self.validation, iters)
                    result[f'val_residual_iters{iters}'] = residual
                    result[f'probe_ce_iters{iters}'], _ = self.ce(self.train_probe, iters)
                    if self.validation_math is not None:
                        result[f'val_math_ce_iters{iters}'], _ = self.ce(self.validation_math, iters)
                top = max(self.settings['eval_iters'])
                result['gap'] = result[f'val_ce_iters{top}'] - result[f'probe_ce_iters{top}']
                if self.stage == 3:
                    result['spike_rates'] = self.model.spike_rates()
                self.model.record_spikes(False)
                self._check_residual(result[f'val_residual_iters{top}'])
        finally:
            self.model.train(was_training)
        self.eval_history.append({'step': self.step, 'tokens': self.tokens, **result})
        return result

    def ce(self, batches, iters):
        total, tokens, residuals = 0., 0, []
        for ids, labels in batches:
            ids, labels = ids.to(self.device), labels.to(self.device)
            with self.autocast():
                solved = self.model.solve(ids, max_iters=iters, tol=0)
                hidden = self.model.decode(solved['y'])[0]
                ce, _ = kl_ce_sums(hidden, self.model.embed.weight, labels, chunk=self.settings['kl_chunk'])
            total += float(ce)
            tokens += int((labels != -100).sum())
            finite = [r for r in solved['residual_trace'] if r is not None]
            if finite:
                residuals.append(float(solved['residual'].mean()))
        return total / tokens, (sum(residuals) / len(residuals) if residuals else None)

    def _check_residual(self, residual):
        if residual is None:
            return
        self.residual_history.append(residual)
        s = self.settings
        active = self.tokens >= s['gamma_start_fraction'] * s['tokens'] and s['gamma'] > 0
        if active and self.gamma_boosted is None and schedule.residual_rising(self.residual_history, 2):
            self.gamma_boosted = s['gamma_boost']
            self.log('gamma_boost', gamma=self.gamma_boosted, residual_history=self.residual_history[-3:])

    # -- checkpoints -------------------------------------------------------------
    def trainer_state(self):
        return {'stage': self.stage, 'step': self.step, 'tokens': self.tokens, 'elapsed': self.elapsed,
                'data': self.data.state(), 'gamma_boosted': self.gamma_boosted,
                'residual_history': self.residual_history, 'eval_history': self.eval_history,
                'segments': self.segments, 'skipped_steps': self.skipped_steps, 'rollbacks': self.rollbacks,
                'settings': {k: v for k, v in self.settings.items()}}

    def save(self, name):
        """Write a full resume state atomically (fsync), then point ``latest.json`` at it."""
        rng = {'python': self.rng.getstate(), 'torch': torch.get_rng_state(),
               'cuda': torch.cuda.get_rng_state_all() if self.device.type == 'cuda' else None}
        spikes = sorted(n for n, b in self.model.named_blocks() if b.ffn.gate.quantize)
        path = save_checkpoint(self.stage_dir / name, self.model, trainer=self.trainer_state(),
                               optimizer=self.optimizer.state_dict(), rng=rng, layer_map=self.layer_map,
                               spikes=spikes, conversion=self.conversion if hasattr(self, 'conversion') else None)
        write_pointer(self.stage_dir, path.name, self.step, self.tokens, final=name == 'final.pt')
        self.last_checkpoint_time = time.time()
        command = os.environ.get('LOLAPOP_AFTER_CHECKPOINT') or self.settings.get('after_checkpoint_cmd')
        if command:  # e.g. a volume-commit command; failures are logged, never fatal
            result = subprocess.run(command, shell=True, env=dict(os.environ, LOLAPOP_CHECKPOINT=str(path)))
            if result.returncode:
                self.log('after_checkpoint_failed', command=command, returncode=result.returncode)
        return path

    def checkpoint(self, final=False, upload=None):
        """Rolling (or final) checkpoint, retention, and a Hub upload when due."""
        if final:
            previous = self.stage_dir / 'final.pt'
            if previous.exists():   # an extension keeps the earlier end-of-stage state
                old = read_pointer_tokens(previous)
                previous.replace(self.stage_dir / f'final_{old}.pt')
            path = self.save('final.pt')
        else:
            path = self.save(f'ckpt_{self.step:07d}.pt')
        if self.hub is not None and (final or upload or (upload is None and self.hub.due())):
            self.hub.submit(self.stage, path, self.step, self.tokens, final=final, log_file=self.log_path)
        self.prune()
        return path

    def prune(self):
        keep = max(1, int(self.settings['keep_checkpoints']))
        protected = self.hub.pending() if self.hub is not None else set()
        rolling = sorted(self.stage_dir.glob('ckpt_*.pt'), key=checkpoint_step, reverse=True)
        for old in rolling[keep:]:
            if old.resolve() not in protected:
                old.unlink(missing_ok=True)

    def resume(self, path):
        state = validated_state(path, self.stage, self.data.manifest['data_hash'])
        trainer = state['trainer']
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.step, self.tokens, self.elapsed = trainer['step'], trainer['tokens'], trainer['elapsed']
        self.data = TrainStream(self.config['data']['manifest'], self.settings['seq_len'], trainer['data']['seed'],
                                trainer['data']['cursor'], trainer['data']['epoch'])
        self.gamma_boosted = trainer['gamma_boosted']
        self.residual_history = list(trainer['residual_history'])
        self.eval_history = list(trainer['eval_history'])
        recorded = trainer.get('settings', {}).get('tokens', self.settings['tokens'])
        self.segments = [dict(x) for x in trainer.get('segments') or
                         [{'start': 0, 'end': recorded, 'peak': self.settings['lr'],
                           'warmup_fraction': self.settings['warmup_fraction']}]]
        self.skipped_steps = trainer.get('skipped_steps', 0)
        self.rollbacks = trainer.get('rollbacks', 0)
        python_state = state['rng']['python']
        self.rng.setstate((python_state[0], tuple(python_state[1]), python_state[2]))
        torch.set_rng_state(state['rng']['torch'])
        if state['rng']['cuda'] is not None and self.device.type == 'cuda':
            torch.cuda.set_rng_state_all(state['rng']['cuda'])
        self.reconcile_budget()
        self.log('resume', path=str(path), from_step=self.step, from_tokens=self.tokens, segments=self.segments)

    def reconcile_budget(self):
        """Apply a changed stage budget to the LR schedule (continued training)."""
        s, last = self.settings, self.segments[-1]
        budget = s['tokens']
        if budget == last['end']:
            return
        if budget > last['end'] and self.tokens >= last['end']:
            # The stage had finished: re-warm to a lower peak and decay over the extension.
            segment = {'start': self.tokens, 'end': budget, 'peak': s['lr'] * s['extend_lr_ratio'],
                       'warmup_fraction': s['extend_warmup_fraction'], 'extension': True}
            self.segments.append(segment)
            self.log('extend', **segment)
        elif budget > self.tokens:
            self.log('budget_changed', old_end=last['end'], new_end=budget)
            last['end'] = budget

    def rollback(self):
        """After repeated non-finite steps: restore weights + optimizer from the newest valid
        checkpoint; keep the data cursor so the offending batches are not replayed."""
        self.rollbacks += 1
        if self.rollbacks > self.settings['max_rollbacks']:
            raise FloatingPointError(f'{self.rollbacks - 1} rollbacks did not clear non-finite steps')
        path = newest_valid_checkpoint(self.stage_dir, self.stage, self.data.manifest['data_hash'])
        if path is None:
            raise FloatingPointError('non-finite steps and no valid checkpoint to roll back to')
        state = read_checkpoint(path, map_location='cpu')
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.bad_steps = 0
        self.log('rollback', path=str(path), to_step=state['trainer']['step'], rollbacks=self.rollbacks)

    # -- loop --------------------------------------------------------------------
    def _on_signal(self, signum, frame):
        if self.stop_signal is not None:     # second signal: stop immediately
            raise KeyboardInterrupt
        self.stop_signal = signum

    def fit(self, max_steps: Optional[int] = None):
        s = self.settings
        self.model.train()
        steps_done = 0
        print(json.dumps({'stage': self.stage, 'start_tokens': self.tokens, 'budget': s['tokens'],
                          'trainable': sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                          'grad_accum': s['grad_accum'], 'device': str(self.device),
                          'hub': None if self.hub is None else self.hub.repo_id}), flush=True)
        handlers = {}
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
                handlers[sig] = signal.signal(sig, self._on_signal)
        try:
            while self.tokens < s['tokens'] and (max_steps is None or steps_done < max_steps):
                metrics = self.train_step()
                steps_done += 1
                if metrics['skipped']:
                    self.skipped_steps += 1
                    self.bad_steps += 1
                    self.log('skipped_step', loss=metrics.get('loss'), grad_norm=metrics['grad_norm'],
                             consecutive=self.bad_steps)
                    if self.bad_steps >= s['max_bad_steps']:
                        self.rollback()
                else:
                    self.bad_steps = 0
                if self.step == 1 or self.step % s['log_interval_steps'] == 0:
                    record = self.log('train', **metrics)
                    brief = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in record.items()
                             if k not in ('residual_trace', 'event')}
                    print(json.dumps(brief), flush=True)
                if self.step % s['eval_interval_steps'] == 0:
                    print(json.dumps(self.log('eval', **self.evaluate())), flush=True)
                if self.stop_signal is not None:
                    path = self.checkpoint(upload=True)
                    waited = self.hub.wait(s['shutdown_wait_seconds']) if self.hub is not None else True
                    self.preempted = True
                    self.log('preempted', signal=int(self.stop_signal), checkpoint=str(path), upload_finished=waited)
                    print(json.dumps({'stage': self.stage, 'preempted': True, 'checkpoint': str(path)}), flush=True)
                    return None
                due_time = time.time() - self.last_checkpoint_time > 60 * s['checkpoint_minutes']
                due_steps = s['checkpoint_steps'] and self.step % s['checkpoint_steps'] == 0
                if due_time or due_steps:
                    self.checkpoint()
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
        if self.tokens >= s['tokens']:
            final = self.evaluate()
            self.log('eval', final=True, **final)
            path = self.checkpoint(final=True)
            if self.hub is not None and not self.hub.wait(60 * s['final_wait_minutes']):
                self.log('hub_wait_timeout', minutes=s['final_wait_minutes'])
            print(json.dumps({'stage': self.stage, 'final': str(path), **final}, default=float), flush=True)
            return final
        return None


def checkpoint_step(path: Path) -> int:
    match = re.search(r'ckpt_(\d+)\.pt$', str(path))
    return int(match.group(1)) if match else -1


def write_pointer(stage_dir: Path, name: str, step: int, tokens: int, final: bool = False):
    pointer = stage_dir / 'latest.json'
    temporary = pointer.with_suffix('.json.tmp')
    temporary.write_text(json.dumps({'file': name, 'step': step, 'tokens': tokens, 'final': final}) + '\n')
    temporary.replace(pointer)


def read_pointer(stage_dir: Path) -> Optional[Dict]:
    try:
        return json.loads((Path(stage_dir) / 'latest.json').read_text())
    except (OSError, ValueError):
        return None


def read_pointer_tokens(final_path: Path) -> int:
    pointer = read_pointer(final_path.parent)
    if pointer and pointer.get('file') == final_path.name:
        return int(pointer['tokens'])
    return int(read_checkpoint(final_path)['trainer']['tokens'])


def validated_state(path, stage: int, data_hash: str):
    """Load a checkpoint and check it can resume this stage: format, stage, data, finite weights."""
    state = read_checkpoint(path, map_location='cpu')
    trainer = state.get('trainer')
    if not trainer or 'optimizer' not in state:
        raise ValueError(f'{path} has no trainer/optimizer state (weights-only checkpoint)')
    if trainer['stage'] != stage:
        raise ValueError(f"{path} is a stage-{trainer['stage']} checkpoint, not stage {stage}")
    if trainer['data'].get('data_hash') not in (None, data_hash):
        raise ValueError(f'{path} was trained on a different data manifest')
    bad = [k for k, v in state['model'].items() if v.is_floating_point() and not torch.isfinite(v).all()]
    if bad:
        raise ValueError(f'{path} has non-finite weights: {bad[:3]}')
    return state


def newest_valid_checkpoint(stage_dir: Path, stage: int, data_hash: str, log=None) -> Optional[Path]:
    """The pointer target if valid, else the newest valid rolling/final/latest checkpoint."""
    stage_dir = Path(stage_dir)
    candidates = []
    pointer = read_pointer(stage_dir)
    if pointer:
        candidates.append(stage_dir / pointer['file'])
    candidates += sorted(stage_dir.glob('ckpt_*.pt'), key=checkpoint_step, reverse=True)
    candidates += [stage_dir / 'final.pt', stage_dir / 'latest.pt']
    seen = set()
    for path in candidates:
        if path in seen or not path.exists():
            continue
        seen.add(path)
        try:
            validated_state(path, stage, data_hash)
            return path
        except Exception as exc:  # corrupt, truncated, NaN, wrong stage: try the next one
            if log:
                log('invalid_checkpoint', path=str(path), error=f'{type(exc).__name__}: {exc}'[:300])
    return None


# ----------------------------------------------------------------------------- entry point

def initial_model(config, stage, init_path, settings):
    """-> (model, layer_map, data_state, conversion, tiny donor or None)."""
    tiny = None
    if init_path == 'tiny-random':
        from src.convert.smollm2 import convert
        manifest = load_manifest(config['data']['manifest'], verify_bins=False)
        tiny = build_tiny_donor(manifest['tokenizer']['vocab_size'])
        donor_config = {k: getattr(tiny.config, k) for k in (
            'hidden_size', 'intermediate_size', 'num_attention_heads', 'num_key_value_heads', 'num_hidden_layers',
            'vocab_size', 'rms_norm_eps', 'tie_word_embeddings', 'hidden_act', 'bos_token_id', 'eos_token_id')}
        donor_config['attention_bias'] = False
        layer_map = {'prelude': [0, 1], 'core': [2, 3], 'coda': [4, 5]}
        tensors = {k: v for k, v in tiny.state_dict().items() if k != 'lm_head.weight'}
        model, report = convert(donor_config, tensors, layer_map)
        return model, layer_map, {}, report, tiny
    state = read_checkpoint(init_path)
    model, _ = load_checkpoint(init_path)
    layer_map = state.get('layer_map') or (state.get('conversion') or {}).get('layer_map')
    if layer_map is None:
        raise ValueError(f'{init_path} records no donor layer map')
    data_state = (state.get('trainer') or {}).get('data', {})
    return model, layer_map, data_state, state.get('conversion'), None


def run_stage(config, stage, init=None, resume=None, max_steps=None, teachers=None, settings_override=None,
              extend=None, hub_api=None):
    """Run (or continue) one stage. ``resume``: None, 'auto' or a path. ``extend``: extra tokens
    beyond the stage's completed budget (continued training from its final state)."""
    settings = stage_settings(config, stage)
    settings.update(settings_override or {})
    output = Path(config['run']['output_dir'])
    stage_dir = output / f'stage{stage}'
    manifest_hash = load_manifest(config['data']['manifest'], verify_bins=False)['data_hash']
    pointer = read_pointer(stage_dir)
    if extend:
        if not pointer:
            raise ValueError(f'--extend needs a trained stage {stage} in {stage_dir}')
        settings['tokens'] = int(pointer['tokens']) + int(extend)
        resume = resume or 'auto'
    hub_log = lambda event, **values: _append_log(output, stage, event, values)
    from src.training.hub import make_hub
    hub = make_hub(config, log=hub_log, api=hub_api)
    if resume == 'auto':
        resume = newest_valid_checkpoint(stage_dir, stage, manifest_hash, log=hub_log)
        if resume is None and hub is not None and (config.get('hub') or {}).get('resume_from_hub', True):
            fetched = hub.fetch_latest(stage, stage_dir)
            if fetched is not None:
                fetched_trainer = read_checkpoint(fetched)['trainer']
                write_pointer(stage_dir, fetched.name, fetched_trainer['step'], fetched_trainer['tokens'],
                              final=fetched.name == 'final.pt')
                hub_log('hub_fetch', path=str(fetched), step=fetched_trainer['step'])
                resume = newest_valid_checkpoint(stage_dir, stage, manifest_hash, log=hub_log)
        if resume is not None:
            done = read_checkpoint(resume)['trainer']['tokens']
            if done >= settings['tokens'] and (stage_dir / 'final.pt').exists():
                print(json.dumps({'stage': stage, 'status': 'already complete', 'tokens': done,
                                  'final': str(stage_dir / 'final.pt')}))
                return None, None
    if init is None:
        init = config['model']['init'] if stage == 1 else str(output / f'stage{stage - 1}' / 'final.pt')
        if stage > 1 and not Path(init).exists() and hub is not None:
            previous = hub.fetch_latest(stage - 1, output / f'stage{stage - 1}')
            if previous is None or previous.name != 'final.pt':
                raise FileNotFoundError(f'{init} is missing locally and on the Hub')
    torch.manual_seed(settings['seed'])
    model, layer_map, data_state, conversion, tiny = initial_model(config, stage, init, settings)
    teachers = teachers if teachers is not None else {}
    if tiny is not None:
        teachers.setdefault('_tiny_donor', tiny)
    trainer = DistillTrainer(config, stage, model, layer_map, output, teachers, data_state, settings)
    trainer.conversion = conversion
    if trainer.data_switch and not resume:      # a resumed run is already on the new manifest
        trainer.log('data_switch', init=str(init), manifest=str(config['data']['manifest']), **trainer.data_switch)
    trainer.hub = hub
    if hub is not None:
        hub.log = trainer.log
    if resume:
        trainer.resume(resume)
    return trainer, trainer.fit(max_steps)


def _append_log(output, stage, event, values):
    path = Path(output) / 'logs' / f'stage{stage}.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as file:
        file.write(json.dumps({'event': event, 'stage': stage, **values}, default=str) + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--stage', type=int, choices=(1, 2, 3), required=True)
    parser.add_argument('--init', help='checkpoint to start from (default: config model.init / previous stage)')
    parser.add_argument('--resume', default='auto', help="'auto', a checkpoint path, or 'none'")
    parser.add_argument('--max-steps', type=int, help='stop after this many steps (probes, smoke)')
    parser.add_argument('--tokens', help='override the stage token budget, e.g. 200M')
    parser.add_argument('--micro-batch', type=int)
    parser.add_argument('--extend', help='continue a finished stage for this many more tokens, e.g. 200M')
    args = parser.parse_args(argv)
    config = load_config(args.config)
    override = {}
    if args.tokens:
        override['tokens'] = parse_count(args.tokens)
    if args.micro_batch:
        override['micro_batch'] = args.micro_batch
        settings = stage_settings(config, args.stage)
        override['grad_accum'] = settings['tokens_per_step'] // (args.micro_batch * settings['seq_len'])
    resume = None if args.resume == 'none' else args.resume
    trainer, _ = run_stage(config, args.stage, args.init, resume, args.max_steps, settings_override=override,
                           extend=parse_count(args.extend) if args.extend else None)
    if trainer is not None and trainer.preempted:
        sys.exit(PREEMPTED_EXIT_CODE)


if __name__ == '__main__':
    main()
