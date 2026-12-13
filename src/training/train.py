"""Manifest-backed training: python -m src.training.train --help."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


@dataclass
class TrainConfig:
    vocab_size: int = 50304
    d_model: int = 512
    d_ff: int = 1408
    num_heads: int = 8
    if_k: float = .5
    seed: int = 42
    data_hash: str = ''
    seq_len: int = 512
    batch_size: int = 8
    max_steps: int = 10000
    lr: float = 1e-3
    weight_decay: float = .1
    warmup_steps: int = 100
    grad_clip: float = 1.
    gradient_accumulation: int = 1
    depth_mode: str = 'random'
    fixed_K: int = 4
    depth_warmup_fraction: float = .2
    eval_interval: int = 100
    checkpoint_interval: int = 50
    head_chunk_size: int = 256
    device: str = 'cuda'
    backend: str = 'fla'
    precision: str = 'fp32'
    # New fields default to the legacy behavior so old checkpoints resume unchanged.
    attn_style: str = 'legacy'
    quantize: bool = True
    no_decay_1d: bool = False
    compile: bool = False

    def __post_init__(self):
        for key in ('vocab_size', 'd_model', 'd_ff', 'num_heads', 'seq_len', 'batch_size',
                    'max_steps', 'gradient_accumulation', 'eval_interval', 'checkpoint_interval'):
            if getattr(self, key) < 1:
                raise ValueError(f'{key} must be positive')
        if self.d_model % self.num_heads:
            raise ValueError('d_model must be divisible by num_heads')
        if self.lr <= 0 or self.if_k <= 0 or self.weight_decay < 0:
            raise ValueError('lr/if_k must be positive; weight_decay nonnegative')
        if self.warmup_steps < 0 or self.head_chunk_size < 0:
            raise ValueError('warmup_steps and head_chunk_size must be nonnegative')
        if self.attn_style not in ('legacy', 'gla'):
            raise ValueError("attn_style must be 'legacy' or 'gla'")
        if self.fixed_K not in (1, 2, 3, 4) or self.depth_mode not in ('fixed', 'random'):
            raise ValueError('depth must be fixed or random with K in 1..4')
        if not 0 <= self.depth_warmup_fraction <= 1:
            raise ValueError('depth_warmup_fraction must be in [0,1]')
        if self.precision == 'fp16':
            raise ValueError('fp16 is not supported; use bf16 (no loss scaling needed) or fp32')
        if self.precision == 'bf16' and torch.device(self.device).type != 'cuda':
            raise ValueError('bf16 autocast is only supported for CUDA training')
        if torch.device(self.device).type == 'cuda' and self.backend != 'fla':
            raise ValueError('CUDA training requires the FLA chunk backend')
        if torch.device(self.device).type == 'cpu' and (self.backend != 'reference' or self.precision != 'fp32'):
            raise ValueError('CPU smoke training requires reference backend and fp32')


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def learning_rate_factor(step, max_steps, warmup_steps):
    """Zero-based update index; warmup performs real optimizer updates."""
    if step >= max_steps:
        return 0.
    warmup_steps = min(warmup_steps, max_steps)
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return .5 * (1 + math.cos(math.pi * progress))


def _head_ce(hidden, weight, labels):
    return F.cross_entropy(F.linear(hidden, weight).float(), labels, ignore_index=-100, reduction='sum')


class Trainer:
    def __init__(self, model, train_loader, validation_loader, train_probe_loader,
                 config, checkpoint_dir='checkpoints', log_dir='logs'):
        self.config = config
        self.device = torch.device(config.device)
        self.model = model.to(self.device)
        from src.models.quantized_linear import AdaptiveIFLinear
        from src.models.training_gla import configure_gla_backend, configure_fp32_cuda
        configure_fp32_cuda()
        for module in self.model.modules():
            if isinstance(module, AdaptiveIFLinear):
                module.k = config.if_k
                module.quantize = config.quantize
        configure_gla_backend(self.model, backend=config.backend)
        if config.compile:
            # Fuse the elementwise-heavy parts (IF spike math, SwiGLU, RMSNorm). Attention
            # stays eager: FLA's Triton kernels are already fused.
            from src.models.architecture import RMSNorm, SwiGLUFFN
            for module in self.model.modules():
                if isinstance(module, (SwiGLUFFN, RMSNorm)):
                    module.compile()
        self.train_loader, self.validation_loader = train_loader, validation_loader
        self.train_probe_loader = train_probe_loader
        if len(train_loader) == 0:
            raise ValueError('training loader is empty')
        if config.no_decay_1d:
            # Norm scales and biases are not decayed toward zero (embeddings/matrices are).
            decay = [p for p in model.parameters() if p.ndim >= 2]
            no_decay = [p for p in model.parameters() if p.ndim < 2]
            groups = [{'params': decay, 'weight_decay': config.weight_decay},
                      {'params': no_decay, 'weight_decay': 0.}]
        else:
            groups = model.parameters()
        self.optimizer = torch.optim.AdamW(groups, lr=config.lr, betas=(.9, .95),
                                           weight_decay=config.weight_decay,
                                           fused=self.device.type == 'cuda' or None)
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.device.type == 'cuda' and config.precision == 'fp16')
        self.checkpoint_dir, self.log_dir = Path(checkpoint_dir), Path(log_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.global_step = self.epoch = self.batch_in_epoch = 0
        self._iterator = None
        self.best_by_K = {1: float('inf'), 4: float('inf')}
        self.best_ce, self.selected_K = float('inf'), None
        self.last_validation_step = -1
        seed_everything(config.seed)

    def _autocast(self):
        if self.config.precision == 'fp32':
            return nullcontext()
        dtype = torch.bfloat16 if self.config.precision == 'bf16' else torch.float16
        return torch.autocast(device_type=self.device.type, dtype=dtype)

    def loss_sum(self, inputs, labels, K):
        tokens = int((labels != -100).sum().item())
        with self._autocast():
            kwargs = dict(K=K, training_step=self.global_step, total_training_steps=self.config.max_steps)
            if self.config.head_chunk_size:
                hidden = self.model(inputs, return_hidden=True, **kwargs)['hidden']
                hidden = hidden.reshape(-1, hidden.shape[-1])
                targets, losses = labels.reshape(-1), []
                for start in range(0, targets.numel(), self.config.head_chunk_size):
                    end = start + self.config.head_chunk_size
                    args = (hidden[start:end], self.model.embeddings.weight, targets[start:end])
                    if torch.is_grad_enabled():
                        losses.append(checkpoint(_head_ce, *args, use_reentrant=False))
                    else:
                        losses.append(_head_ce(*args))
                loss = torch.stack(losses).sum()
            else:
                logits = self.model(inputs, **kwargs)['logits']
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), labels.reshape(-1),
                                       reduction='sum', ignore_index=-100)
        return loss, tokens

    @torch.no_grad()
    def evaluate(self, loader, K):
        was_training = self.model.training
        self.model.eval()
        total_loss, total_tokens = 0., 0
        try:
            for inputs, labels in loader:
                loss, tokens = self.loss_sum(inputs.to(self.device), labels.to(self.device), K)
                total_loss += float(loss)
                total_tokens += tokens
        finally:
            self.model.train(was_training)
        if total_tokens == 0:
            raise ValueError('evaluation contains no real next-token targets')
        return {'ce': total_loss / total_tokens, 'tokens': total_tokens}

    def _log(self, event, **values):
        with (self.log_dir / 'metrics.jsonl').open('a', encoding='utf-8') as file:
            file.write(json.dumps({'event': event, 'step': self.global_step, **values}, allow_nan=False) + '\n')

    def validate(self):
        improved, overall_improved = [], False
        for K in (1, 4):
            validation = self.evaluate(self.validation_loader, K)
            probe = self.evaluate(self.train_probe_loader, K)
            self._log('validation', K=K, validation_ce=validation['ce'], validation_tokens=validation['tokens'],
                      train_probe_ce=probe['ce'], train_probe_tokens=probe['tokens'],
                      gap=validation['ce'] - probe['ce'], backend=self.config.backend, precision=self.config.precision)
            print(f"step {self.global_step} | K={K} validation CE={validation['ce']:.5f} "
                  f"probe CE={probe['ce']:.5f} gap={validation['ce'] - probe['ce']:.5f}", flush=True)
            if validation['ce'] < self.best_by_K[K]:
                self.best_by_K[K] = validation['ce']
                improved.append(K)
            if validation['ce'] < self.best_ce:
                self.best_ce, self.selected_K = validation['ce'], K
                overall_improved = True
        self.last_validation_step = self.global_step
        for K in improved:
            self.save_checkpoint(f'best_k{K}.pt', selected_K=K)
        if overall_improved:
            self.save_checkpoint('best.pt')

    def _next_batch(self):
        if self._iterator is None:
            # Epoch-local generator reconstructs the exact shuffle on resume.
            generator = torch.Generator().manual_seed(self.config.seed + self.epoch)
            self.train_loader.generator = generator
            if hasattr(self.train_loader.sampler, 'generator'):
                self.train_loader.sampler.generator = generator
            self._iterator = iter(self.train_loader)
            for _ in range(self.batch_in_epoch):
                next(self._iterator)
        try:
            batch = next(self._iterator)
        except StopIteration:
            self.epoch += 1
            self.batch_in_epoch, self._iterator = 0, None
            return self._next_batch()
        self.batch_in_epoch += 1
        return batch

    def sample_K(self):
        if self.config.depth_mode == 'fixed':
            return self.config.fixed_K
        if self.global_step < int(self.config.depth_warmup_fraction * self.config.max_steps):
            return 1
        return random.choice((1, 2, 3, 4))

    def fit(self, until_step=None):
        target = self.config.max_steps if until_step is None else min(until_step, self.config.max_steps)
        self.model.train()
        while self.global_step < target:
            started = time.perf_counter()
            lr = self.config.lr * learning_rate_factor(self.global_step, self.config.max_steps, self.config.warmup_steps)
            for group in self.optimizer.param_groups:
                group['lr'] = lr
            self.optimizer.zero_grad(set_to_none=True)
            batches = [self._next_batch() for _ in range(self.config.gradient_accumulation)]
            total_tokens = sum(int((y != -100).sum()) for _, y in batches)
            if not total_tokens:
                raise ValueError('training update contains no real next-token targets')
            K, total_loss = self.sample_K(), 0.
            for inputs, labels in batches:
                loss, _ = self.loss_sum(inputs.to(self.device), labels.to(self.device), K)
                total_loss += float(loss.detach())
                self.scaler.scale(loss / total_tokens).backward()
            self.scaler.unscale_(self.optimizer)
            if self.config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.global_step += 1
            elapsed = time.perf_counter() - started
            self._log('train', ce=total_loss / total_tokens, tokens=total_tokens, K=K, lr=lr,
                      update_seconds=elapsed, tokens_per_second=total_tokens / elapsed)
            if self.global_step == 1 or self.global_step % 10 == 0:
                print(f'step {self.global_step}/{self.config.max_steps} | CE={total_loss / total_tokens:.5f} '
                      f'K={K} lr={lr:.3g} tokens/s={total_tokens / elapsed:.1f}', flush=True)
            if self.global_step % self.config.eval_interval == 0:
                self.validate()
            if self.global_step % self.config.checkpoint_interval == 0:
                self.save_checkpoint(f'checkpoint_step_{self.global_step}.pt')
                self.save_checkpoint('checkpoint_latest.pt')
        if self.global_step == self.config.max_steps:
            if self.last_validation_step != self.global_step:
                self.validate()
            self.save_checkpoint('checkpoint_final.pt')
            self.save_checkpoint('checkpoint_latest.pt')

    def save_checkpoint(self, name='checkpoint_latest.pt', selected_K=None):
        numpy_rng = np.random.get_state()
        numpy_rng = (numpy_rng[0], numpy_rng[1].tolist(), *numpy_rng[2:])
        state = {
            'format_version': 1, 'model': self.model.state_dict(), 'config': asdict(self.config),
            'step': self.global_step, 'optimizer': self.optimizer.state_dict(), 'scaler': self.scaler.state_dict(),
            'epoch': self.epoch, 'batch_in_epoch': self.batch_in_epoch, 'best_by_K': self.best_by_K,
            'best_ce': self.best_ce, 'selected_K': self.selected_K if selected_K is None else selected_K,
            'best_overall_K': self.selected_K,
            'last_validation_step': self.last_validation_step,
            'rng': {'python': random.getstate(), 'numpy': numpy_rng, 'torch': torch.get_rng_state(),
                    'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
        }
        path = self.checkpoint_dir / name
        temporary = path.with_suffix(path.suffix + '.tmp')
        torch.save(state, temporary)
        temporary.replace(path)
        return path

    def load_checkpoint(self, path, weights_only=False):
        state = torch.load(path, map_location=self.device, weights_only=True)
        if not weights_only:
            expected, actual = asdict(self.config), state.get('config', {})
            legacy = {'attn_style': 'legacy', 'quantize': True, 'no_decay_1d': False, 'compile': False}
            differences = [key for key, value in expected.items() if actual.get(key, legacy.get(key)) != value]
            if differences:
                raise ValueError('resume config/provenance mismatch: ' + ', '.join(differences) + '; use --init-weights for a new run')
        self.model.load_state_dict(state.get('model', state.get('model_state_dict', state)))
        if weights_only:
            return
        self.optimizer.load_state_dict(state['optimizer'])
        self.scaler.load_state_dict(state['scaler'])
        self.global_step, self.epoch, self.batch_in_epoch = state['step'], state['epoch'], state['batch_in_epoch']
        self.best_by_K, self.best_ce = state['best_by_K'], state['best_ce']
        self.selected_K = state.get('best_overall_K', state['selected_K'])
        self.last_validation_step = state['last_validation_step']
        random.setstate(state['rng']['python'])
        numpy_rng = state['rng']['numpy']
        np.random.set_state((numpy_rng[0], np.asarray(numpy_rng[1], dtype=np.uint32), *numpy_rng[2:]))
        torch.set_rng_state(state['rng']['torch'].cpu())
        if state['rng']['cuda'] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([value.cpu() for value in state['rng']['cuda']])
        self._iterator = None


def load_manifest(path):
    """Verify split checksums before accepting the manifest provenance hash."""
    path = Path(path).resolve()
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if not manifest.get('data_hash'):
        raise ValueError('manifest must record data_hash')
    provenance = {key: value for key, value in manifest.items() if key != 'data_hash'}
    digest = hashlib.sha256(json.dumps(provenance, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if digest != manifest['data_hash']:
        raise ValueError('manifest provenance hash mismatch')
    for name in ('train', 'validation', 'train_probe'):
        split = manifest['splits'][name]
        digest = hashlib.sha256()
        with (path.parent / split['bin']).open('rb') as file:
            while block := file.read(1024 * 1024):
                digest.update(block)
        if digest.hexdigest() != split['sha256']:
            raise ValueError(f'manifest checksum mismatch for {name}')
        if 'jsonl' in split or 'jsonl_sha256' in split:
            if not split.get('jsonl') or not split.get('jsonl_sha256'):
                raise ValueError(f'manifest JSONL provenance is incomplete for {name}')
            digest = hashlib.sha256()
            with (path.parent / split['jsonl']).open('rb') as file:
                while block := file.read(1024 * 1024):
                    digest.update(block)
            if digest.hexdigest() != split['jsonl_sha256']:
                raise ValueError(f'manifest JSONL checksum mismatch for {name}')
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('data/tinystories/manifest.json'))
    parser.add_argument('--prepare-data', action='store_true')
    parser.add_argument('--data-dir', type=Path, default=Path('data/tinystories'))
    parser.add_argument('--train-stories', type=int, default=100000)
    parser.add_argument('--validation-stories', type=int, default=2000)
    parser.add_argument('--revision', default='main')
    parser.add_argument('--checkpoint-dir', type=Path, default=Path('checkpoints'))
    parser.add_argument('--log-dir', type=Path, default=Path('logs'))
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--init-weights', type=Path)
    parser.add_argument('--smoke', action='store_true', help='Permit a small CPU/data smoke run; not generalization evidence')
    defaults = TrainConfig()
    for name in ('vocab_size', 'd_model', 'd_ff', 'num_heads', 'seed', 'seq_len', 'batch_size', 'max_steps',
                 'warmup_steps', 'gradient_accumulation', 'fixed_K', 'eval_interval', 'checkpoint_interval', 'head_chunk_size'):
        parser.add_argument('--' + name.replace('_', '-'), type=int, default=getattr(defaults, name))
    for name in ('if_k', 'lr', 'weight_decay', 'grad_clip', 'depth_warmup_fraction'):
        parser.add_argument('--' + name.replace('_', '-'), type=float, default=getattr(defaults, name))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--backend', choices=('fla', 'reference'), default='fla')
    parser.add_argument('--precision', choices=('fp32', 'bf16', 'fp16'), default='fp32')
    parser.add_argument('--depth-mode', choices=('fixed', 'random'), default='random')
    parser.add_argument('--attn-style', choices=('legacy', 'gla'), default='legacy',
                        help="'gla' = decoupled forget gate + q scaling + head norm + std-0.02 init")
    parser.add_argument('--no-quantize', dest='quantize', action='store_false',
                        help='Full-precision FFN inputs (skip IF spike quantization)')
    parser.add_argument('--no-decay-1d', action='store_true', help='No weight decay on norm scales/biases')
    parser.add_argument('--compile', action='store_true', help='torch.compile the FFN/RMSNorm modules')
    args = parser.parse_args(argv)
    if args.resume and args.init_weights:
        parser.error('--resume and --init-weights are mutually exclusive')
    if torch.device(args.device).type == 'cpu' and not args.smoke:
        parser.error('CPU training requires --smoke with explicit small dimensions and step count')
    if torch.device(args.device).type == 'cpu' and (
            args.d_model > 64 or args.seq_len > 64 or args.batch_size > 8 or args.max_steps > 50):
        parser.error('CPU smoke must be small: --d-model <=64, --seq-len <=64, --batch-size <=8, --max-steps <=50')
    if not args.smoke and (args.train_stories < 100000 or args.validation_stories < 2000):
        parser.error('small corpora require --smoke')
    from src.data.dataset import BinaryDataset, prepare_tinystories
    if args.prepare_data:
        args.manifest = Path(prepare_tinystories(output_dir=str(args.data_dir), seq_len=args.seq_len,
            train_stories=args.train_stories, validation_stories=args.validation_stories,
            seed=args.seed, revision=args.revision, smoke_allow_small=args.smoke))
    manifest = load_manifest(args.manifest)
    if not args.smoke and any(manifest['splits'][key]['stories'] < minimum
                             for key, minimum in (('train', 100000), ('validation', 2000))):
        parser.error('manifest corpus is too small; use --smoke for development only')
    if not args.smoke and not 100 <= args.eval_interval <= 250:
        parser.error('normal training requires --eval-interval between 100 and 250')
    values = {key: getattr(args, key) for key in asdict(defaults) if key != 'data_hash'}
    config = TrainConfig(**values, data_hash=manifest['data_hash'])
    if torch.device(config.device).type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; use a CUDA host or an explicit small CPU --smoke run')
    seed_everything(config.seed)
    from src.models.architecture import SpikingGLATransformer
    from src.models.quantized_linear import AdaptiveIFLinear
    from src.models.training_gla import configure_gla_backend
    model = SpikingGLATransformer(vocab_size=config.vocab_size, d_model=config.d_model,
                                  d_ff=config.d_ff, num_heads=config.num_heads, device=config.device,
                                  attn_style=config.attn_style)
    for module in model.modules():
        if isinstance(module, AdaptiveIFLinear):
            module.k = config.if_k
            module.quantize = config.quantize
    configure_gla_backend(model, backend=config.backend)
    loaders = {}
    for name in ('train', 'validation', 'train_probe'):
        dataset = BinaryDataset(args.manifest.resolve().parent / manifest['splits'][name]['bin'], seq_len=config.seq_len)
        loaders[name] = DataLoader(dataset, batch_size=config.batch_size, shuffle=name == 'train',
                                  drop_last=False, num_workers=0, generator=torch.Generator().manual_seed(config.seed))
    trainer = Trainer(model, loaders['train'], loaders['validation'], loaders['train_probe'], config,
                      checkpoint_dir=args.checkpoint_dir, log_dir=args.log_dir)
    if args.resume:
        trainer.load_checkpoint(args.resume)
    if args.init_weights:
        trainer.load_checkpoint(args.init_weights, weights_only=True)
    print(json.dumps({'config': asdict(config), 'smoke': args.smoke,
                      'warning': 'smoke runs are not generalization evidence' if args.smoke else None}))
    trainer.fit()
    print(json.dumps({'step': trainer.global_step, 'best_validation_ce': trainer.best_ce,
                      'selected_K': trainer.selected_K, 'checkpoint': str(args.checkpoint_dir / 'best.pt')}))


if __name__ == '__main__':
    main()
