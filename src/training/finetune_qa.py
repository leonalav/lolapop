"""Supervised Q&A / chat fine-tuning from a pretrained checkpoint.

    python -m src.training.finetune_qa --init runs/ab/gla/best.pt --qa-dir data/qa_tinychat \
        --out runs/qa/masked --max-steps 1000

Reuses the canonical Trainer (same loss tiling, bf16/compile handling, IF spike
settings and checkpoint format). Architecture, attention style, IF k and
quantization are taken from the init checkpoint so the fine-tuned model is the
same network; only --no-quantize may override (spike-free fine-tuning arm).
Validation/train-probe CE are answer-token CE on held-out / seen conversations.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import ConcatDataset, DataLoader

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.training.train import TrainConfig, Trainer, seed_everything  # noqa: E402


def build_model(config):
    from src.models.architecture import SpikingGLATransformer
    from src.models.quantized_linear import AdaptiveIFLinear
    from src.models.training_gla import configure_gla_backend
    model = SpikingGLATransformer(vocab_size=config.vocab_size, d_model=config.d_model, d_ff=config.d_ff,
                                  num_heads=config.num_heads, device=config.device, attn_style=config.attn_style)
    for module in model.modules():
        if isinstance(module, AdaptiveIFLinear):
            module.k, module.quantize = config.if_k, config.quantize
    configure_gla_backend(model, backend=config.backend)
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--init', type=Path, required=True, help='pretrained checkpoint (weights only are used)')
    parser.add_argument('--qa-dir', type=Path, nargs='+', required=True,
                        help='one or more prepared Q&A dirs; training concatenates them, validation uses the first')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--loss-on', choices=('answer', 'all'), default='answer',
                        help="'answer' = assistant replies + EOS only; 'all' = every real token")
    parser.add_argument('--story-mix', type=float, default=.25,
                        help='fraction of training rows drawn from the pretraining stories (rehearsal; '
                             'round 1: 0 -> story CE 2.04 to 3.76, 0.25 -> 2.12)')
    parser.add_argument('--story-manifest', type=Path, default=Path('data/tinystories_ab/manifest.json'))
    parser.add_argument('--max-steps', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--warmup-steps', type=int, default=50)
    parser.add_argument('--weight-decay', type=float, default=.1)
    parser.add_argument('--eval-interval', type=int, default=250)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--precision', choices=('fp32', 'bf16'), default='bf16')
    parser.add_argument('--compile', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--no-quantize', action='store_true', help='fine-tune with IF spikes off')
    args = parser.parse_args(argv)

    from src.data.dataset import BinaryDataset
    from src.data.qa import MixedDataset, QARowDataset, load_manifest
    manifests = [load_manifest(d / 'manifest.json') for d in args.qa_dir]
    qa_manifest = manifests[0]
    data_hash = qa_manifest['data_hash'] if len(manifests) == 1 else hashlib.sha256(
        ''.join(m['data_hash'] for m in manifests).encode()).hexdigest()
    base = torch.load(args.init, map_location='cpu', weights_only=True)
    base_config = base['config']

    config = TrainConfig(
        vocab_size=base_config['vocab_size'], d_model=base_config['d_model'], d_ff=base_config['d_ff'],
        num_heads=base_config['num_heads'], if_k=base_config['if_k'], seed=args.seed,
        data_hash=data_hash, seq_len=qa_manifest['seq_len'], batch_size=args.batch_size,
        max_steps=args.max_steps, lr=args.lr, weight_decay=args.weight_decay, warmup_steps=args.warmup_steps,
        depth_mode='fixed', fixed_K=1, eval_interval=args.eval_interval, checkpoint_interval=args.max_steps,
        head_chunk_size=8192, device='cuda', backend='fla', precision=args.precision,
        attn_style=base_config.get('attn_style', 'legacy'),
        quantize=False if args.no_quantize else base_config.get('quantize', True),
        no_decay_1d=base_config.get('no_decay_1d', False), compile=args.compile)
    if not torch.cuda.is_available():
        raise RuntimeError('Q&A fine-tuning runs on CUDA (FLA backend)')
    seed_everything(config.seed)

    train = ConcatDataset([QARowDataset(d, 'train', args.loss_on) for d in args.qa_dir])
    if args.story_mix:
        story_manifest = json.loads(args.story_manifest.read_text())
        stories = BinaryDataset(args.story_manifest.parent / story_manifest['splits']['train']['bin'], config.seq_len)
        train = MixedDataset(train, stories, args.story_mix)
    # Held-out metrics always use answer-only CE so arms with different training losses are comparable.
    loaders = {
        'train': DataLoader(train, batch_size=config.batch_size, shuffle=True, drop_last=True, num_workers=2,
                            generator=torch.Generator().manual_seed(config.seed)),
        'validation': DataLoader(QARowDataset(args.qa_dir[0], 'validation'), batch_size=config.batch_size),
        'train_probe': DataLoader(QARowDataset(args.qa_dir[0], 'train_probe'), batch_size=config.batch_size),
    }
    model = build_model(config)
    trainer = Trainer(model, loaders['train'], loaders['validation'], loaders['train_probe'], config,
                      checkpoint_dir=args.out, log_dir=args.out)
    trainer.model.load_state_dict(base['model'])
    del base
    run_info = {'config': asdict(config), 'init': str(args.init), 'qa_dirs': [str(d) for d in args.qa_dir],
                'loss_on': args.loss_on, 'story_mix': args.story_mix, 'train_rows': len(train),
                'epochs': args.max_steps * config.batch_size / len(train)}
    (args.out / 'run.json').write_text(json.dumps(run_info, indent=2))
    print(json.dumps(run_info), flush=True)
    trainer.validate()  # step-0 answer CE of the pretrained model, for reference
    trainer.fit()
    print(json.dumps({'step': trainer.global_step, 'best_validation_ce': trainer.best_ce,
                      'checkpoint': str(args.out / 'best.pt')}), flush=True)


if __name__ == '__main__':
    main()
