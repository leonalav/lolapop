"""A/B harness: train several configs with the canonical trainer, then compare held-out behavior.

Example:
    python scripts/ab_test.py --manifest data/tinystories/manifest.json --out runs/ab --max-steps 2000

Each arm is a normal `python -m src.training.train` run (same data order, seed and schedule).
Afterwards every arm's best checkpoint is scored on the validation split with:
  - token-weighted CE overall and by position bucket (does loss fall as context grows?),
  - train-probe CE (memorization gap),
  - median forget-gate half-life per attention layer,
  - a short greedy-ish sample from a fixed prompt.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ARMS = {
    'legacy':        ['--attn-style', 'legacy', '--if-k', '0.5'],
    'gla':           ['--attn-style', 'gla', '--if-k', '0.5', '--no-decay-1d'],
    'gla_k1.5':      ['--attn-style', 'gla', '--if-k', '1.5', '--no-decay-1d'],
    'gla_fp':        ['--attn-style', 'gla', '--no-quantize', '--no-decay-1d'],
}
BUCKETS = [(0, 16), (16, 64), (64, 128), (128, 256), (256, 512)]
PROMPT = 'Once upon a time, there was a little girl named Lily. She loved to play with her red ball. One day,'


def train_arm(name, flags, args):
    run = args.out / name
    if (run / 'checkpoint_final.pt').exists():
        print(f'[{name}] already trained, skipping', flush=True)
        return
    command = [sys.executable, '-m', 'src.training.train', '--manifest', str(args.manifest),
               '--max-steps', str(args.max_steps), '--batch-size', str(args.batch_size),
               '--warmup-steps', str(args.warmup_steps), '--lr', str(args.lr),
               '--depth-mode', 'fixed', '--fixed-K', '1', '--head-chunk-size', '8192',
               '--eval-interval', '250', '--checkpoint-interval', str(args.max_steps),
               '--checkpoint-dir', str(run), '--log-dir', str(run), '--precision', args.precision,
               *(['--compile'] if args.compile else []), *flags]
    print(f'[{name}] ' + ' '.join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


@torch.no_grad()
def score(model, dataset, device, max_rows):
    sums = torch.zeros(512, dtype=torch.float64)
    counts = torch.zeros(512, dtype=torch.float64)
    rows = min(len(dataset), max_rows)
    for start in range(0, rows, 16):
        batch = [dataset[i] for i in range(start, min(rows, start + 16))]
        x = torch.stack([b[0] for b in batch]).to(device)
        y = torch.stack([b[1] for b in batch]).to(device)
        hidden = model(x, K=1, return_hidden=True)['hidden']
        ce = torch.cat([F.cross_entropy(model.lm_head(hidden[i:i + 1]).float().transpose(1, 2), y[i:i + 1],
                                        ignore_index=-100, reduction='none') for i in range(len(x))])
        mask = (y != -100)
        sums[:x.shape[1]] += (ce * mask).sum(0).double().cpu()
        counts[:x.shape[1]] += mask.sum(0).double().cpu()
    overall = (sums.sum() / counts.sum()).item()
    buckets = {f'{a}-{b - 1}': (sums[a:b].sum() / counts[a:b].sum()).item() for a, b in BUCKETS}
    return overall, buckets


@torch.no_grad()
def half_lives(model, dataset, device):
    from src.models.gla_attention import KeyTiedGLA
    x = torch.stack([dataset[i][0] for i in range(4)]).to(device)
    out = []
    def hook(module, inputs, _):
        h = inputs[0]
        if module.style == 'gla':
            g = module.project(h)[3]
        else:
            g = F.logsigmoid(-module.k_proj(h).float())
        out.append((math.log(.5) / g.clamp(max=-1e-6)).median().item())
    handles = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, KeyTiedGLA)]
    model(x, K=1)
    for h in handles:
        h.remove()
    return out


def sample(model, tokenizer, device, tokens=60):
    ids = torch.tensor([tokenizer.encode(PROMPT).tolist()], device=device)
    generator = torch.Generator(device=device).manual_seed(0)
    with torch.no_grad():
        for _ in range(tokens):
            logits = model(ids, K=1)['logits'][:, -1].float() / .7
            top = torch.topk(logits, 40)
            probs = torch.softmax(top.values, -1)
            nxt = top.indices.gather(-1, torch.multinomial(probs, 1, generator=generator))
            if nxt.item() == 50256:
                break
            ids = torch.cat([ids, nxt], 1)
    return tokenizer.decode(ids[0].tolist())[len(PROMPT):]


def evaluate(names, args):
    from src.data.dataset import BinaryDataset, GPT2Tokenizer
    from src.models.architecture import SpikingGLATransformer
    from src.models.quantized_linear import AdaptiveIFLinear
    from src.models.training_gla import configure_gla_backend
    manifest = json.loads(args.manifest.read_text())
    base = args.manifest.parent
    validation = BinaryDataset(base / manifest['splits']['validation']['bin'], 512)
    probe = BinaryDataset(base / manifest['splits']['train_probe']['bin'], 512)
    tokenizer, device, results = GPT2Tokenizer(), 'cuda', {}
    for name in names:
        state = torch.load(args.out / name / 'best_k1.pt', map_location=device, weights_only=True)
        config = state['config']
        model = SpikingGLATransformer(vocab_size=config['vocab_size'], d_model=config['d_model'],
                                      d_ff=config['d_ff'], num_heads=config['num_heads'], device=device,
                                      attn_style=config.get('attn_style', 'legacy'))
        model.load_state_dict(state['model'])
        for m in model.modules():
            if isinstance(m, AdaptiveIFLinear):
                m.k, m.quantize = config['if_k'], config.get('quantize', True)
        configure_gla_backend(model, 'fla')
        model.eval()
        val, buckets = score(model, validation, device, args.eval_rows)
        tr, _ = score(model, probe, device, args.eval_rows)
        results[name] = dict(step=state['step'], val_ce=val, probe_ce=tr, gap=val - tr, buckets=buckets,
                             half_lives=half_lives(model, validation, device),
                             sample=sample(model, tokenizer, device))
        print(json.dumps({name: results[name]}, indent=1), flush=True)
        del model
        torch.cuda.empty_cache()
    (args.out / 'ab_results.json').write_text(json.dumps(results, indent=2))
    print('\n| arm | best step | val CE | train-probe CE | gap | ' + ' | '.join(f'pos {b}' for b in results[names[0]]['buckets']) + ' | gate half-life (median, per layer) |')
    print('|' + '---|' * (6 + len(BUCKETS)))
    for name, r in results.items():
        print(f"| {name} | {r['step']} | {r['val_ce']:.3f} | {r['probe_ce']:.3f} | {r['gap']:+.3f} | "
              + ' | '.join(f'{v:.3f}' for v in r['buckets'].values())
              + ' | ' + ', '.join(f'{h:.1f}' for h in r['half_lives']) + ' |')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=ROOT / 'runs' / 'ab')
    parser.add_argument('--arms', nargs='+', default=list(ARMS), choices=list(ARMS))
    parser.add_argument('--max-steps', type=int, default=2000)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--warmup-steps', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--eval-rows', type=int, default=400)
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--precision', choices=('fp32', 'bf16'), default='bf16',
                        help='Training precision for every arm (bf16 keeps IF spike math in fp32)')
    parser.add_argument('--compile', action=argparse.BooleanOptionalAction, default=True,
                        help='torch.compile FFN/RMSNorm in every arm')
    args = parser.parse_args()
    args.manifest, args.out = args.manifest.resolve(), args.out.resolve()
    if not args.eval_only:
        for name in args.arms:
            train_arm(name, ARMS[name], args)
    evaluate(args.arms, args)


if __name__ == '__main__':
    main()
