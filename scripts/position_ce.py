"""Held-out CE by context position: does the model use its context?

    python scripts/position_ce.py --iters 1 3 8 ckpt_a.pt ckpt_b.pt [--hf HuggingFaceTB/SmolLM2-135M]

Evaluates evenly spaced 2048-token windows of the FineWeb-Edu validation split with the parallel
solve (what training and eval use) and reports mean CE over all positions and per position
bucket. A model that uses its context gets steadily better with position (SmolLM2-135M:
4.11 at 0-16 -> 2.62 at 1024-2048); a flat curve means the mixers carry little information.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference.checkpoints import load_checkpoint  # noqa: E402

BUCKETS = [(0, 16), (16, 64), (64, 256), (256, 1024), (1024, 2048)]


def windows(manifest: Path, sequences: int, seq_len: int):
    meta = json.loads(manifest.read_text())
    data = np.memmap(manifest.parent / meta['splits']['validation']['bin'], dtype=np.uint16, mode='r')
    starts = np.linspace(0, len(data) - seq_len - 2, sequences).astype(int)
    return torch.tensor(np.stack([data[s:s + seq_len + 1] for s in starts]).astype(np.int64))


def summarize(ce: torch.Tensor):
    out = {'all': float(ce.mean())}
    for a, b in BUCKETS:
        if a < ce.shape[1]:
            out[f'{a}-{b}'] = float(ce[:, a:b].mean())
    return out


@torch.no_grad()
def per_token_ce(logits_fn, ids, batch):
    inp, tgt = ids[:, :-1], ids[:, 1:]
    rows = []
    for i in range(0, ids.shape[0], batch):
        logits = logits_fn(inp[i:i + batch]).float()
        rows.append(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt[i:i + batch].reshape(-1),
                                    reduction='none').view(logits.shape[:2]))
    return torch.cat(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('checkpoints', nargs='*', type=Path)
    parser.add_argument('--hf', nargs='*', default=[], help='Hugging Face reference models')
    parser.add_argument('--iters', type=int, nargs='+', default=[1, 8])
    parser.add_argument('--manifest', type=Path, default=Path('data/fineweb_edu_1p2b/manifest.json'))
    parser.add_argument('--sequences', type=int, default=16)
    parser.add_argument('--seq-len', type=int, default=2048)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    ids = windows(args.manifest, args.sequences, args.seq_len).to(args.device)
    results = []
    autocast = torch.autocast(args.device.split(':')[0], dtype=torch.bfloat16, enabled=args.device != 'cpu')
    with autocast:
        for path in args.checkpoints:
            model, _ = load_checkpoint(path, device=args.device)
            for iters in args.iters:
                ce = per_token_ce(lambda x: model.logits(x, max_iters=iters, tol=0)[0], ids, args.batch)
                results.append({'model': str(path), 'iters': iters, **summarize(ce)})
                print(json.dumps(results[-1]), flush=True)
            del model
        for name in args.hf:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(args.device).eval()
            ce = per_token_ce(lambda x: model(input_ids=x).logits, ids, args.batch)
            results.append({'model': name, 'iters': None, **summarize(ce)})
            print(json.dumps(results[-1]), flush=True)
            del model
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({'sequences': args.sequences, 'seq_len': args.seq_len,
                                           'results': results}, indent=2) + '\n')
    return results


if __name__ == '__main__':
    main()
