"""python infer.py generate|verify --checkpoint PATH  (CPU by default).

generate  prompt -> text with per-token iteration counts and residuals.
verify    gate G9: parallel solve == token-by-token recurrence (max |Δlogit| <= 1e-3 at the
          fixed point) and state bytes independent of iterations. Legacy checkpoints fail loudly.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

from .checkpoints import FORMAT, load_checkpoint
from .engine import InferenceEngine


@torch.no_grad()
def verify(model, ids, iters=200, tol=1e-7, tolerance=1e-3):
    """Compare the parallel solve and the read-iterate-commit recurrence on the same ids."""
    parallel, solved = model.logits(ids, max_iters=iters, tol=tol)
    state, outputs, residuals, counts = model.init_state(ids.shape[0], ids.device), [], [], []
    for t in range(ids.shape[1]):
        out, state, info = model.step(ids[:, t], state, iters, tol)
        outputs.append(out)
        residuals.append(float(info['residual'].max()))
        counts.append(info['iterations'])
    recurrent = torch.stack(outputs, 1)
    difference = float((recurrent - parallel).abs().max())
    sizes = sorted({model.prefill(ids[:, :8], max_iters=n, tol=0)[1].nbytes for n in (1, 4, 16)})
    return {'tokens': ids.numel(), 'max_iters': iters, 'tol': tol,
            'parallel_iterations': solved['iterations'],
            'parallel_final_max_residual': solved['residual_trace'][-1],
            'recurrent_mean_iterations': sum(counts) / len(counts),
            'recurrent_max_residual': max(residuals), 'max_abs_logit_difference': difference,
            'logit_tolerance': tolerance, 'state_bytes': sizes,
            'parity_passed': difference <= tolerance, 'state_size_passed': len(sizes) == 1,
            'passed': difference <= tolerance and len(sizes) == 1}


@torch.no_grad()
def verify_hybrid(model, ids, iters=200, tol=1e-6, tolerance=1e-3):
    """G9 for the Qwen-style hybrid: chunked prefill + one-token steps == one parallel run, and the
    state size at half and full length (equal when no attention layer is left)."""
    parallel, out = model.logits(ids, iters=iters, tol=tol)
    half = ids.shape[1] // 2
    logits, state, _ = model.prefill(ids[:, :half], max_iters=iters, tol=tol)
    outputs, sizes = [logits], [state.nbytes]
    for t in range(half, ids.shape[1]):
        logits, state, _ = model.step(ids[:, t], state, iters, tol)
        outputs.append(logits)
    sizes.append(state.nbytes)
    difference = float((torch.stack(outputs, 1) - parallel[:, half - 1:]).abs().max())
    constant = sizes[0] == sizes[1]
    has_cache = 'attention' in model.config.layer_types
    return {'tokens': ids.numel(), 'tol': tol, 'parallel_iterations': out['iterations'],
            'max_abs_logit_difference': difference, 'logit_tolerance': tolerance, 'state_bytes': sizes,
            'constant_state': constant, 'attention_layers': model.config.layer_types.count('attention'),
            'passed': difference <= tolerance and constant != has_cache}


def load_any(path, device='cpu'):
    """Either checkpoint format -> (model in eval mode, checkpoint dict, tokenizer repo)."""
    from ..convert.qwen35 import DONOR_REPO as QWEN, FORMAT as HYBRID, load_hybrid
    from ..data.tokenizer import DONOR_REPO
    kind = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    kind = kind.get('format', FORMAT) if isinstance(kind, dict) else FORMAT
    if kind == HYBRID:
        return (*load_hybrid(path, device=device), QWEN)
    return (*load_checkpoint(path, device=device), DONOR_REPO)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--checkpoint', type=Path, required=True)
    common.add_argument('--device', default='cpu')
    common.add_argument('--threads', type=int, default=4)
    common.add_argument('--output', type=Path)
    common.add_argument('--max-iters', type=int)
    common.add_argument('--tol', type=float)
    sub = parser.add_subparsers(dest='command', required=True)
    generation = sub.add_parser('generate', parents=[common])
    prompt = generation.add_mutually_exclusive_group(required=True)
    prompt.add_argument('--prompt')
    prompt.add_argument('--prompt-ids', help='comma-separated token ids (no tokenizer needed)')
    generation.add_argument('--max-new-tokens', type=int, default=64)
    generation.add_argument('--temperature', type=float, default=0.0)
    generation.add_argument('--top-k', type=int, default=0)
    generation.add_argument('--top-p', type=float, default=1.0)
    generation.add_argument('--repetition-penalty', type=float, default=1.0)
    generation.add_argument('--trajectories', type=int, default=1)
    generation.add_argument('--spike-noise', type=float, default=0.0)
    generation.add_argument('--chunk-size', type=int, default=256)
    generation.add_argument('--seed', type=int, default=42)
    generation.add_argument('--tokenizer-dir', type=Path, help='local dir with tokenizer.json + config.json')
    check = sub.add_parser('verify', parents=[common])
    check.add_argument('--tokens', type=int, default=24)
    check.add_argument('--verify-iters', type=int, default=200)
    check.add_argument('--verify-tol', type=float, help='default: 1e-7, or 1e-6 for the hybrid (its fp32 floor)')
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    model, checkpoint, tokenizer_repo = load_any(args.checkpoint, args.device)
    hybrid = hasattr(model, 'layers')
    record = {'checkpoint': str(args.checkpoint.resolve()), 'config': checkpoint['config'],
              'parameters': sum(p.numel() for p in model.parameters()), 'device': args.device}
    if args.command == 'verify':
        torch.manual_seed(0)
        ids = torch.randint(0, model.config.vocab_size, (1, args.tokens), device=args.device)
        tol = args.verify_tol or (1e-6 if hybrid else 1e-7)
        record['verification'] = (verify_hybrid if hybrid else verify)(model, ids, args.verify_iters, tol)
    else:
        tokenizer = None
        if args.prompt is not None:
            from ..data.tokenizer import load_tokenizer
            tokenizer = load_tokenizer(tokenizer_repo, local_dir=args.tokenizer_dir)
            ids = tokenizer.encode(args.prompt).tolist()
        else:
            ids = [int(t) for t in args.prompt_ids.split(',')]
        engine = InferenceEngine(model, args.max_iters, args.tol, args.chunk_size,
                                 args.trajectories, args.spike_noise)
        started = time.perf_counter()
        out, stats = engine.generate(torch.tensor([ids]), args.max_new_tokens, args.temperature, args.top_k,
                                     args.top_p, args.repetition_penalty, model.config.eos_id,
                                     torch.Generator().manual_seed(args.seed))
        new = out[0, len(ids):].tolist()
        record.update(prompt_ids=ids, token_ids=new, elapsed_seconds=time.perf_counter() - started,
                      iterations=stats.iterations, residuals=stats.residuals, state_bytes=stats.state_bytes)
        if tokenizer is not None:
            record['text'] = tokenizer.decode(new)
    rendered = json.dumps(record, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + '\n', encoding='utf-8')
    print(rendered)
    if args.command == 'verify' and not record['verification']['passed']:
        print('G9 FAILED', file=sys.stderr)
        sys.exit(1)
    return record


if __name__ == '__main__':
    main()
