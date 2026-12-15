"""python infer.py generate|verify --checkpoint PATH  (CPU by default).

generate  prompt -> text with per-token iteration counts and residuals.
verify    gate G9: parallel solve == token-by-token recurrence (max |Δlogit| <= 1e-3 at the
          fixed point) and state bytes independent of iterations. Legacy checkpoints fail loudly.
          Also reports (outside G9) whether exact decoding reproduces the K-iteration solve.

generate --exact decodes with one core state per iteration and exactly --max-iters (default 8)
iterations per token: the same function as the K-iteration parallel solve used in training and
eval. Use it for trained checkpoints whose core does not converge (G9 parity fails); the default
fixed-point recurrence only matches the parallel solve at a converged fixed point.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

from .checkpoints import load_checkpoint
from .engine import InferenceEngine

EXACT_DEFAULT_ITERS = 8   # the iteration count of val_ce_iters8, and solve_max in training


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
def verify_exact(model, ids, iters=EXACT_DEFAULT_ITERS, tolerance=1e-3):
    """Exact decoding vs the fixed-count parallel solve: token by token, and prefill + steps."""
    parallel, _ = model.logits(ids, max_iters=iters, tol=0)
    state, outputs = model.init_state(ids.shape[0], ids.device, iterations=iters), []
    for t in range(ids.shape[1]):
        out, state, _ = model.step(ids[:, t], state)
        outputs.append(out)
    stepwise = float((torch.stack(outputs, 1) - parallel).abs().max())
    half = max(1, ids.shape[1] // 2)
    out, state, _ = model.prefill(ids[:, :half], model.init_state(ids.shape[0], ids.device, iterations=iters))
    outputs = [out]
    for t in range(half, ids.shape[1]):
        out, state, _ = model.step(ids[:, t], state)
        outputs.append(out)
    prefilled = float((torch.stack(outputs, 1) - parallel[:, half - 1:]).abs().max())
    return {'iterations': iters, 'stepwise_max_abs_logit_difference': stepwise,
            'prefill_then_step_max_abs_logit_difference': prefilled, 'logit_tolerance': tolerance,
            'state_bytes': state.nbytes, 'passed': max(stepwise, prefilled) <= tolerance}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--checkpoint', type=Path, required=True)
    common.add_argument('--device', default='cpu')
    common.add_argument('--threads', type=int, default=4)
    common.add_argument('--output', type=Path)
    common.add_argument('--max-iters', type=int)
    common.add_argument('--tol', type=float)
    common.add_argument('--backend', choices=['auto', 'fla', 'reference'],
                        help="mixer kernel override; trained checkpoints store 'fla' (CUDA only), so use "
                             "'auto' or 'reference' on CPU")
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
    generation.add_argument('--exact', action='store_true',
                            help=f'one core state per iteration; exactly --max-iters (default {EXACT_DEFAULT_ITERS}) '
                                 'iterations per token, matching the parallel solve (tol is ignored)')
    check = sub.add_parser('verify', parents=[common])
    check.add_argument('--tokens', type=int, default=24)
    check.add_argument('--verify-iters', type=int, default=200)
    check.add_argument('--verify-tol', type=float, default=1e-7)
    check.add_argument('--exact-iters', type=int, default=EXACT_DEFAULT_ITERS)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    model, checkpoint = load_checkpoint(args.checkpoint, device=args.device, backend=args.backend)
    record = {'checkpoint': str(args.checkpoint.resolve()), 'config': checkpoint['config'],
              'parameters': sum(p.numel() for p in model.parameters()), 'device': args.device}
    if args.command == 'verify':
        torch.manual_seed(0)
        ids = torch.randint(0, model.config.vocab_size, (1, args.tokens), device=args.device)
        record['verification'] = verify(model, ids, args.verify_iters, args.verify_tol)
        record['exact_decoding'] = verify_exact(model, ids, args.exact_iters)
    else:
        tokenizer = None
        if args.prompt is not None:
            from ..data.tokenizer import load_tokenizer
            tokenizer = load_tokenizer(local_dir=args.tokenizer_dir)
            ids = tokenizer.encode(args.prompt).tolist()
        else:
            ids = [int(t) for t in args.prompt_ids.split(',')]
        max_iters = EXACT_DEFAULT_ITERS if args.exact and args.max_iters is None else args.max_iters
        engine = InferenceEngine(model, max_iters, args.tol, args.chunk_size,
                                 args.trajectories, args.spike_noise, exact=args.exact)
        started = time.perf_counter()
        # Sampling draws on the logits' device, so the generator must live there too.
        out, stats = engine.generate(torch.tensor([ids]), args.max_new_tokens, args.temperature, args.top_k,
                                     args.top_p, args.repetition_penalty, model.config.eos_id,
                                     torch.Generator(device=args.device).manual_seed(args.seed))
        new = out[0, len(ids):].tolist()
        record.update(exact=args.exact, max_iters=engine.max_iters,
                      prompt_ids=ids, token_ids=new, elapsed_seconds=time.perf_counter() - started,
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
