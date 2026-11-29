"""Run as python -m src.inference, or python infer.py, from the repository root."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

from .checkpoints import DEFAULT_CHECKPOINT_DIR, checkpoint_paths, load_checkpoint
from .engine import InferenceEngine
from .evaluation import evaluate, load_examples, overlap, tokenizer, verify


def main(argv=None):
    parser = argparse.ArgumentParser(description='Stateful CPU inference and checkpoint diagnostics')
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT_DIR,
                        help='Checkpoint file or directory (generation selects latest numbered file)')
    common.add_argument('--threads', type=int, default=1, help='CPU intra-op threads; default avoids small-matmul overhead')
    common.add_argument('--num-heads', type=int, default=8)
    common.add_argument('--if-k', type=float, default=None, help='Override training IF divisor; bare checkpoint default is .5')
    common.add_argument('--chunk-size', type=int, default=32)
    common.add_argument('--output', type=Path, help='Save JSON results')
    sub = parser.add_subparsers(dest='command', required=True)
    generation = sub.add_parser('generate', parents=[common])
    prompt = generation.add_mutually_exclusive_group(required=True)
    prompt.add_argument('--prompt')
    prompt.add_argument('--prompt-ids', help='Comma-separated token IDs (no tokenizer dependency)')
    generation.add_argument('--max-new-tokens', type=int, default=100)
    generation.add_argument('--K', type=int, default=4)
    generation.add_argument('--temperature', type=float, default=0)
    generation.add_argument('--top-k', type=int, default=0)
    generation.add_argument('--top-p', type=float, default=1)
    generation.add_argument('--repetition-penalty', type=float, default=1)
    generation.add_argument('--halt', choices=['none', 'hidden', 'kl'], default='none')
    generation.add_argument('--halt-threshold', type=float, default=.01)
    generation.add_argument('--seed', type=int, default=42)
    sub.add_parser('verify', parents=[common], help='Verify K=1/4 on every checkpoint in a directory')
    scoring = sub.add_parser('evaluate', parents=[common], help='Compare full depth and optional halting on identical data')
    scoring.add_argument('--data', type=Path, required=True, help='Held-out JSONL/text/.pt data; no implicit downloads')
    scoring.add_argument('--train-data', type=Path, help='Training subset for memorization comparison')
    scoring.add_argument('--K', type=int, default=4)
    scoring.add_argument('--halt', choices=['none', 'hidden', 'kl'], default='hidden')
    scoring.add_argument('--halt-threshold', type=float, default=.01)
    scoring.add_argument('--identity', action='store_true', help='Also measure current-token CE to diagnose unshifted targets')
    scoring.add_argument('--max-tokens', type=int, default=512, help='Per-record cap, including first context token')
    scoring.add_argument('--pad-id', type=int, help='Exclude all matching target IDs, like training ignore_index')
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error('--threads must be positive')
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    paths = checkpoint_paths(args.checkpoint)
    results = {'torch': str(torch.__version__), 'threads': args.threads, 'device': 'cpu', 'checkpoints': []}
    if args.command == 'generate':
        paths = paths[-1:]
    if args.command == 'evaluate':
        heldout = load_examples(args.data, args.max_tokens, args.pad_id)
        train = load_examples(args.train_data, args.max_tokens, args.pad_id) if args.train_data else None
        results['data'] = str(args.data.resolve())
        results['max_tokens_per_example'] = args.max_tokens
        results['pad_id'] = args.pad_id
        if train is not None:
            results['train_data'] = str(args.train_data.resolve())
            results['overlap'] = overlap(train, heldout)
    for path in paths:
        print(f'Loading {path.name}...', file=sys.stderr, flush=True)
        model, info = load_checkpoint(path, num_heads=args.num_heads, if_k=args.if_k)
        record = {'model': info}
        if args.command == 'verify':
            record['verification'] = verify(model, chunk_size=args.chunk_size)
        elif args.command == 'generate':
            encoding = tokenizer() if args.prompt is not None else None
            ids = encoding.encode(args.prompt) if encoding else [int(t) for t in args.prompt_ids.split(',')]
            engine = InferenceEngine(model, K=args.K, chunk_size=args.chunk_size,
                                     halt=args.halt, halt_threshold=args.halt_threshold)
            start = time.perf_counter()
            generated = engine.generate(torch.tensor([ids], dtype=torch.long),
                max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                top_k=args.top_k, top_p=args.top_p, repetition_penalty=args.repetition_penalty,
                eos_token_id=50256 if encoding else None, generator=torch.Generator().manual_seed(args.seed))[0].tolist()
            record.update(token_ids=generated, elapsed_seconds=time.perf_counter()-start,
                          state_bytes=engine.new_state(1).nbytes)
            if encoding:
                record['text'] = encoding.decode([t for t in generated if t < encoding.n_vocab])
                record['unmapped_token_ids'] = [t for t in generated if t >= encoding.n_vocab]
            results['checkpoints'].append(record)
            break
        else:
            full = InferenceEngine(model, K=args.K, chunk_size=args.chunk_size)
            record['heldout_full'] = evaluate(full, heldout)
            if train is not None:
                record['train_full'] = evaluate(full, train)
            if args.identity:
                record['heldout_identity'] = evaluate(full, heldout, objective='identity')
                if train is not None:
                    record['train_identity'] = evaluate(full, train, objective='identity')
            if args.halt != 'none':
                halted = InferenceEngine(model, K=args.K, chunk_size=args.chunk_size,
                                          halt=args.halt, halt_threshold=args.halt_threshold)
                record['heldout_halted'] = evaluate(halted, heldout)
                record['halting_ce_delta'] = (record['heldout_halted']['real']['cross_entropy']
                                              - record['heldout_full']['real']['cross_entropy'])
        results['checkpoints'].append(record)
        print(f'Finished {path.name}', file=sys.stderr, flush=True)
        del model
    rendered = json.dumps(results, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + '\n', encoding='utf-8')
    print(rendered)
    return results


if __name__ == '__main__':
    main()
