"""Reproducible small TinyStories diagnostic, not a benchmark-quality evaluation.

Explicitly downloads only the requested public train/validation rows and caches
them under ignored data/. The checkpoint files themselves contain no provenance.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
from urllib.parse import urlencode
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from src.inference.checkpoints import checkpoint_paths, load_checkpoint
from src.inference.engine import InferenceEngine
from src.inference.evaluation import Example, evaluate, load_examples, overlap, tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stories', type=int, default=8)
    parser.add_argument('--max-tokens', type=int, default=128)
    parser.add_argument('--padding-stories', type=int, default=2,
                        help='Number of candidate training stories for the 2048-token padding probe')
    parser.add_argument('--output', type=Path, default=Path('reports/checkpoint_audit.json'))
    args = parser.parse_args()
    if not 1 <= args.stories <= 100 or args.max_tokens < 2 or not 1 <= args.padding_stories <= args.stories:
        parser.error('Use 1..100 stories and at least 2 tokens')
    torch.set_num_threads(1)
    torch.manual_seed(42)
    cache = Path('data/checkpoint_audit')
    cache.mkdir(parents=True, exist_ok=True)
    sources = []
    for split in ('train', 'validation'):
        url = 'https://datasets-server.huggingface.co/rows?' + urlencode(dict(
            dataset='roneneldan/TinyStories', config='default', split=split,
            offset=0, length=args.stories))
        path = cache / f'{split}_{args.stories}.jsonl'
        if not path.exists():
            print(f'Downloading {args.stories} {split} stories', flush=True)
            with urlopen(url, timeout=45) as response:
                payload = json.load(response)
            path.write_text(''.join(json.dumps(dict(text=r['row']['text'], row_idx=r['row_idx']),
                ensure_ascii=False) + '\n' for r in payload['rows']), encoding='utf-8')
        sources.append(dict(split=split, url=url, path=str(path.resolve()),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    train = load_examples(sources[0]['path'], max_tokens=args.max_tokens)
    heldout = load_examples(sources[1]['path'], max_tokens=args.max_tokens)
    result = dict(torch=str(torch.__version__), threads=1, device='cpu', sources=sources,
                  cpu_projection='per-row fp32 bmm', kl_signal_dtype='float64',
                  stories_per_split=args.stories, max_tokens_per_story=args.max_tokens,
                  provenance='Train records are candidates from the notebook first-1000 path; actual training data not saved.',
                  overlap=overlap(train, heldout), checkpoints=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    paths = checkpoint_paths()
    for path in paths:
        print(f'Auditing {path.name}', flush=True)
        model, info = load_checkpoint(path)
        runner = InferenceEngine(model, K=4)
        row = dict(model=info)
        for name, data, objective in [('train_candidate_next', train, 'next'),
                ('heldout_next', heldout, 'next'), ('heldout_identity', heldout, 'identity')]:
            row[name] = evaluate(runner, data, objective=objective)
            print(f"  {name}: CE={row[name]['real']['cross_entropy']:.4f}", flush=True)
        row['heldout_K1'] = evaluate(InferenceEngine(model, K=1), heldout)
        result['checkpoints'].append(row)
        save()
        if path != paths[-1]:
            del model, runner
    print('Comparing real per-token halting policies on latest checkpoint', flush=True)
    result['halting'] = []
    for signal, threshold in [('hidden', .01), ('hidden', .1), ('hidden', 1.0), ('kl', .01)]:
        runner = InferenceEngine(model, K=4, halt=signal, halt_threshold=threshold)
        scores = evaluate(runner, heldout)
        scores['ce_delta_from_full'] = scores['real']['cross_entropy'] - row['heldout_next']['real']['cross_entropy']
        result['halting'].append(scores)
        print(f"  {signal} threshold={threshold}: CE={scores['real']['cross_entropy']:.4f}, ticks={scores['mean_ticks']:.3f}", flush=True)
        save()
    print('Measuring padding dilution and fixed-K variation', flush=True)
    raw_train = load_examples(sources[0]['path'], max_tokens=512)[:args.padding_stories]
    result['padding_probe_stories'] = len(raw_train)
    padded = []
    for e in raw_train:
        real_ids = torch.cat([e.ids, torch.tensor([50256])])
        ids = torch.full((2048,), 50256, dtype=torch.long)
        ids[:len(real_ids)] = real_ids
        padded.append(Example(ids, torch.arange(len(ids)) < len(real_ids)))
    result['padding_2048'] = evaluate(InferenceEngine(model, K=4), padded)
    result['fixed_K'] = [dict(K=4, **{k:v for k,v in row['heldout_next'].items() if k != 'K'})]
    result['fixed_K_train_candidate'] = [row['train_candidate_next']]
    for K in (2, 3):
        result['fixed_K'].append(evaluate(InferenceEngine(model, K=K), heldout))
    for K in (1, 2, 3):
        result['fixed_K_train_candidate'].append(evaluate(InferenceEngine(model, K=K), train))
    result['fixed_K'].append(row['heldout_K1'])
    for scores in result['fixed_K'] + result['fixed_K_train_candidate']:
        values = scores['example_cross_entropies']
        scores['story_ce_stddev'] = statistics.stdev(values) if len(values)>1 else 0
    # Controlled identity probe on unseen token IDs differentiates general copying
    # from memorizing a small collection of natural-language training stories.
    random_ids = torch.randint(100, 50256, (128,), generator=torch.Generator().manual_seed(19))
    random_example = [Example(random_ids, torch.ones_like(random_ids, dtype=torch.bool))]
    result['random_next'] = evaluate(InferenceEngine(model, K=4), random_example)
    result['random_identity'] = evaluate(InferenceEngine(model, K=4), random_example, objective='identity')
    save()
    print(f'Saved {args.output}', flush=True)


if __name__ == '__main__':
    main()
