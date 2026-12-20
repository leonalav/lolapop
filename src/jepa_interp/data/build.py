"""Build the program splits.   python -m jepa_interp.data.build --config configs/base.yaml

Writes {train,val_D1..D3,test_D1..D4}.jsonl, stats.json and VERSION to data_dir, then audits them (gate G0).
A normalized hash is used once across all levels and splits. Programs with a prompt over max_prompt tokens, an
answer over m_slots tokens or, in D1-D3, a trace over max_trace tokens are dropped and counted. D4 is test-only
and exempt from the trace cap, which 96% of it would exceed (docs/DEVIATIONS.md).
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import multiprocessing
import os
from pathlib import Path
import random

import numpy as np

from ..config import Config, load_config
from .execute import execute
from .format import direct_prompt
from .generate import LEVELS, Example, generate_program

VERSION = 1
CHUNK = 500
TRAIN_LEVELS = ('D1', 'D2', 'D3')


def _chunk(job):
    seed, level, index = job
    rng = random.Random(f'{seed}-{level}-{index}')
    return [e for e in (generate_program(rng, level) for _ in range(CHUNK)) if e]


def read_split(data_dir, split: str) -> list[Example]:
    with open(Path(data_dir) / f'{split}.jsonl') as file:
        return [Example(**json.loads(line)) for line in file]


def split_names(level):
    return (['test_' + level] + (['val_' + level, 'train'] if level in TRAIN_LEVELS else []))


def build(config: Config, tokenizer, workers: int | None = None) -> dict:
    out = Path(config.data_dir)
    out.mkdir(parents=True, exist_ok=True)
    size = {'test': config.n_test, 'val': config.n_val, 'train': config.n_train}
    splits, seen, stats = {}, set(), {'levels': {}}
    count = lambda texts: [len(ids) for ids in tokenizer(texts, add_special_tokens=False)['input_ids']]
    with multiprocessing.get_context('spawn').Pool(workers or os.cpu_count()) as pool:
        for level in LEVELS:
            names = split_names(level)
            need = sum(size[n.split('_')[0]] for n in names)
            kept, lengths, dropped = [], [], Counter()
            jobs = ((config.seed, level, i) for i in range(1_000_000))
            # A bounded window of jobs keeps the pool busy without generating far more than is needed.
            for window in iter(lambda: [j for _, j in zip(range(4 * pool._processes), jobs)], []):
                for examples in pool.map(_chunk, window, chunksize=1):
                    if not examples or len(kept) >= need:
                        continue
                    token_counts = zip(count([direct_prompt(e) for e in examples]), count([e.trace_str for e in examples]),
                                       count([e.answer_str for e in examples]))
                    for e, (prompt, trace, answer) in zip(examples, token_counts):
                        if len(kept) >= need:
                            break
                        reason = ('duplicate' if e.nhash in seen else 'prompt_too_long' if prompt > config.max_prompt else
                                  'answer_too_long' if answer > config.m_slots else
                                  'trace_too_long' if level in TRAIN_LEVELS and trace > config.max_trace else None)
                        if reason:
                            dropped[reason] += 1
                            continue
                        seen.add(e.nhash)
                        kept.append(e)
                        lengths.append((prompt, trace, answer))
                if len(kept) >= need:
                    break
            start = 0
            for name in names:
                end = start + size[name.split('_')[0]]
                splits.setdefault(name, []).extend(kept[start:end])
                start = end
            steps = Counter(e.steps for e in kept)
            stats['levels'][level] = {
                'kept': len(kept), 'dropped': dict(dropped), 'mean_steps': float(np.mean([e.steps for e in kept])),
                'steps': {str(s): steps[s] for s in sorted(steps)},
                'answer_types': dict(Counter(type(e.answer).__name__ for e in kept)),
                'most_common_answers': Counter(e.answer_str for e in kept).most_common(5),
                'token_percentiles_50_90_99_100': {
                    name: np.percentile([row[j] for row in lengths], [50, 90, 99, 100]).round(1).tolist()
                    for j, name in enumerate(('prompt', 'trace', 'answer'))}}
            print(level, json.dumps({k: v for k, v in stats['levels'][level].items() if k != 'steps'}), flush=True)
    random.Random(config.seed).shuffle(splits['train'])
    stats['splits'] = {name: len(examples) for name, examples in splits.items()}
    for name, examples in splits.items():
        (out / f'{name}.jsonl').write_text(''.join(json.dumps(asdict(e)) + '\n' for e in examples))
    (out / 'stats.json').write_text(json.dumps(stats, indent=1) + '\n')
    (out / 'VERSION').write_text(f'{VERSION}\n')
    return stats


def audit(config: Config, count: int = 2000) -> dict:
    """Re-run random examples in the isolated worker; look for hashes shared between splits."""
    names = [n for level in LEVELS for n in split_names(level) if n != 'train'] + ['train']
    splits = {name: read_split(config.data_dir, name) for name in names}
    owners = Counter(h for examples in splits.values() for h in {e.nhash for e in examples})
    everything = [e for examples in splits.values() for e in examples]
    sample = random.Random(config.seed + 1).sample(everything, min(count, len(everything)))
    agree = 0
    for e in sample:
        result = execute(e.src)
        agree += result.ok and result.final_vars.get(e.query) == e.answer and result.steps == e.steps
    return {'audited': len(sample), 'agree': agree, 'hashes_in_two_splits': sum(n > 1 for n in owners.values()),
            'split_sizes': {name: len(examples) for name, examples in splits.items()}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    config = load_config(parser.parse_args(argv).config)
    from transformers import AutoTokenizer
    from ..gates import record
    build(config, AutoTokenizer.from_pretrained(config.model_id, revision=config.model_revision))
    result = audit(config)
    record(config, 'G0 Data', result['agree'] == result['audited'] and result['hashes_in_two_splits'] == 0, result)


if __name__ == '__main__':
    main()
