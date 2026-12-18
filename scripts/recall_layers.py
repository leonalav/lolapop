"""Which attention layers carry long-range recall? No training: the donor with subsets of its attention
layers replaced by the transferred Gated DeltaNet mixers.

    python scripts/recall_layers.py --config configs/l4_qwen35.yaml

Measures each layer replaced alone and every set of one to four kept layers, on the probes of
``src.training.hybrid recall``, plus held-out CE and KL. The longest distance only runs for models that
reach ``--gate`` at the one before it. Results are appended to <output>/logs/recall_layers.jsonl, and a rerun skips
finished models.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.convert.qwen35 import DONOR_REPO, attention_layers, replace_attention  # noqa: E402
from src.data.tokenizer import load_tokenizer  # noqa: E402
from src.training.hybrid import (Run, compare, load_config, load_transferred, recall_accuracy, recall_probes,  # noqa: E402
                                 settings_for)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--config', required=True)
parser.add_argument('--distances', type=int, nargs='+', default=[256, 1024, 4096, 8192])
parser.add_argument('--count', type=int, default=50)
parser.add_argument('--gate', type=float, default=0.5)
args = parser.parse_args()

config = load_config(args.config)
run = Run(config, 'recall_layers', settings_for(config, 'distill'))
mixers = load_transferred(run)
layers = attention_layers(run.donor)
filler = torch.cat([ids.flatten() for ids, _ in run.validation]).tolist()
tokenizer = load_tokenizer(DONOR_REPO)
probes = {d: recall_probes(tokenizer, filler, d, args.count) for d in args.distances}
done = {json.loads(line)['model'] for line in run.log_path.read_text().splitlines()} if run.log_path.exists() else set()

kept_sets = [('donor', layers)]
kept_sets += [(f'replace {i}', [j for j in layers if j != i]) for i in layers]
kept_sets += [(f'keep {i}', [i]) for i in layers]
for size in (2, 4, 3):
    kept_sets += [('keep ' + '+'.join(map(str, kept)), list(kept)) for kept in combinations(layers, size)]
for name, kept in kept_sets:
    if name in done:
        continue
    model = replace_attention(run.donor, {i: mixers[i] for i in layers if i not in kept}) if kept != layers else run.donor
    model.set_compiled(False)
    score = compare(run, {'m': (model, 1)})['m']
    exact, token, previous = {}, {}, 1.0
    for d in args.distances:
        if d == args.distances[-1] and previous < args.gate:
            break
        result = recall_accuracy(run, model, 1, probes[d])
        exact[d], token[d], previous = result['exact'], result['token'], result['exact']
    run.log('recall_layers', model=name, kept=kept, ce=score['ce'], kl=score['kl'], exact=exact, token=token)
