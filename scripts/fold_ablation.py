"""Does a trained fold-in remember the evicted tokens, or do its extra weights just fit the text better? No training.

    python scripts/fold_ablation.py --config configs/l4_qwen35.yaml --variant fold_m256

Runs the model with its own fold-in state, an empty one, the state of another sequence in the batch, and no fold-in.
If another text's state does as well as its own, the gain is not memory. Text: the standard windows. Recall: the
standard probes; every batch has at least two (probes of a length that occurs once are left out, for all rows), and the
four results are for the same probes. Output: <output>/logs/fold_ablation_<variant>.jsonl.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.convert.qwen35 import DONOR_REPO, read_hybrid  # noqa: E402
from src.data.tokenizer import load_tokenizer  # noqa: E402
from src.models.fold import FoldIn  # noqa: E402
from src.training.hybrid import Run, load_config, recall_probes  # noqa: E402
from src.training.losses import shared_head_kl  # noqa: E402
from src.training.retention import build, restore_gates, settings_for, stream_hidden  # noqa: E402

READ = FoldIn.read
STATES = {
    'own': READ,
    'empty': lambda self, S, q, kept: READ(self, None if S is None else torch.zeros_like(S), q, kept),
    'another text': lambda self, S, q, kept: READ(self, None if S is None else S.roll(1, 0), q, kept),
    'no fold-in': lambda self, S, q, kept: kept,
}


def pairs(rows, size):
    """Batches of at most ``size`` and at least 2 rows; a single row is dropped."""
    if len(rows) < 2:
        return []
    parts = [rows[i:i + size] for i in range(0, len(rows), size)]
    if len(parts[-1]) == 1:
        parts[-1] = [parts[-2].pop(), *parts[-1]]
    return parts


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    parser.add_argument('--variant', required=True)
    parser.add_argument('--distances', type=int, nargs='+', default=[4096, 8192])
    args = parser.parse_args()
    config = load_config(args.config)
    s = settings_for(config, args.variant)
    run = Run(config, f'fold_ablation_{args.variant}', s)
    base, model = build(run)
    restore_gates(model, read_hybrid(run.output / args.variant / 'final.pt'))
    base.set_compiled(False)
    model.set_compiled(False)
    head = run.donor.embed_tokens.weight
    windows = [(i, l) for ids, labels in run.validation for i, l in zip(ids, labels)]
    tokenizer = load_tokenizer(DONOR_REPO)
    filler = torch.cat([ids for ids, _ in windows]).tolist()
    probes = {}
    for d in args.distances:
        groups = defaultdict(list)
        for ids, start in recall_probes(tokenizer, filler, d, s['probes']):
            groups[len(ids), start].append(ids)
        probes[d] = [(part, start) for (_, start), rows in groups.items() for part in pairs(rows, 8)]
    for name, read in STATES.items():
        FoldIn.read = read
        ce = kl = count = 0
        for part in pairs(windows, 2):
            ids, labels = (torch.stack(t).to(run.device) for t in zip(*part))
            with run.autocast():
                _, c, k, _ = shared_head_kl(stream_hidden(model, ids, s['chunk']), base(ids)['hidden'], head, labels,
                                            chunk=s['head_chunk'])
            ce, kl, count = ce + float(c), kl + float(k), count + int((labels != -100).sum())
        row = {}
        for d, batches in probes.items():
            right = total = 0
            for part, start in batches:
                ids = torch.tensor(part, device=run.device)
                with run.autocast():
                    hidden = stream_hidden(model, ids, s['chunk'])[:, start - 1:-1]
                    right += int((torch.nn.functional.linear(hidden, head).argmax(-1) == ids[:, start:]).all(-1).sum())
                total += len(part)
            row.update({f'exact_{d}': right / total, f'probes_{d}': total})
        run.log('ablation', state=name, ce=ce / count, kl_ungated=kl / count, **row)


if __name__ == '__main__':
    main()
