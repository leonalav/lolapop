"""Why do the retention gates lose old facts, and does another eviction rule keep them? No training.

    python scripts/eviction_study.py trace  --config configs/l4_qwen35.yaml --variant ret_m256
    python scripts/eviction_study.py sweep  --config configs/l4_qwen35.yaml --variant ret_m256
    python scripts/eviction_study.py report --config configs/l4_qwen35.yaml --variant ret_m256 --rules 1:0 0.5:64

A rule is power:window (score log β * age^power, newest ``window`` tokens always kept), or power:window:11+15 to
apply it to those layers only and leave the others at 1:0. ``trace`` and ``sweep`` use
probes with another seed, over validation text that the standard score does not read; ``report`` uses the standard 200
probes and 8 text windows of ``src.training.retention score``. Output: <output>/logs/eviction_<command>_<variant>.jsonl.

``trace`` uses the first of ``--rules`` (default 1:0) and follows the 5 digits of the asked code in every gated layer and K/V head. At the moment a digit is evicted:
  rank   tokens seen so far with a larger log β. rank < budget: keeping the best log β would have kept it (lost on age);
         otherwise the gate itself rated it too low (lost on log β).
It also repeats the probes with the code's statement protected from eviction (everywhere, and in one layer at a time
left unprotected), which shows whether eviction explains the misses and which layers matter.
"""
import argparse
import copy
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.convert.qwen35 import DONOR_REPO, read_hybrid  # noqa: E402
from src.data.tokenizer import load_tokenizer  # noqa: E402
from src.training.hybrid import Run, load_config, recall_probes  # noqa: E402
from src.training.losses import shared_head_kl  # noqa: E402
from src.training.retention import (Cache, build, gates, restore_gates, settings_for, stream_hidden,  # noqa: E402
                                    streamed_recall)

TUNE_SEED = 1000
SWEEP = [(1., 0), (.75, 0), (.5, 0), (.25, 0), (0., 0), (.75, 64), (.5, 64), (.25, 64), (0., 64), (.25, 128), (0., 128)]


def rule(text):
    power, window, *layers = text.split(':')
    return float(power), int(window), *(tuple(map(int, part.split('+'))) for part in layers)


@contextmanager
def use(model, budget, power, window, layers=None):
    """Bound the cache with a rule on all gated layers, or on ``layers`` only."""
    if layers is None:
        with Cache(model, budget, power=power, window=window):
            yield
        return
    with Cache(model, budget, power=1., window=0):
        mixers = [model.layers[i].mixer for i in layers]
        for mixer in mixers:
            mixer.config = copy.copy(model.config)
            mixer.config.retention_power, mixer.config.retention_window = power, window
        try:
            yield
        finally:
            for mixer in mixers:
                mixer.config = model.config


def find(ids, piece):
    """First position of ``piece`` in ``ids``."""
    return next(i for i in range(len(ids)) if ids[i:i + len(piece)] == piece)


@contextmanager
def watch_gates(model, protect=None):
    """Collect each gated layer's log β [B,KV,T] over the chunks. ``protect``: layer -> bool [B,T]; those tokens get
    log β = 0, the best possible score, so they are never evicted (inference never reads log β elsewhere)."""
    seen, hooks = defaultdict(list), []
    for i, gate in gates(model).items():
        def hook(_, __, out, i=i):
            if protect is not None and i in protect:
                start = sum(part.shape[-1] for part in seen[i])
                out = out.masked_fill(protect[i][:, None, start:start + out.shape[-1]], 0.)
            seen[i].append(out)
            return out
        hooks.append(gate.register_forward_hook(hook))
    try:
        yield seen
    finally:
        for hook in hooks:
            hook.remove()


def batches(probes, size):
    groups = defaultdict(list)
    for ids, start in probes:
        groups[len(ids), start].append(ids)
    for (_, start), rows in groups.items():
        for i in range(0, len(rows), size):
            yield rows[i:i + size], start


@torch.no_grad()
def read(run, model, ids, start, chunk):
    """Stream a batch of probes. -> (answer right [B], per chunk: tokens seen and positions kept per layer)."""
    state, hidden, history = None, [], []
    with run.autocast():
        for part in ids.split(chunk, 1):
            out = model(part, state=state, output_state=True)
            state = out['state']
            hidden.append(out['hidden'])
            history.append((state.position, {i: state.layers[i][3] for i in gates(model)}))
        hidden = torch.cat(hidden, 1)[:, start - 1:-1]
        predicted = torch.nn.functional.linear(hidden, run.donor.embed_tokens.weight).argmax(-1)
    return (predicted == ids[:, start:]).all(-1), history


@torch.no_grad()
def trace(run, model, probes, distance, budget, chunk, batch, power=1., window=0, oracles=True):
    layers, size = list(gates(model)), 5
    records, protected = [], defaultdict(int)
    for rows, start in batches(probes, batch):
        ids = torch.tensor(rows, device=run.device)
        spans = [find(row, row[start:]) for row in rows]                    # the statement's copy of the answer
        length = len(rows[0]) - start
        digits = torch.tensor([[s + length - size + j for j in range(size)] for s in spans], device=run.device)
        assert int(digits.max()) < chunk and all(s < start for s in spans)
        with Cache(model, budget, power=power, window=window), watch_gates(model) as seen:
            right, history = read(run, model, ids, start, chunk)
        before = [(n, kept) for n, kept in history if n < start]            # what the question can still read
        for i in layers:
            beta = torch.cat(seen[i], -1)                                   # [B,KV,T]
            own = beta.gather(2, digits[:, None].expand(-1, beta.shape[1], -1))      # [B,KV,5]
            gone = torch.zeros_like(own, dtype=torch.long)                  # tokens seen when evicted, 0 = still held
            rank = torch.zeros_like(gone)
            for n, kept in before:
                held = (kept[i][:, :, None] == digits[:, None, :, None]).any(-1)
                new = ~held & (gone == 0)
                better = (beta[:, :, None, :n] > own[..., None]).sum(-1)
                gone, rank = torch.where(new, n, gone), torch.where(new, better, rank)
            n, kept = before[-1]
            survivors = beta.gather(2, kept[i])
            recent = kept[i] >= n - 256
            for b in range(len(rows)):
                for h in range(beta.shape[1]):
                    old = survivors[b, h][~recent[b, h]]
                    records.append(dict(
                        right=bool(right[b]), layer=i, head=h, gone=gone[b, h].tolist(), rank=rank[b, h].tolist(),
                        log_beta=own[b, h].tolist(), final_rank=(beta[b, h, None, :n] > own[b, h, :, None]).sum(-1).tolist(),
                        survivors_median=float(survivors[b, h].median()),
                        survivors_old=float(old.median()) if len(old) else None,
                        all_median=float(beta[b, h, :n].median()), recent_share=float(recent[b, h].float().mean())))
        # Oracles: the whole asked statement is safe in all layers, or in all but one.
        statement = torch.zeros_like(ids, dtype=torch.bool)
        for b, s in enumerate(spans):
            statement[b, max(0, s - 8):s + length] = True
        sets = {'all': layers, **{f'all but {i}': [j for j in layers if j != i] for i in layers}} if oracles else {}
        for name, safe in sets.items():
            with Cache(model, budget, power=power, window=window), watch_gates(model, {i: statement for i in safe}):
                protected[name] += int(read(run, model, ids, start, chunk)[0].sum())
    per_probe = len(layers) * run.donor.config.attn_kv_heads
    exact = sum(r['right'] for r in records) / per_probe / len(probes)
    run.log('trace', distance=distance, power=power, window=window, probes=len(probes), exact=exact,
            protected={k: v / len(probes) for k, v in protected.items()})
    for i in layers:
        for h in range(run.donor.config.attn_kv_heads):
            row = {}
            for name, right in (('miss', False), ('hit', True)):
                rs = [r for r in records if r['layer'] == i and r['head'] == h and r['right'] == right]
                if not rs:
                    continue
                gone = torch.tensor([r['gone'] for r in rs]).flatten()
                rank = torch.tensor([r['rank'] for r in rs]).flatten()
                lost = gone > 0
                q = lambda key: float(torch.tensor([r[key] for r in rs if r[key] is not None]).float().median())  # noqa: E731
                row[name] = dict(
                    held=float((~lost).float().mean()), lost_on_age=float((lost & (rank < budget)).float().mean()),
                    lost_on_beta=float((lost & (rank >= budget)).float().mean()),
                    gone_at_median=float(gone[lost].float().median()) if lost.any() else None,
                    top_budget_at_end=float((torch.tensor([r['final_rank'] for r in rs]) < budget).float().mean()),
                    log_beta=q('log_beta'), survivors=q('survivors_median'), survivors_old=q('survivors_old'),
                    all=q('all_median'), recent_share=q('recent_share'))
            run.log('trace_head', distance=distance, power=power, window=window, layer=i, head=h, **row)
    return records


@torch.no_grad()
def text(run, base, model, windows, budget, rules):
    totals, count = defaultdict(lambda: [0., 0.]), 0
    for ids, labels in windows:
        ids, labels = ids.to(run.device), labels.to(run.device)
        with run.autocast():
            full = base(ids)['hidden']
            for each in rules:
                with use(model, budget, *each):
                    hidden = stream_hidden(model, ids, run.s['chunk'])
                _, ce, kl, _ = shared_head_kl(hidden, full, run.donor.embed_tokens.weight, labels, chunk=run.s['head_chunk'])
                totals[each][0] += float(ce)
                totals[each][1] += float(kl)
        count += int((labels != -100).sum())
    return {k: {'ce': ce / count, 'kl_ungated': kl / count} for k, (ce, kl) in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('trace', 'sweep', 'report'))
    parser.add_argument('--config', required=True)
    parser.add_argument('--variant', required=True)
    parser.add_argument('--rules', type=rule, nargs='+', default=SWEEP)
    parser.add_argument('--no-oracles', action='store_true', help='trace: skip the protected repeats')
    parser.add_argument('--count', type=int, default=100, help='trace, sweep: probes per distance')
    parser.add_argument('--distances', type=int, nargs='+')
    parser.add_argument('--batch', type=int, default=8)
    args = parser.parse_args()

    config = load_config(args.config)
    s = settings_for(config, args.variant)
    standard = args.command == 'report'
    n = s['eval_sequences']
    if not standard:
        s['eval_sequences'] = 2 * n                          # the second half is text the standard score never reads
    run = Run(config, f'eviction_{args.command}_{args.variant}', s)
    base, model = build(run)
    restore_gates(model, read_hybrid(run.output / args.variant / 'final.pt'))    # fails when the file is missing
    base.set_compiled(False)
    model.set_compiled(False)
    windows = list(run.validation)
    first = {tuple(row.tolist()) for ids, _ in windows[:n] for row in ids}
    windows = windows if standard else windows[n:]
    assert standard or not any(tuple(row.tolist()) in first for ids, _ in windows for row in ids)
    filler = torch.cat([ids.flatten() for ids, _ in windows]).tolist()
    tokenizer = load_tokenizer(DONOR_REPO)
    count, seed = (s['probes'], 0) if standard else (args.count, TUNE_SEED)
    distances = args.distances or (s['distances'] if standard else [4096, 8192])
    probes = {d: recall_probes(tokenizer, filler, d, count, seed=seed) for d in distances}
    if args.command == 'trace':
        records = {d: trace(run, model, p, d, s['budget'], s['chunk'], args.batch, *args.rules[0][:2],
                            not args.no_oracles) for d, p in probes.items()}
        torch.save(records, run.directory / 'records.pt')
        return
    scores = text(run, base, model, windows, s['budget'], args.rules)
    for each in args.rules:
        with use(model, s['budget'], *each):
            recall = {str(d): streamed_recall(run, model, p, s['chunk'], args.batch) for d, p in probes.items()}
        run.log('rule', budget=s['budget'], power=each[0], window=each[1], layers=each[2] if len(each) > 2 else s['keep'],
                **scores[each],
                **{f'exact_{d}': r['exact'] for d, r in recall.items()})


if __name__ == '__main__':
    main()
