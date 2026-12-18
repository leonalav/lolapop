"""HALO's layer score from the recall scan, as the baseline for which attention layers to keep.

    python scripts/halo_scores.py checkpoints/qwen35/logs/recall_layers.jsonl

HALO (arXiv 2601.22156) scores a layer by (recall drop) / (common-sense drop + eps) when it alone is replaced, with
each drop measured from the best layer and the score capped at 50 (its released layer_analysis.py). We have no
common-sense benchmark, so held-out CE stands in for it: the ranking is HALO's rule, not HALO's result.
"""
import json
import sys

rows = [json.loads(line) for line in open(sys.argv[1])]
single = {row['model'].split()[1]: row for row in rows if row['model'].startswith('replace ')}
recall = {k: sum(r['exact'].values()) / len(r['exact']) for k, r in single.items()}
best, lowest = max(recall.values()), min(r['ce'] for r in single.values())
score = {k: min(50., (best - recall[k]) / (single[k]['ce'] - lowest + 1e-10)) for k in single}
print('layer  recall drop  CE rise vs original  HALO-style score')
original = next(row for row in rows if row['model'] == 'donor')
for k in sorted(score, key=score.get, reverse=True):
    print(f"{k:>5}  {best - recall[k]:11.3f}  {single[k]['ce'] - original['ce']:19.4f}  {score[k]:16.2f}")
