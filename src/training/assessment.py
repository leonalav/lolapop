"""Measured evaluation for Lolapop-EQ: held-out CE by iteration count, KL to a teacher,
recall probes, and the gate rules G4-G8 (plan §5). Every number is token-weighted.

"iterations" always means total Φ evaluations of the solve (the first one from u = 0
included); training at n_solve = k with grad_steps = 2 runs k + 2 iterations.
"""
from __future__ import annotations

from contextlib import nullcontext
import math
from typing import Dict, Iterable, List, Optional, Sequence

import torch

from .losses import fused_kl_ce, kl_ce_sums, teacher_log_probs


def _autocast(device, precision):
    if precision == 'bf16' and torch.device(device).type == 'cuda':
        return torch.autocast('cuda', dtype=torch.bfloat16)
    return nullcontext()


@torch.no_grad()
def ce_by_iterations(model, batches, iterations: Sequence[int], device, precision='bf16', chunk=4096) -> Dict:
    """-> {iters: {'ce', 'tokens', 'mean_residual'}} for the parallel solve with tol = 0."""
    model.eval()
    out = {}
    for iters in iterations:
        total, tokens, residuals = 0., 0, []
        for ids, labels in batches:
            ids, labels = ids.to(device), labels.to(device)
            with _autocast(device, precision):
                solved = model.solve(ids, max_iters=iters, tol=0)
                hidden = model.decode(solved['y'])[0]
                ce, _ = kl_ce_sums(hidden, model.embed.weight, labels, chunk=chunk)
            total += float(ce)
            tokens += int((labels != -100).sum())
            if iters > 1:
                residuals.append(float(solved['residual'].float().mean()))
        out[iters] = {'ce': total / tokens, 'tokens': tokens,
                      'mean_residual': sum(residuals) / len(residuals) if residuals else None}
    return out


@torch.no_grad()
def teacher_ce(teacher, batches, device, chunk=4096) -> float:
    total, tokens = 0., 0
    for ids, labels in batches:
        ids, labels = ids.to(device), labels.to(device)
        ce, _ = kl_ce_sums(teacher.final_hidden(ids), teacher.head_weight(), labels, chunk=chunk)
        total += float(ce)
        tokens += int((labels != -100).sum())
    return total / tokens


@torch.no_grad()
def heldout_kl(model, teacher, batches, device, iterations=1, precision='bf16', chunk=4096) -> Dict:
    """Token-mean KL(teacher || student) and student CE at a fixed iteration count."""
    model.eval()
    kl_total = ce_total = 0.
    tokens = 0
    for ids, labels in batches:
        ids, labels = ids.to(device), labels.to(device)
        lt = teacher_log_probs(teacher.final_hidden(ids), teacher.head_weight(), chunk)
        with _autocast(device, precision):
            hidden = model.decode(model.solve(ids, max_iters=iterations, tol=0)['y'])[0]
            _, ce, kl = fused_kl_ce(hidden, model.embed.weight, labels, lt, 1.0, 1.0, chunk)
        kl_total += float(kl)
        ce_total += float(ce)
        tokens += int((labels != -100).sum())
    return {'kl': kl_total / tokens, 'ce': ce_total / tokens, 'tokens': tokens, 'iterations': iterations}


@torch.no_grad()
def recall_eq(model, tokenizer, probes, device, max_new_tokens=6, max_iters=None, tol=None) -> Dict:
    from ..data.recall import recall_hit
    from ..inference.engine import InferenceEngine
    engine = InferenceEngine(model, max_iters=max_iters, tol=tol)
    hits = []
    for probe in probes:
        ids = torch.tensor([tokenizer.encode(probe['prompt']).tolist()], device=device)
        out, _ = engine.generate(ids, max_new_tokens=max_new_tokens, temperature=0.0)
        hits.append(recall_hit(tokenizer.decode(out[0, ids.shape[1]:].tolist()), probe['accepted']))
    return _recall_summary(probes, hits)


@torch.no_grad()
def recall_hf(teacher, tokenizer, probes, device, max_new_tokens=6) -> Dict:
    from ..data.recall import recall_hit
    hits = []
    for probe in probes:
        ids = torch.tensor([tokenizer.encode(probe['prompt']).tolist()], device=device)
        out = teacher.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                                     do_sample=False, pad_token_id=tokenizer.eos_id)
        hits.append(recall_hit(tokenizer.decode(out[0, ids.shape[1]:].tolist()), probe['accepted']))
    return _recall_summary(probes, hits)


def _recall_summary(probes, hits):
    by_fillers: Dict[int, List[bool]] = {}
    for probe, hit in zip(probes, hits):
        by_fillers.setdefault(probe['fillers'], []).append(hit)
    return {'accuracy': sum(hits) / len(hits), 'probes': len(hits),
            'by_fillers': {str(k): sum(v) / len(v) for k, v in sorted(by_fillers.items())}}


def depth_gate(ce_by_iters: Dict[int, float], margin=0.05, at=8) -> Dict:
    """G5: CE non-increasing over the measured iteration counts and CE(at) < CE(1) - margin."""
    keys = sorted(ce_by_iters)
    values = [ce_by_iters[k] for k in keys]
    monotone = all(b <= a + 1e-9 for a, b in zip(values, values[1:]))
    benefit = ce_by_iters[1] - ce_by_iters[at]
    return {'iterations': keys, 'ce': values, 'non_increasing': monotone, 'benefit_nats': benefit,
            'required_benefit': margin, 'passed': monotone and benefit >= margin}
