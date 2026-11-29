"""Logit-space temperature, top-k, nucleus and repetition filtering."""
import math

import torch


def filter_logits(logits, temperature=1.0, top_k=0, top_p=1.0,
                  repetition_penalty=1.0, history=None):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be finite and positive (use sample(..., temperature=0) for greedy)')
    if not isinstance(top_k, int) or top_k < 0 or not 0 < top_p <= 1:
        raise ValueError('top_k must be nonnegative and 0 < top_p <= 1')
    if not math.isfinite(repetition_penalty) or repetition_penalty <= 0:
        raise ValueError('repetition_penalty must be finite and positive')
    scores = logits.float().clone()
    if history is not None and repetition_penalty != 1:
        previous = scores.gather(1, history)
        previous = torch.where(previous < 0, previous * repetition_penalty,
                               previous / repetition_penalty)
        scores.scatter_(1, history, previous)
    scores /= temperature
    if top_k:
        indices = scores.topk(min(top_k, scores.shape[-1]), dim=-1).indices
        keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, indices, True)
        scores.masked_fill_(~keep, -torch.inf)
    if top_p < 1:
        ordered, indices = scores.sort(descending=True, dim=-1)
        # Filtering precedes sampling softmax. logsumexp computes the normalized
        # cumulative mass needed to choose the nucleus, without taking log(0).
        mass = (ordered - torch.logsumexp(ordered, dim=-1, keepdim=True)).exp().cumsum(-1)
        remove = mass > top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False  # Keep the token that crosses p and at least one token.
        scores.masked_fill_(torch.zeros_like(remove).scatter(1, indices, remove), -torch.inf)
    return scores


def sample(logits, temperature=1.0, top_k=0, top_p=1.0,
           repetition_penalty=1.0, history=None, generator=None):
    if temperature < 0 or not math.isfinite(temperature):
        raise ValueError('temperature must be finite and nonnegative')
    scores = filter_logits(logits, temperature=temperature or 1.0, top_k=top_k,
                           top_p=top_p, repetition_penalty=repetition_penalty, history=history)
    if temperature == 0:
        return scores.argmax(-1)
    return torch.multinomial(scores.softmax(-1), 1, generator=generator).squeeze(-1)
