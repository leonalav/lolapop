"""Token-indexed schedules: LR, recurrence curriculum, Jacobian weight, spike phases.

Every schedule is a pure function of tokens seen in the current stage, so resuming
from a checkpoint reproduces it exactly.
"""
from __future__ import annotations

import math
import random
from typing import List, Optional, Sequence


def lr_at(tokens: int, total: int, peak: float, warmup_fraction: float, min_ratio: float = 0.1) -> float:
    """Linear warmup over ``warmup_fraction`` of the stage, then cosine to ``min_ratio * peak``."""
    if total <= 0:
        raise ValueError('stage token budget must be positive')
    warmup = warmup_fraction * total
    if tokens < warmup:
        return peak * (tokens + 1) / max(1.0, warmup)
    progress = min(1.0, (tokens - warmup) / max(1.0, total - warmup))
    return peak * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def solve_upper(tokens: int, total: int, solve_max: int, ramp_fraction: float) -> int:
    """Upper bound of n_solve: 0 -> solve_max linearly over the first ``ramp_fraction`` of tokens."""
    if ramp_fraction <= 0:
        return solve_max
    return min(solve_max, int(solve_max * tokens / (ramp_fraction * total)))


def sample_n_solve(tokens: int, total: int, solve_max: int, ramp_fraction: float, rng: random.Random) -> int:
    return rng.randint(0, solve_upper(tokens, total, solve_max, ramp_fraction))


def gamma_at(tokens: int, total: int, start_fraction: float, gamma: float, boosted: Optional[float] = None) -> float:
    if tokens < start_fraction * total:
        return 0.0
    return gamma if boosted is None else boosted


def residual_rising(history: Sequence[float], consecutive: int = 2) -> bool:
    """True when the last ``consecutive`` evaluations each rose over the one before."""
    if len(history) < consecutive + 1:
        return False
    tail = list(history)[-(consecutive + 1):]
    return all(b > a for a, b in zip(tail, tail[1:]))


def spike_phase(tokens: int, total: int, phases: Sequence[Sequence[str]]) -> List[str]:
    """Equal token phases; phase i enables the cumulative block groups phases[i]."""
    index = min(len(phases) - 1, int(len(phases) * tokens / total))
    return list(phases[index])


def lr_segments(tokens: int, segments: Sequence[dict], min_ratio: float = 0.1) -> float:
    """LR over a list of schedule segments {start, end, peak, warmup_fraction}.

    The first segment is the stage's own warmup + cosine. A continued-training extension
    appends a segment that re-warms to its own (lower) peak and decays again, so extending a
    finished stage never jumps the LR back to the stage peak or stretches a finished cosine.
    """
    segment = segments[-1]
    for candidate in segments:
        if candidate['start'] <= tokens < candidate['end']:
            segment = candidate
            break
    return lr_at(tokens - segment['start'], segment['end'] - segment['start'], segment['peak'],
                 segment['warmup_fraction'], min_ratio)
