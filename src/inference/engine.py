"""Generation on top of ``EquilibriumLM.prefill`` / ``step`` (constant-size state).

Prompt tokens are prefilled in chunks (parallel fixed-point solve per chunk, states
committed at the end of each chunk); every new token is one read-iterate-commit step.
``trajectories > 1`` runs several solves per token from noisy starts and keeps the one
with the lowest fixed-point residual (experimental; not gated, see plan §8).

``exact=True`` keeps one core state per iteration (state grows with ``max_iters``) and runs
exactly ``max_iters`` iterations per token, so generation computes the same function as the
K-iteration parallel solve used in training and eval. The default fixed-point mode matches
that solve only once it has converged, which a trained core that is not contractive never
does (see STATUS.md, "Exact decoding").
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import torch

from ..models.equilibrium import EQState, EquilibriumLM
from .sampling import sample


@dataclass
class GenerationStats:
    iterations: List[int] = field(default_factory=list)
    residuals: List[float] = field(default_factory=list)
    prefill_iterations: List[int] = field(default_factory=list)
    state_bytes: int = 0


class InferenceEngine:
    def __init__(self, model: EquilibriumLM, max_iters: Optional[int] = None, tol: Optional[float] = None,
                 chunk_size: int = 256, trajectories: int = 1, spike_noise: float = 0.0, exact: bool = False):
        if chunk_size < 1 or trajectories < 1 or spike_noise < 0:
            raise ValueError('chunk_size and trajectories must be positive; spike_noise nonnegative')
        if trajectories > 1 and spike_noise == 0:
            raise ValueError('several trajectories need spike_noise > 0 to differ')
        self.model = model.eval()
        self.max_iters = model.config.max_iters if max_iters is None else max_iters
        self.tol = model.config.tol if tol is None else tol
        self.chunk_size, self.trajectories, self.spike_noise = chunk_size, trajectories, spike_noise
        self.exact = exact

    def new_state(self, batch_size: int) -> EQState:
        return self.model.init_state(batch_size, next(self.model.parameters()).device,
                                     iterations=self.max_iters if self.exact else None)

    @torch.no_grad()
    def prefill(self, ids: torch.Tensor, state: Optional[EQState] = None, stats: Optional[GenerationStats] = None):
        state = state or self.new_state(ids.shape[0])
        logits = None
        for start in range(0, ids.shape[1], self.chunk_size):
            logits, state, info = self.model.prefill(ids[:, start:start + self.chunk_size], state,
                                                     self.max_iters, self.tol)
            if stats is not None:
                stats.prefill_iterations.append(info['iterations'])
        return logits, state

    @torch.no_grad()
    def step(self, token: torch.Tensor, state: EQState, generator=None):
        best = None
        for t in range(self.trajectories):
            noise = self.spike_noise if t else 0.0  # trajectory 0 is the deterministic solve
            logits, new, info = self.model.step(token, state, self.max_iters, self.tol,
                                                init_noise=noise, generator=generator)
            score = float(info['residual'].max())
            if best is None or score < best[0]:
                best = (score, logits, new, info)
        return best[1], best[2], best[3]

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, max_new_tokens: int = 64, temperature: float = 0.0,
                 top_k: int = 0, top_p: float = 1.0, repetition_penalty: float = 1.0,
                 eos_token_id: Optional[int] = None, generator=None):
        """-> (ids [B, prompt + new], GenerationStats). Rows stop independently at EOS."""
        if prompt_ids.ndim != 2 or prompt_ids.shape[1] == 0:
            raise ValueError('prompt_ids must be [batch, length >= 1]')
        device = next(self.model.parameters()).device
        ids = prompt_ids.to(device)
        stats = GenerationStats()
        logits, state = self.prefill(ids, stats=stats)
        finished = torch.zeros(ids.shape[0], dtype=torch.bool, device=device)
        for index in range(max_new_tokens):
            token = sample(logits, temperature=temperature, top_k=top_k, top_p=top_p,
                           repetition_penalty=repetition_penalty, history=ids, generator=generator)
            if eos_token_id is not None:
                token = torch.where(finished, torch.full_like(token, eos_token_id), token)
            ids = torch.cat([ids, token[:, None]], 1)
            if eos_token_id is not None:
                finished |= token == eos_token_id
                if bool(finished.all()):
                    break
            if index == max_new_tokens - 1:
                break  # the last sampled token needs no further step
            logits, state, info = self.step(token, state, generator)
            stats.iterations.append(info['iterations'])
            stats.residuals.append(float(info['residual'].max()))
        stats.state_bytes = state.nbytes
        return ids, stats
