"""Answer text -> target embeddings: the frozen Qwen's states after ``layer`` layers, for the answer alone."""
from __future__ import annotations

from typing import Literal

import torch

from .backbone import layer_features


class TargetEncoder:
    """``pool``: one vector, the mean over the answer's tokens. ``slots``: one vector per token, then one for an
    end-of-text token, right-padded with zeros to ``m``.

    The end slot is needed because the loss only covers valid slots and Qwen is causal: the first slot of 1, 17 and 173
    is the same vector, so without it nothing in a prediction would say where the answer stops. An answer of exactly
    ``m`` tokens fills every slot and has no end slot.
    """

    def __init__(self, model, tok, layer: int, mode: Literal['pool', 'slots'], m: int = 16):
        if mode not in ('pool', 'slots'):
            raise ValueError(f'unknown target mode {mode!r}')
        self.model, self.tok, self.layer, self.mode, self.m_tokens = model, tok, layer, mode, m
        self.m = 1 if mode == 'pool' else m

    @torch.no_grad()
    def encode(self, answer_strs: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """-> (targets [B, m_eff, d] in fp32, mask [B, m_eff])."""
        rows = self.tok(answer_strs, add_special_tokens=False)['input_ids']
        if max(map(len, rows)) > self.m_tokens:
            raise ValueError(f'an answer has more than {self.m_tokens} tokens')
        if self.mode == 'slots':
            rows = [(row + [self.tok.eos_token_id])[:self.m] for row in rows]
        width = self.m if self.mode == 'slots' else max(map(len, rows))
        device = self.model.device
        ids = torch.tensor([row + [self.tok.pad_token_id] * (width - len(row)) for row in rows], device=device)
        mask = torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in rows], device=device)
        states = layer_features(self.model, ids, mask, self.layer).float() * mask[..., None]
        if self.mode == 'slots':
            return states, mask
        return states.sum(1, keepdim=True) / mask.sum(1)[:, None, None], mask.new_ones(len(rows), 1)
