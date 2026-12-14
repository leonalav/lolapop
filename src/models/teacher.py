"""Frozen Hugging Face teacher/donor. The only Transformers import in the codebase.

* ``logits(ids)``                      stage 2/3 KL targets (360M teacher)
* ``hidden_states(ids)``               residual stream entering every layer (calibration)
* ``attention_targets(ids, layers)``   stage-1 targets from the 135M donor: per layer the
                                       residual input h_i and the self-attention output
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional

import torch
from torch import nn


class Teacher(nn.Module):
    def __init__(self, name: Optional[str] = None, dtype=torch.bfloat16, device='cpu',
                 revision: Optional[str] = None, model: Optional[nn.Module] = None):
        super().__init__()
        if model is None:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=dtype)
        self.name = name or type(model).__name__
        self.model = model.to(device=device, dtype=dtype).eval()
        self.model.requires_grad_(False)
        self.dtype = dtype

    def train(self, mode: bool = True):  # a frozen teacher never leaves eval mode
        return super().train(False)

    @property
    def vocab_size(self):
        return self.model.config.vocab_size

    @property
    def layers(self):
        return self.model.model.layers

    @torch.no_grad()
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=ids, use_cache=False).logits

    @torch.no_grad()
    def final_hidden(self, ids: torch.Tensor) -> torch.Tensor:
        """Final-norm hidden states [B, T, d]; logits = final_hidden @ embed^T (tied)."""
        out = self.model.model(input_ids=ids, use_cache=False)
        return out.last_hidden_state

    def head_weight(self) -> torch.Tensor:
        return self.model.get_output_embeddings().weight

    @torch.no_grad()
    def hidden_states(self, ids: torch.Tensor):
        """Tuple: entry i is the input to layer i; the last entry is after the final norm."""
        return self.model.model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states

    @torch.no_grad()
    def attention_targets(self, ids: torch.Tensor, layers: Iterable[int]) -> Dict[int, Dict[str, torch.Tensor]]:
        """For each layer i: {'h': residual entering layer i, 'attn': self_attn output (pre-residual)}."""
        layers = list(layers)
        captured, hooks = {}, []
        for i in layers:
            def hook(module, args, output, i=i):
                captured[i] = (output[0] if isinstance(output, tuple) else output).detach()
            hooks.append(self.layers[i].self_attn.register_forward_hook(hook))
        try:
            hidden = self.hidden_states(ids)
        finally:
            for handle in hooks:
                handle.remove()
        return {i: {'h': hidden[i], 'attn': captured[i]} for i in layers}
