"""The interpreter: a LoRA Qwen that reads the latent state as soft tokens and writes the answer.

It never sees the program. Its whole input is the projected state followed by the fixed text "\\nAnswer:".
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from ..train.fused import FusedTrainer, supports
from ..train.sft import target_loss
from .backbone import add_lora

SUFFIX = '\nAnswer:'


class Interpreter(nn.Module):
    """``model`` becomes the interpreter's own: LoRA layers are added to it in place."""

    def __init__(self, model, tok, d: int, lora_r: int = 16, lora_alpha: int = 32):
        super().__init__()
        self.lm = add_lora(model, lora_r, lora_alpha)
        self.tok = tok
        self.proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d)).to(model.device)
        self.register_buffer('suffix', torch.tensor(tok(SUFFIX, add_special_tokens=False)['input_ids'],
                                                    device=model.device), persistent=False)
        base = self.lm.get_base_model()
        self.fused = FusedTrainer(base) if supports(base) else None

    def embed(self, ids):
        return self.lm.get_base_model().model.embed_tokens(ids)

    def build_inputs(self, S: torch.Tensor, S_mask: torch.Tensor):
        """-> (inputs_embeds [B, m + suffix, d], attention mask of ones).

        States are layer-normalized first: the JEPA loss ignores scale, so a prediction's scale means nothing. Slots
        outside ``S_mask`` become zeros and stay visible. A prediction has no known length and is passed with a mask
        of ones; it must never be given the gold answer's mask.
        """
        S = F.layer_norm(S.float(), S.shape[-1:]) * S_mask[..., None]
        soft = self.proj(S)
        suffix = self.embed(self.suffix).expand(len(S), -1, -1)
        embeds = torch.cat([soft.to(suffix.dtype), suffix], 1)
        return embeds, torch.ones(embeds.shape[:2], dtype=torch.long, device=embeds.device)

    def loss(self, S, S_mask, answer_strs: list[str]) -> torch.Tensor:
        embeds, mask = self.build_inputs(S, S_mask)
        rows = [ids + [self.tok.eos_token_id] for ids in self.tok(answer_strs, add_special_tokens=False)['input_ids']]
        width = max(map(len, rows))
        ids = torch.tensor([r + [self.tok.pad_token_id] * (width - len(r)) for r in rows], device=embeds.device)
        answer_mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows], device=embeds.device)
        labels = torch.cat([ids.new_full(embeds.shape[:2], -100), ids.masked_fill(answer_mask == 0, -100)], 1)
        embeds = torch.cat([embeds, self.embed(ids)], 1)
        if self.fused:
            return self.fused.loss(embeds, labels)
        return target_loss(self.lm.get_base_model(), labels, inputs_embeds=embeds,
                           attention_mask=torch.cat([mask, answer_mask], 1))

    @torch.no_grad()
    def generate_ids(self, S, S_mask, max_new_tokens: int = 24) -> torch.Tensor:
        embeds, mask = self.build_inputs(S, S_mask)
        with torch.autocast('cuda', torch.bfloat16):
            return self.lm.generate(inputs_embeds=embeds, attention_mask=mask, max_new_tokens=max_new_tokens,
                                    do_sample=False, eos_token_id=self.tok.eos_token_id,
                                    pad_token_id=self.tok.pad_token_id)

    def generate(self, S, S_mask, max_new_tokens: int = 24) -> list[str]:
        from ..eval.evaluate import decode
        return decode(self.tok, self.generate_ids(S, S_mask, max_new_tokens))[0]
