"""Is the interpreter or the world model the bottleneck? Read the latent state without the interpreter."""
from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def latent_nn_em(S_hat, S_hat_mask, candidates: list[str], target_enc) -> list[str]:
    """For each example, the candidate answer whose target has the highest mean slot cosine with the prediction.
    The mean runs over the candidate's own valid slots (its end slot included), never over the gold answer's."""
    parts = [target_enc.encode(candidates[i:i + 512]) for i in range(0, len(candidates), 512)]
    targets, valid = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts]).float()
    targets, picks = F.normalize(targets, dim=-1), []
    for S, mask in zip(S_hat.split(64), S_hat_mask.split(64)):
        cos = torch.einsum('bmd,cmd->bcm', F.normalize(S.float(), dim=-1), targets)
        weight = valid[None] * mask[:, None].float()
        picks += ((cos * weight).sum(-1) / weight.sum(-1).clamp(min=1)).argmax(-1).tolist()
    return [candidates[i] for i in picks]


@torch.no_grad()
def round_trip_cos(S_hat, mask, decoded: list[str], target_enc) -> torch.Tensor:
    """cos(T(decoded text), prediction), averaged over the slots the text fills. Empty text scores 0."""
    tok = target_enc.tok
    texts = [tok.decode(tok(t or '\n', add_special_tokens=False)['input_ids'][:target_enc.m_tokens]) for t in decoded]
    rows = []
    for start in range(0, len(texts), 256):
        part = texts[start:start + 256]
        targets, valid = target_enc.encode(part)
        weight = valid * mask[start:start + 256]
        cos = F.cosine_similarity(S_hat[start:start + 256].float(), targets, -1)
        rows.append((cos * weight).sum(-1) / weight.sum(-1).clamp(min=1))
    empty = torch.tensor([not t for t in decoded], device=S_hat.device)
    return torch.cat(rows).masked_fill(empty, 0.0)
