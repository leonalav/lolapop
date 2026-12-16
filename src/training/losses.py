"""Distillation losses with bounded memory.

* ``kl_ce_sums``       chunked KL(teacher || student) and CE over the tied head: teacher and
                       student logits exist for one token chunk at a time; each chunk is
                       recomputed in backward (activation checkpointing), so B x T x V is
                       never materialised for backward.
* ``stage1_loss``      layer-local attention transfer: MSE(mix(n1(h_i)), attn_i) / Var(attn_i).
* ``jacobian_fd``      Hutchinson ||J_Φ||_F^2 / dim via a finite-difference JVP. The VJP form in
                       ``equilibrium.jacobian_penalty`` needs double backward through the FLA
                       kernel, which FLA does not implement; E||J ε||^2 = ||J||_F^2 as well.
* ``sequence_ce``      no-grad token-weighted CE for evaluation.
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _chunk_terms(hidden, weight, labels, teacher_hidden, teacher_weight, temperature):
    logits = F.linear(hidden, weight).float()
    ce = F.cross_entropy(logits, labels, ignore_index=-100, reduction='sum')
    if teacher_hidden is None:
        return ce, ce.new_zeros(())
    mask = labels != -100
    teacher = F.linear(teacher_hidden, teacher_weight).float()
    log_student = F.log_softmax(logits / temperature, -1)
    log_teacher = F.log_softmax(teacher / temperature, -1)
    kl = (log_teacher.exp() * (log_teacher - log_student)).sum(-1)
    return ce, (kl * mask).sum() * temperature ** 2


def kl_ce_sums(hidden, weight, labels, teacher_hidden=None, teacher_weight=None, chunk: int = 2048,
               temperature: float = 1.0):
    """-> (ce_sum, kl_sum) over real targets (labels != -100). hidden [..., d], labels [...]."""
    hidden = hidden.reshape(-1, hidden.shape[-1])
    labels = labels.reshape(-1)
    if teacher_hidden is not None:
        teacher_hidden = teacher_hidden.reshape(-1, teacher_hidden.shape[-1])
    ce_total = kl_total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, labels.numel(), chunk):
        end = start + chunk
        args = (hidden[start:end], weight, labels[start:end],
                None if teacher_hidden is None else teacher_hidden[start:end], teacher_weight, temperature)
        if torch.is_grad_enabled() and hidden.requires_grad:
            ce, kl = checkpoint(_chunk_terms, *args, use_reentrant=False)
        else:
            ce, kl = _chunk_terms(*args)
        ce_total = ce_total + ce
        kl_total = kl_total + kl
    return ce_total, kl_total


def _compute_dtype(tensor):
    if tensor.is_cuda and torch.is_autocast_enabled('cuda'):
        return torch.get_autocast_dtype('cuda')
    return torch.float32


class TeacherTargets(NamedTuple):
    """Teacher logits in the head's output dtype plus fp32 log-sum-exp per row.

    log p_T = logits.float() - lse. The teacher head is a bf16 GEMM, so its logits are
    bf16-exact already; keeping them in bf16 (instead of fp32 log-probs) halves the traffic
    without changing a single value.
    """
    logits: torch.Tensor
    lse: torch.Tensor

    def __getitem__(self, index):  # row slicing for the chunk loop
        if isinstance(index, slice):
            return TeacherTargets(self.logits[index], self.lse[index])
        return tuple.__getitem__(self, index)

    def log_probs(self):
        return self.logits.float() - self.lse[:, None]


@torch.no_grad()
def teacher_log_probs(teacher_hidden, teacher_weight, chunk: int = 4096) -> TeacherTargets:
    """Teacher targets, computed once per micro-batch and shared by every supervised grad step."""
    teacher_hidden = teacher_hidden.reshape(-1, teacher_hidden.shape[-1])
    logits = F.linear(teacher_hidden, teacher_weight)
    return TeacherTargets(logits, _row_lse(logits))


def _row_lse_eager(logits):
    return torch.logsumexp(logits.float(), -1)


def _row_lse(logits):
    # Compiled on CUDA: one read of the bf16 logits instead of an fp32 copy (17.8 -> 1.1 ms per 8k rows).
    if not logits.is_cuda:
        return _row_lse_eager(logits)
    if 'lse' not in _COMPILED:
        _COMPILED['lse'] = torch.compile(_row_lse_eager, dynamic=False)
    return _COMPILED['lse'](logits)


def _head_terms_eager(logits, t_logits, t_lse, y, kl_coef, ce_coef, dtype):
    """Per-chunk elementwise work: d loss / d logits (in ``dtype``), CE sum, KL sum."""
    lt = None if t_logits is None else t_logits.float() - t_lse[:, None]
    mask = y != -100
    log_p = F.log_softmax(logits.float(), -1)
    p = log_p.exp()
    onehot = F.one_hot(y.clamp_min(0), logits.shape[-1]).to(p.dtype)
    ce = -((log_p * onehot).sum(-1) * mask).sum()
    grad = ce_coef * (p - onehot)
    kl = logits.new_zeros((), dtype=torch.float32)
    if lt is not None:
        pt = lt.exp()
        kl = ((pt * (lt - log_p)).sum(-1) * mask).sum()
        grad = grad + kl_coef * (p - pt)
    return (grad * mask[:, None]).to(dtype), ce, kl


def _head_terms_ce_eager(logits, y, ce_coef, dtype):
    return _head_terms_eager(logits, None, None, y, 0.0, ce_coef, dtype)


def _head_terms_kd_eager(logits, t_logits, y, kl_coef, ce_coef, dtype, temperature, topk):
    """Distillation variants (``_head_terms_eager`` is the temperature-1, full-vocabulary case).

    KL(p̃_T || p_S) at ``temperature`` T, scaled by T² (Hinton et al.), where p̃_T is the teacher
    distribution at T, optionally truncated to the teacher's ``topk`` tokens and renormalised, so
    a small student is not pulled toward the teacher's long tail. CE stays at temperature 1.
    d/dlogits = kl_coef · T · (softmax(logits/T) − p̃_T) + ce_coef · (p_S − onehot).
    """
    mask = y != -100
    log_p = F.log_softmax(logits.float(), -1)
    p = log_p.exp()
    onehot = F.one_hot(y.clamp_min(0), logits.shape[-1]).to(p.dtype)
    ce = -((log_p * onehot).sum(-1) * mask).sum()
    lt = F.log_softmax(t_logits.float() / temperature, -1)
    if topk:
        values, index = lt.topk(topk, -1)
        lt = torch.full_like(lt, float('-inf')).scatter(-1, index, values - torch.logsumexp(values, -1, keepdim=True))
    pt = lt.exp()
    log_ps = log_p if temperature == 1 else F.log_softmax(logits.float() / temperature, -1)
    kl_rows = (pt * (lt.clamp_min(-1e30) - log_ps)).sum(-1)          # 0·log 0 = 0 outside the top-k
    kl = (kl_rows * mask).sum() * temperature ** 2
    grad = ce_coef * (p - onehot) + kl_coef * temperature * (log_ps.exp() - pt)
    return (grad * mask[:, None]).to(dtype), ce, kl


_COMPILED = {}


def _compiled(name, fn):
    """torch.compile on CUDA (fuses ~15 memory passes over [chunk, V] into a few); eager elsewhere."""
    def call(*args):
        if not args[0].is_cuda:
            return fn(*args)
        if name not in _COMPILED:
            try:
                _COMPILED[name] = torch.compile(fn, dynamic=False)
            except Exception:  # pragma: no cover - compile unavailable
                _COMPILED[name] = fn
        return _COMPILED[name](*args)
    return call


_head_terms = _compiled('kl', _head_terms_eager)
_head_terms_ce = _compiled('ce', _head_terms_ce_eager)
_head_terms_kd = _compiled('kd', _head_terms_kd_eager)


class _FusedHeadKLCE(torch.autograd.Function):
    """loss = kl_coef * Σ KL(p_T || p_S) + ce_coef * Σ CE over real targets, through the tied head.

    Gradients w.r.t. hidden and head weight are formed chunk by chunk during forward
    (d loss / d logits = kl_coef (p_S - p_T) + ce_coef (p_S - onehot)), so neither logits
    nor their recompute are needed in backward: 3 head matmuls per token instead of 6.
    """

    @staticmethod
    def forward(ctx, hidden, weight, labels, teacher_lp, kl_coef, ce_coef, chunk, temperature=1.0, topk=0):
        dtype = _compute_dtype(hidden)
        flat = hidden.reshape(-1, hidden.shape[-1])
        labels = labels.reshape(-1)
        w = weight.to(dtype)
        grad_h = torch.empty(flat.shape, device=flat.device, dtype=torch.float32)
        grad_w = torch.zeros(weight.shape, device=weight.device, dtype=torch.float32)
        ce_total = torch.zeros((), device=flat.device)
        kl_total = torch.zeros((), device=flat.device)
        for start in range(0, labels.numel(), chunk):
            end = min(start + chunk, labels.numel())
            h = flat[start:end].to(dtype)
            y = labels[start:end]
            mask = (y != -100)
            logits = F.linear(h, w)
            if teacher_lp is None:
                grad, ce, kl = _head_terms_ce(logits, y, ce_coef, dtype)
            elif temperature != 1.0 or topk:
                grad, ce, kl = _head_terms_kd(logits, teacher_lp[start:end].logits, y, kl_coef, ce_coef, dtype,
                                              temperature, topk)
            else:
                targets = teacher_lp[start:end]
                grad, ce, kl = _head_terms(logits, targets.logits, targets.lse, y, kl_coef, ce_coef, dtype)
            ce_total += ce
            kl_total += kl
            grad_h[start:end] = (grad @ w).float()
            grad_w += (grad.t() @ h).float()
        ctx.save_for_backward(grad_h, grad_w)
        ctx.hidden_shape, ctx.hidden_dtype, ctx.weight_dtype = hidden.shape, hidden.dtype, weight.dtype
        loss = kl_coef * kl_total + ce_coef * ce_total
        ctx.mark_non_differentiable(ce_total, kl_total)
        return loss, ce_total, kl_total

    @staticmethod
    def backward(ctx, grad_loss, _grad_ce, _grad_kl):
        grad_h, grad_w = ctx.saved_tensors
        return ((grad_loss * grad_h).reshape(ctx.hidden_shape).to(ctx.hidden_dtype),
                (grad_loss * grad_w).to(ctx.weight_dtype), None, None, None, None, None, None, None)


def fused_kl_ce(hidden, weight, labels, teacher_lp=None, kl_coef: float = 1.0, ce_coef: float = 1.0,
                chunk: int = 4096, temperature: float = 1.0, topk: int = 0):
    """-> (loss, ce_sum, kl_sum). ``loss`` is differentiable; the sums are for logging.

    ``temperature`` and ``topk`` select the distillation variant (``_head_terms_kd_eager``);
    the default (1.0, 0) is the plan's full-vocabulary KL and runs the original kernel unchanged.
    With a variant, kl_sum is the T²-scaled KL to the (truncated) teacher, i.e. the optimised term.
    """
    if temperature <= 0 or topk < 0:
        raise ValueError('temperature must be positive and topk nonnegative')
    return _FusedHeadKLCE.apply(hidden, weight, labels, teacher_lp, float(kl_coef), float(ce_coef), chunk,
                                float(temperature), int(topk))


def _shared_head_terms(logits, t_logits, y, kl_coef, ce_coef, dtype):
    mask = (y != -100)
    log_p = F.log_softmax(logits.float(), -1)
    log_t = F.log_softmax(t_logits.float(), -1)
    p, t = log_p.exp(), log_t.exp()
    kl = ((t * (log_t - log_p)).sum(-1) * mask).sum()
    ce = -(log_p.gather(-1, y.clamp_min(0)[:, None])[:, 0] * mask).sum()
    agree = ((logits.argmax(-1) == t_logits.argmax(-1)) & mask).sum()
    grad = (kl_coef + ce_coef) * p - kl_coef * t
    grad = grad.scatter_add(-1, y.clamp_min(0)[:, None], torch.full_like(grad[:, :1], -ce_coef))
    return (grad * mask[:, None]).to(dtype), ce, kl, agree


_shared_terms = _compiled('shared', _shared_head_terms)


class _SharedHeadKL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, teacher_hidden, weight, labels, kl_coef, ce_coef, chunk):
        dtype = _compute_dtype(hidden)
        flat, target, labels = hidden.flatten(0, -2), teacher_hidden.flatten(0, -2), labels.reshape(-1)
        w = weight.to(dtype)
        grads = torch.empty(flat.shape, device=flat.device, dtype=torch.float32) if ctx.needs_input_grad[0] else None
        ce_total, kl_total, agree_total = (torch.zeros((), device=flat.device) for _ in range(3))
        for start in range(0, labels.numel(), chunk):
            part = slice(start, start + chunk)
            grad, ce, kl, agree = _shared_terms(F.linear(flat[part].to(dtype), w), F.linear(target[part].to(dtype), w),
                                                labels[part], kl_coef, ce_coef, dtype)
            ce_total, kl_total, agree_total = ce_total + ce, kl_total + kl, agree_total + agree
            if grads is not None:
                grads[part] = (grad @ w).float()
        ctx.grads, ctx.shape, ctx.dtype = grads, hidden.shape, hidden.dtype
        ctx.mark_non_differentiable(ce_total, kl_total, agree_total)
        return kl_coef * kl_total + ce_coef * ce_total, ce_total, kl_total, agree_total

    @staticmethod
    def backward(ctx, grad_loss, *_):
        return (grad_loss * ctx.grads).reshape(ctx.shape).to(ctx.dtype), None, None, None, None, None, None


def shared_head_kl(hidden, teacher_hidden, weight, labels, kl_coef=1.0, ce_coef=0.0, chunk: int = 512):
    """KL(teacher || student) + CE when both use one frozen head. -> (loss, ce_sum, kl_sum, argmax agreements).

    Both logit blocks exist for ``chunk`` positions at a time (a 248K vocabulary costs 1 GB per 1,024
    rows in fp32), the gradient for ``hidden`` is formed in the same pass, and no head gradient is made.
    """
    return _SharedHeadKL.apply(hidden, teacher_hidden, weight, labels, float(kl_coef), float(ce_coef), chunk)


def transfer_loss(predicted, target, h):
    """Attention-transfer error as the next RMSNorm sees it. -> (normalised error, 0 = exact, 1 = output nothing).

    Squared errors are divided by the token's residual energy after the mixer, |h + target|^2, so a few
    tokens with huge activations do not set the loss for all others.
    """
    weight = 1.0 / (h.float() + target.float()).pow(2).mean(-1).clamp_min(1e-12)
    error = (predicted.float() - target.float()).pow(2).mean(-1)
    return (error * weight).mean() / (target.float().pow(2).mean(-1) * weight).mean().clamp_min(1e-12)


def stage1_loss(model, targets: Dict[int, Dict[str, torch.Tensor]], block_for_layer: Dict[int, str]):
    """Σ_i MSE(blk_i.mix(blk_i.n1(h_i)), attn_i) / Var(attn_i); returns (loss, per-layer floats)."""
    blocks = dict(model.named_blocks())
    total, parts = 0., {}
    for layer, target in targets.items():
        block = blocks[block_for_layer[layer]]
        h = target['h'].to(block.n1.scale.dtype)
        attn = target['attn'].float()
        predicted, _ = block.mix(block.n1(h))
        normalized = F.mse_loss(predicted.float(), attn) / attn.var().clamp_min(1e-12)
        total = total + normalized
        parts[layer] = normalized.detach()              # 0-dim tensor; callers convert once per step
    return total, parts


def jacobian_fd(model, u: Tuple[torch.Tensor, torch.Tensor], x: torch.Tensor, relative_step: float = 1e-2):
    """E_ε ||J_Φ ε||^2 / dim with J_Φ ε ≈ (Φ(u + δε) - Φ(u - δε)) / 2δ, δ = step * RMS(u).

    Only first-order autograd is used, so it works through any kernel with a backward.
    """
    y, z = (t.detach() for t in u)
    x = x.detach()
    ey, ez = torch.randn_like(y), torch.randn_like(z)
    scale = torch.sqrt((y.float().pow(2).mean() + z.float().pow(2).mean()) / 2).clamp_min(1e-3)
    delta = (relative_step * scale).detach()          # stays on device: no host sync
    plus_y, plus_z, _ = model.phi(y + (delta * ey).to(y.dtype), z + (delta * ez).to(z.dtype), x)
    minus_y, minus_z, _ = model.phi(y - (delta * ey).to(y.dtype), z - (delta * ez).to(z.dtype), x)
    jy = (plus_y - minus_y).float() / (2 * delta)
    jz = (plus_z - minus_z).float() / (2 * delta)
    return (jy.pow(2).sum() + jz.pow(2).sum()) / (jy.numel() + jz.numel())


@torch.no_grad()
def sequence_ce(hidden_fn: Callable, weight: torch.Tensor, batches: Iterable, device, chunk: int = 2048) -> float:
    """Token-weighted CE of ``hidden_fn(ids) @ weight^T`` over (ids, labels) batches."""
    total, tokens = 0., 0
    for ids, labels in batches:
        ids, labels = ids.to(device), labels.to(device)
        hidden = hidden_fn(ids)
        ce, _ = kl_ce_sums(hidden.to(weight.dtype), weight, labels, chunk=chunk)
        total += float(ce)
        tokens += int((labels != -100).sum())
    if not tokens:
        raise ValueError('no real targets')
    return total / tokens
