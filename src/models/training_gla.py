"""Training backends for the unscaled key-tied GLA recurrence.

The FLA path is optional and CUDA-only. Importing the CPU model never imports
Triton. There is no silent fallback when a requested CUDA backend is unavailable.
FLA 0.6 uses [B,T,H,D] and natural-log decay; its default 1/sqrt(D) scaling must
be overridden because the trained model uses an unscaled query.
"""
import importlib.metadata

import torch
from torch.nn import functional as F


def gla_reference(q, k, v, initial_state=None, output_final_state=True):
    """Differentiable reference; the Python scan is for checks and CPU smoke runs."""
    batch, length, heads, width = q.shape
    value_width = v.shape[-1]
    state = (torch.zeros(batch, heads, width, value_width, dtype=torch.float32, device=q.device)
             if initial_state is None else initial_state.float())
    pieces = []
    for t in range(length):
        kt, vt, qt = k[:, t].float(), v[:, t].float(), q[:, t].float()
        state = state * (1 - torch.sigmoid(kt)).unsqueeze(-1) + kt.unsqueeze(-1) * vt.unsqueeze(-2)
        pieces.append(torch.matmul(qt.unsqueeze(-2), state).squeeze(-2))
    return torch.stack(pieces, dim=1).to(v.dtype), state if output_final_state else None


def gla_chunked_reference(q, k, v, initial_state=None, output_final_state=True, chunk_size=64):
    """Reference state contract across chunks, used to check kernel integration."""
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive')
    pieces, state = [], initial_state
    for start in range(0, q.shape[1], chunk_size):
        end = start + chunk_size
        out, state = gla_reference(q[:, start:end], k[:, start:end], v[:, start:end], state)
        pieces.append(out)
    return torch.cat(pieces, dim=1), state if output_final_state else None


def _load_fla():
    try:
        from fla.ops.gla import chunk_gla
    except (ImportError, OSError) as exc:
        raise RuntimeError('FLA CUDA training requires fla-core[cuda]==0.6.0 on a CUDA runtime; '
                           'install requirements-gpu.txt in the GPU notebook') from exc
    return chunk_gla


def fla_gla(q, k, v, initial_state=None, output_final_state=True):
    if q.device.type != 'cuda':
        raise RuntimeError('The FLA training backend requires CUDA tensors')
    chunk_gla = _load_fla()
    # Gate is tied to the projected key; retain its gradient. Do not detach it,
    # apply sigmoid twice, use log2 decay, or inherit FLA's query scale default.
    gate = F.logsigmoid(-k.float())
    output, state = chunk_gla(
        q=q.contiguous(), k=k.contiguous(), v=v.contiguous(), g=gate.contiguous(),
        scale=1.0, initial_state=initial_state.float() if initial_state is not None else None,
        output_final_state=output_final_state,
    )
    return output, state.float() if state is not None else None


def gla_decay_reference(q, k, v, g, initial_state=None, output_final_state=True):
    """Reference for the decoupled gate: S_t = exp(g_t) * S_{t-1} + k_t v_t^T, o_t = S_t^T q_t."""
    batch, length, heads, width = q.shape
    state = (torch.zeros(batch, heads, width, v.shape[-1], dtype=torch.float32, device=q.device)
             if initial_state is None else initial_state.float())
    pieces = []
    for t in range(length):
        kt, vt, qt = k[:, t].float(), v[:, t].float(), q[:, t].float()
        state = state * g[:, t].float().exp().unsqueeze(-1) + kt.unsqueeze(-1) * vt.unsqueeze(-2)
        pieces.append(torch.matmul(qt.unsqueeze(-2), state).squeeze(-2))
    return torch.stack(pieces, dim=1).to(v.dtype), state if output_final_state else None


def fla_gla_decay(q, k, v, g, initial_state=None, output_final_state=True):
    """FLA chunk kernel with an explicit (decoupled) natural-log decay; q is pre-scaled."""
    if q.device.type != 'cuda':
        raise RuntimeError('The FLA training backend requires CUDA tensors')
    chunk_gla = _load_fla()
    output, state = chunk_gla(
        q=q.contiguous(), k=k.contiguous(), v=v.contiguous(), g=g.float().contiguous(),
        scale=1.0, initial_state=initial_state.float() if initial_state is not None else None,
        output_final_state=output_final_state,
    )
    return output, state.float() if state is not None else None


def configure_gla_backend(model, backend='auto'):
    if backend not in ('auto', 'reference', 'fla'):
        raise ValueError('backend must be auto, reference or fla')
    device = next(model.parameters()).device
    selected = ('fla' if device.type == 'cuda' else 'reference') if backend == 'auto' else backend
    if selected == 'fla':
        if device.type != 'cuda' or not torch.cuda.is_available():
            raise RuntimeError('The FLA training backend requires a CUDA model and CUDA runtime')
        _load_fla()  # Fail before downloading/starting a long training run.
    from .gla_attention import KeyTiedGLA
    for module in model.modules():
        if isinstance(module, KeyTiedGLA):
            module.backend = selected
    return selected


def backend_environment():
    result = dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                  cuda_available=torch.cuda.is_available())
    for name in ('fla-core', 'triton'):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    if result['cuda_available']:
        result['gpu'] = torch.cuda.get_device_name()
        result['pytorch_matmul_allow_tf32'] = torch.backends.cuda.matmul.allow_tf32
        result['pytorch_cudnn_allow_tf32'] = torch.backends.cudnn.allow_tf32
    return result


def configure_fp32_cuda():
    """Explicit fp32 PyTorch projection convention in every worker process.

    Triton controls its own dot-product arithmetic; the measured FLA CE gate
    covers it. These settings govern PyTorch projections, not Triton internals.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
