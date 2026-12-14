"""Strict CPU loading of notebook state_dict and Trainer checkpoint formats."""
from pathlib import Path
import re

import torch

try:
    from models.architecture import SpikingGLATransformer
    from models.quantized_linear import AdaptiveIFLinear
except ModuleNotFoundError:
    from ..models.architecture import SpikingGLATransformer
    from ..models.quantized_linear import AdaptiveIFLinear


DEFAULT_CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / 'models' / 'lolapop_checkpoints'


def checkpoint_paths(path=DEFAULT_CHECKPOINT_DIR):
    path = Path(path)
    if path.is_file():
        return [path]
    paths = sorted(path.glob('*.pt'), key=lambda p: (int(re.findall(r'\d+', p.stem)[-1])
                   if re.findall(r'\d+', p.stem) else -1, p.name))
    if not paths:
        raise FileNotFoundError(f'No .pt checkpoints found at {path}')
    return paths


def load_checkpoint(path, num_heads=8, if_k=None):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    weights = checkpoint.get('model', checkpoint.get('model_state_dict', checkpoint))
    # DDP checkpoints have a uniform module. prefix; strip only that known prefix.
    if weights and all(k.startswith('module.') for k in weights):
        weights = {k[7:]: v for k, v in weights.items()}
    vocab_size, d_model = weights['embeddings.weight'].shape
    d_ff = weights['core_layers.0.ffn.up.weight'].shape[0]
    config = checkpoint.get('config', {})
    num_heads = config.get('num_heads', num_heads)
    if d_model % num_heads:
        raise ValueError('num_heads must divide d_model; it cannot be inferred from projection shapes')
    model = SpikingGLATransformer(vocab_size=vocab_size, d_model=d_model, d_ff=d_ff,
                                  num_heads=num_heads, device='cpu',
                                  attn_style=config.get('attn_style', 'legacy')).float()
    model.load_state_dict(weights, strict=True)
    if if_k is None:
        if_k = config.get('if_k', .5)  # Current training factory; not stored in bare weights.
    if if_k <= 0:
        raise ValueError('if_k must be positive')
    for layer in model.modules():
        if isinstance(layer, AdaptiveIFLinear):
            layer.k = if_k
            layer.quantize = config.get('quantize', True)
    model.eval()
    return model, dict(path=str(Path(path).resolve()), vocab_size=vocab_size, d_model=d_model,
                      d_ff=d_ff, num_heads=num_heads, if_k=if_k,
                      parameters=sum(p.numel() for p in model.parameters()),
                      cpu_projection='per-row fp32 bmm before IF quantization',
                      bare_weights=weights is checkpoint,
                      config_source='checkpoint config' if config else 'shapes + current source defaults')
