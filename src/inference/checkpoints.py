"""Lolapop-EQ checkpoint format. Legacy GLA/TinyStories checkpoints are refused by name.

A checkpoint is a dict with ``format == 'lolapop-eq-v1'``, ``config`` (EQConfig fields),
``model`` (state_dict) and optional ``conversion`` / ``trainer`` / ``provenance`` entries.
Writes are atomic (temp file + replace).
"""
from __future__ import annotations

from dataclasses import asdict
import os
from pathlib import Path
from typing import Optional

import torch

from ..models.equilibrium import EQConfig, EquilibriumLM

FORMAT = 'lolapop-eq-v1'
LEGACY_KEYS = ('embeddings.weight', 'core_layers.0.ffn.up.weight', 'coda.ffn1.up.weight')


class LegacyCheckpointError(ValueError):
    pass


def save_checkpoint(path, model: EquilibriumLM, **extra):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {'format': FORMAT, 'config': asdict(model.config), 'model': model.state_dict(), **extra}
    temporary = path.with_suffix(path.suffix + '.tmp')
    with open(temporary, 'wb') as file:      # durable: data, then rename, then directory entry
        torch.save(state, file)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)
    try:
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except OSError:
        pass  # some filesystems do not support directory fsync
    return path


def read_checkpoint(path, map_location='cpu'):
    state = torch.load(path, map_location=map_location, weights_only=True)
    weights = state.get('model', state.get('model_state_dict', state)) if isinstance(state, dict) else {}
    if not isinstance(state, dict) or state.get('format') != FORMAT:
        if isinstance(weights, dict) and any(k in weights for k in LEGACY_KEYS):
            raise LegacyCheckpointError(
                f'{path} is a legacy v0 GLA/TinyStories checkpoint (GPT-2 vocabulary, SpikingGLATransformer). '
                'It cannot be loaded as Lolapop-EQ; use legacy/infer.py from tag v0-gla-tinystories.')
        raise ValueError(f'{path} is not a {FORMAT} checkpoint')
    return state


def load_checkpoint(path, device='cpu', backend: Optional[str] = None):
    """-> (EquilibriumLM in eval mode, full checkpoint dict)."""
    state = read_checkpoint(path, map_location='cpu')
    config = EQConfig(**state['config'])
    if backend is not None:
        config.backend = backend
    model = EquilibriumLM(config)
    model.load_state_dict(state['model'], strict=True)
    spikes = state.get('spikes')
    if spikes:
        model.spike_schedule(spikes)
    return model.to(device).eval(), state
