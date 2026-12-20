"""YAML configs. An arm's file names its parent with ``defaults: base.yaml`` and overrides keys of it."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import hashlib
import json
from pathlib import Path

import yaml


@dataclass(frozen=True)
class TrainConfig:
    lr: float = 2e-4
    batch_size: int = 32
    grad_accum: int = 1
    epochs: int = 1
    warmup_ratio: float = 0.03
    lr_interpreter: float = 2e-4            # latent arms: stage B, the interpreter
    max_steps: int | None = None            # smoke runs stop here
    checkpoint_minutes: float = 15.0


@dataclass(frozen=True)
class Config:
    model_id: str = ''
    model_revision: str | None = None
    l_x: int | None = None                  # None: round(0.75 * num_layers)
    l_y: int | None = None                  # None: round(0.5 * num_layers)
    m_slots: int = 16
    d_pred: int = 512
    lora_r: int | str = 16                  # 'auto' until the A0+ rank is computed
    lora_alpha: int = 32
    max_prompt: int = 384
    max_trace: int = 300
    max_new_cot: int = 320
    max_new_short: int = 24
    seed: int = 0
    data_dir: str = 'data/programs'
    run_dir: str = 'runs'
    arm: str | None = None
    n_train: int = 40_000                   # per level
    n_val: int = 1_000                      # per level
    n_test: int = 3_000                     # per level
    train: TrainConfig = field(default_factory=TrainConfig)


def _check(values: dict, cls, where: str):
    unknown = set(values) - {f.name for f in fields(cls)}
    if unknown:
        raise KeyError(f'unknown {where} keys: {sorted(unknown)}')


def _read(path: Path) -> dict:
    values = yaml.safe_load(path.read_text()) or {}
    parent = values.pop('defaults', None)
    if parent is None:
        return values
    merged = _read(path.parent / parent)
    train = {**merged.get('train', {}), **values.pop('train', {})}
    return {**merged, **values, 'train': train}


def load_config(path: str) -> Config:
    values = _read(Path(path))
    _check(values, Config, 'config')
    train = values.pop('train', {})
    _check(train, TrainConfig, 'train')
    return Config(**values, train=TrainConfig(**train))


def config_hash(config: Config) -> str:
    return hashlib.sha256(json.dumps(asdict(config), sort_keys=True).encode()).hexdigest()[:12]
