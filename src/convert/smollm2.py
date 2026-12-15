"""SmolLM2 (Llama layout) -> Lolapop-EQ weight conversion. No Transformers import.

Layer map: prelude = donor layers ``prelude``, core = ``core`` (consecutive, shared and
iterated), coda = ``coda``. Every donor tensor is either mapped or belongs to a donor
layer that the layer map drops on purpose; any other tensor name is an error, and every
mapped tensor's shape is checked against the donor ``config.json``.

k/v projections expand the donor's grouped KV heads to one head per query head by
``repeat_interleave`` over the head axis, matching HF ``repeat_kv`` (KV head j serves
query heads j*r .. j*r + r - 1). The new parameters (β, decay, per-head out_norm,
inject_norm, f_norm) keep the EQ initialisation; inject/f norm scales are then set
by ``calibrate``. Blocks named in ``attention_blocks`` (an EQConfig override) keep the donor's
softmax attention with its RoPE (rope_theta from the donor config), so they start as exact
copies of the donor layers; they have no new mixer parameters.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Callable, Dict, Optional, Sequence

import torch

from ..models.equilibrium import EQConfig, EquilibriumLM, count_parameters

DONOR_REPO = 'HuggingFaceTB/SmolLM2-135M'
LAYER_KEY = re.compile(r'^model\.layers\.(\d+)\.(.+)$')
PER_LAYER = {
    'input_layernorm.weight': ('n1.scale', 'copy'),
    'self_attn.q_proj.weight': ('mix.q.weight', 'copy'),
    'self_attn.k_proj.weight': ('mix.k.weight', 'expand_kv'),
    'self_attn.v_proj.weight': ('mix.v.weight', 'expand_kv'),
    'self_attn.o_proj.weight': ('mix.o.weight', 'copy'),
    'post_attention_layernorm.weight': ('n2.scale', 'copy'),
    'mlp.gate_proj.weight': ('ffn.gate.weight', 'copy'),
    'mlp.up_proj.weight': ('ffn.up.weight', 'copy'),
    'mlp.down_proj.weight': ('ffn.down.weight', 'copy'),
}
GLOBAL = {'model.embed_tokens.weight': 'embed.weight', 'model.norm.weight': 'final_norm.scale'}
NEW_PARAMETERS = ('mix.beta.', 'mix.decay.', 'mix.out_norm.', 'inject_norm.', 'f_norm.', 'feedback')


def load_donor(repo: str = DONOR_REPO, revision: Optional[str] = None, local_dir=None):
    """-> (config dict, {name: fp32 tensor}, provenance dict) via safetensors + huggingface_hub."""
    from safetensors.torch import load_file
    if local_dir is None:
        from huggingface_hub import hf_hub_download
        weights = Path(hf_hub_download(repo, 'model.safetensors', revision=revision))
        config_path = Path(hf_hub_download(repo, 'config.json', revision=revision))
        snapshot = weights.parent.name
    else:
        weights, config_path, snapshot = Path(local_dir) / 'model.safetensors', Path(local_dir) / 'config.json', 'local'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    tensors = {k: v.float() for k, v in load_file(str(weights)).items()}
    return config, tensors, {'repo': repo if local_dir is None else str(local_dir), 'revision': snapshot}


def expected_shapes(donor: Dict) -> Dict[str, tuple]:
    d, f = donor['hidden_size'], donor['intermediate_size']
    kv = donor['num_key_value_heads'] * (d // donor['num_attention_heads'])
    shapes = {'model.embed_tokens.weight': (donor['vocab_size'], d), 'model.norm.weight': (d,)}
    per = {'input_layernorm.weight': (d,), 'post_attention_layernorm.weight': (d,),
           'self_attn.q_proj.weight': (d, d), 'self_attn.k_proj.weight': (kv, d),
           'self_attn.v_proj.weight': (kv, d), 'self_attn.o_proj.weight': (d, d),
           'mlp.gate_proj.weight': (f, d), 'mlp.up_proj.weight': (f, d), 'mlp.down_proj.weight': (d, f)}
    for i in range(donor['num_hidden_layers']):
        shapes.update({f'model.layers.{i}.{k}': v for k, v in per.items()})
    if not donor.get('tie_word_embeddings', False):
        shapes['lm_head.weight'] = (donor['vocab_size'], d)
    return shapes


def validate_donor(donor: Dict, tensors: Dict[str, torch.Tensor]):
    if donor.get('hidden_act', 'silu') != 'silu' or donor.get('attention_bias') or donor.get('mlp_bias'):
        raise ValueError('donor must be a bias-free SiLU/SwiGLU Llama layout')
    if not donor.get('tie_word_embeddings', False):
        raise ValueError('EQ ties the head to the embedding; donor must use tied embeddings')
    shapes = expected_shapes(donor)
    unknown = sorted(set(tensors) - set(shapes))
    missing = sorted(set(shapes) - set(tensors))
    if unknown or missing:
        raise ValueError(f'donor tensors do not match config.json: unknown={unknown[:5]} missing={missing[:5]}')
    wrong = [(k, tuple(tensors[k].shape), s) for k, s in shapes.items() if tuple(tensors[k].shape) != s]
    if wrong:
        raise ValueError(f'donor tensor shapes differ from config.json: {wrong[:5]}')


def eq_config_from_donor(donor: Dict, layer_map: Dict[str, Sequence[int]], **overrides) -> EQConfig:
    values = dict(vocab_size=donor['vocab_size'], d_model=donor['hidden_size'],
                  num_heads=donor['num_attention_heads'], d_ff=donor['intermediate_size'],
                  norm_eps=donor['rms_norm_eps'], n_prelude=len(layer_map['prelude']),
                  n_core=len(layer_map['core']), n_coda=len(layer_map['coda']),
                  bos_id=donor['bos_token_id'], eos_id=donor['eos_token_id'],
                  rope_theta=float(donor.get('rope_theta', 10000.0)))
    values.update(overrides)
    return EQConfig(**values)


def default_layer_map(donor: Dict, core: Sequence[int], prelude=(0, 1), coda_count: int = 2):
    n = donor['num_hidden_layers']
    core = list(core)
    if core != list(range(core[0], core[0] + len(core))):
        raise ValueError('core layers must be consecutive')
    layer_map = {'prelude': list(prelude), 'core': core, 'coda': list(range(n - coda_count, n))}
    used = layer_map['prelude'] + core + layer_map['coda']
    if len(set(used)) != len(used) or min(used) < 0 or max(used) >= n:
        raise ValueError(f'invalid/overlapping layer map {layer_map} for a {n}-layer donor')
    if not max(layer_map['prelude']) < min(core) <= max(core) < min(layer_map['coda']):
        raise ValueError('layer map must keep donor order prelude < core < coda')
    return layer_map


def expand_kv(weight: torch.Tensor, num_heads: int, num_kv_heads: int) -> torch.Tensor:
    """[kv*D, d] -> [H*D, d], KV head j repeated for query heads j*r .. j*r + r - 1."""
    rows, d = weight.shape
    head_dim = rows // num_kv_heads
    repeat = num_heads // num_kv_heads
    return weight.view(num_kv_heads, head_dim, d).repeat_interleave(repeat, 0).reshape(num_heads * head_dim, d)


def convert(donor: Dict, tensors: Dict[str, torch.Tensor], layer_map: Dict[str, Sequence[int]], **overrides):
    """-> (EquilibriumLM, report). Fails on any unknown, missing or mis-shaped tensor."""
    validate_donor(donor, tensors)
    config = eq_config_from_donor(donor, layer_map, **overrides)
    model = EquilibriumLM(config)
    target = model.state_dict()
    destination = {}
    for group in ('prelude', 'core', 'coda'):
        for position, layer in enumerate(layer_map[group]):
            destination[layer] = f'{group}.{position}.'
    assigned, dropped = {}, []
    for name, tensor in tensors.items():
        if name in GLOBAL:
            assigned[GLOBAL[name]] = (name, tensor)
            continue
        match = LAYER_KEY.match(name)
        if not match or match.group(2) not in PER_LAYER:
            raise ValueError(f'unmapped donor tensor {name}')
        layer, suffix = int(match.group(1)), match.group(2)
        if layer not in destination:
            dropped.append(name)
            continue
        key, transform = PER_LAYER[suffix]
        if transform == 'expand_kv':
            tensor = expand_kv(tensor, donor['num_attention_heads'], donor['num_key_value_heads'])
        assigned[destination[layer] + key] = (name, tensor)
    for key, (source, tensor) in assigned.items():
        if key not in target or target[key].shape != tensor.shape:
            raise ValueError(f'{source} -> {key}: shape {tuple(tensor.shape)} does not fit the EQ model')
        target[key] = tensor.to(target[key].dtype)
    untouched = sorted(k for k in target if k not in assigned)
    unexpected_new = [k for k in untouched if not any(tag in k for tag in NEW_PARAMETERS)]
    if unexpected_new:
        raise ValueError(f'EQ parameters left without a donor source: {unexpected_new[:5]}')
    model.load_state_dict(target, strict=True)
    dropped_layers = sorted({int(LAYER_KEY.match(n).group(1)) for n in dropped})
    report = {'layer_map': {k: list(v) for k, v in layer_map.items()}, 'mapped_tensors': len(assigned),
              'mapping': {k: s for k, (s, _) in sorted(assigned.items())},
              'new_parameters': untouched, 'dropped_donor_layers': dropped_layers,
              'dropped_donor_tensors': len(dropped), 'parameters': count_parameters(model),
              'eq_config': {k: v for k, v in vars(config).items()}}
    return model, report


@torch.no_grad()
def calibrate(model: EquilibriumLM, donor_hidden: Callable, batches: Sequence[torch.Tensor],
              layer_map: Dict[str, Sequence[int]]):
    """Set inject_norm / f_norm scales so x and y enter the core/coda at the donor's scale.

    ``donor_hidden(ids)`` returns the donor residual streams: a tuple where entry i is the
    input to donor layer i (HF ``output_hidden_states`` order). Per channel j:

        inject scale_j = RMS_j(h_core_in) / RMS_j(unit-RMS(h_prelude_out))
        f scale_j      = RMS_j(h_coda_in) / RMS_j(unit-RMS(h_core_out))

    i.e. the donor's own stream entering the dropped gap is mapped to the scale of the
    stream after the gap. Returns the measured statistics for the conversion report.
    """
    prelude_out = layer_map['prelude'][-1] + 1
    core_in, core_out = layer_map['core'][0], layer_map['core'][-1] + 1
    coda_in = layer_map['coda'][0]
    sums = {k: 0. for k in ('core_in', 'coda_in', 'prelude_unit', 'core_unit')}
    count = 0

    def unit(h):
        return h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + model.config.norm_eps)  # as RMSNorm

    for ids in batches:
        hidden = donor_hidden(ids)
        flat = lambda h: h.float().reshape(-1, h.shape[-1])
        sums['core_in'] = sums['core_in'] + flat(hidden[core_in]).pow(2).sum(0)
        sums['coda_in'] = sums['coda_in'] + flat(hidden[coda_in]).pow(2).sum(0)
        sums['prelude_unit'] = sums['prelude_unit'] + unit(flat(hidden[prelude_out])).pow(2).sum(0)
        sums['core_unit'] = sums['core_unit'] + unit(flat(hidden[core_out])).pow(2).sum(0)
        count += flat(hidden[0]).shape[0]
    rms = {k: (v / count).sqrt().cpu() for k, v in sums.items()}
    inject = rms['core_in'] / rms['prelude_unit'].clamp_min(1e-6)
    f_scale = rms['coda_in'] / rms['core_unit'].clamp_min(1e-6)
    model.inject_norm.scale.copy_(inject.to(model.inject_norm.scale))
    model.f_norm.scale.copy_(f_scale.to(model.f_norm.scale))
    overall = lambda v: float(v.pow(2).mean().sqrt())
    return {'tokens': count, 'layers': {'prelude_out': prelude_out, 'core_in': core_in,
                                        'core_out': core_out, 'coda_in': coda_in},
            'donor_rms_core_in': overall(rms['core_in']), 'donor_rms_coda_in': overall(rms['coda_in']),
            'inject_scale_rms': overall(inject), 'inject_scale_max': float(inject.max()),
            'f_scale_rms': overall(f_scale), 'f_scale_max': float(f_scale.max()),
            'ratio_coda_in_over_core_in': overall(rms['coda_in']) / overall(rms['core_in'])}
