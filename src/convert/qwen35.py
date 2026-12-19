"""Qwen3.5-0.8B (text model) -> HybridLM, exactly; and attention -> Gated DeltaNet layer replacement.

    python -m src.convert.qwen35 --output checkpoints/qwen35/donor.pt --verify

The donor is pinned by commit and by the sha256 of its weights. Its 24 text layers are 18 Gated
DeltaNet and 6 gated-attention layers (3, 7, 11, 15, 19, 23). Conversion copies every text tensor;
the vision tower and the multi-token-prediction head are dropped by name, and any other tensor is
an error. ``--verify`` compares logits with the Transformers implementation in fp32.

``replace_attention`` turns chosen attention layers into Gated DeltaNet layers. Everything else is
untouched, so the replaced mixers are the only difference from the donor.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re
from typing import Dict, Iterable, Optional, Sequence, Tuple

import torch

from ..models.hybrid import ATTENTION, DELTA, GatedDeltaNet, HybridConfig, HybridLM

DONOR_REPO = 'Qwen/Qwen3.5-0.8B'
DONOR_REVISION = '2fc06364715b967f1860aea9cf38778875588b17'
DONOR_SHA256 = '04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696'
TEXT_PREFIX = 'model.language_model.'
DROPPED = re.compile(r'^(model\.visual\.|mtp\.)')
FORMAT = 'lolapop-hybrid-v1'
LAYER_KINDS = {'linear_attention': DELTA, 'full_attention': ATTENTION}
DEFAULT_LOOP = (12, 16)


def load_donor(repo: str = DONOR_REPO, revision: str = DONOR_REVISION, verify: bool = True):
    """-> (text config dict, {name: tensor}, provenance). Checks the pinned weights' sha256."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    config = json.loads(Path(hf_hub_download(repo, 'config.json', revision=revision)).read_text())['text_config']
    index = json.loads(Path(hf_hub_download(repo, 'model.safetensors.index.json', revision=revision)).read_text())
    tensors, digests = {}, {}
    for name in sorted(set(index['weight_map'].values())):
        path = hf_hub_download(repo, name, revision=revision)
        if verify:
            with open(path, 'rb') as file:
                digests[name] = hashlib.file_digest(file, 'sha256').hexdigest()
        tensors.update(load_file(path))
    if verify and (repo, revision) == (DONOR_REPO, DONOR_REVISION) and list(digests.values()) != [DONOR_SHA256]:
        raise ValueError(f'donor weights do not match the pinned sha256: {digests}')
    return config, tensors, {'repo': repo, 'revision': revision, 'sha256': digests}


def hybrid_config(donor: Dict, loop: Optional[Tuple[int, int]] = DEFAULT_LOOP, **overrides) -> HybridConfig:
    if donor.get('hidden_act') != 'silu' or donor.get('attention_bias') or not donor.get('tie_word_embeddings') \
            or not donor.get('attn_output_gate', True):
        raise ValueError('donor is not a bias-free, tied, gated Qwen3.5 text model')
    rope = donor['rope_parameters']
    if rope['rope_type'] != 'default':
        raise ValueError(f"unsupported RoPE type {rope['rope_type']}")
    values = dict(vocab_size=donor['vocab_size'], d_model=donor['hidden_size'], d_ff=donor['intermediate_size'],
                  layer_types=[LAYER_KINDS[t] for t in donor['layer_types']],
                  attn_heads=donor['num_attention_heads'], attn_kv_heads=donor['num_key_value_heads'],
                  attn_head_dim=donor['head_dim'], rope_theta=float(rope['rope_theta']),
                  rope_fraction=float(rope['partial_rotary_factor']),
                  delta_k_heads=donor['linear_num_key_heads'], delta_v_heads=donor['linear_num_value_heads'],
                  delta_k_dim=donor['linear_key_head_dim'], delta_v_dim=donor['linear_value_head_dim'],
                  conv_kernel=donor['linear_conv_kernel_dim'], norm_eps=donor['rms_norm_eps'],
                  loop_start=loop[0] if loop else 0, loop_end=loop[1] if loop else 0, eos_id=donor['eos_token_id'])
    values.update(overrides)
    return HybridConfig(**values)


def convert(donor: Dict, tensors: Dict[str, torch.Tensor], loop=DEFAULT_LOOP, dtype=torch.float32, **overrides):
    """-> (HybridLM, report). Every text tensor is copied; only ``loop_gain`` (zeros) is new."""
    config = hybrid_config(donor, loop, **overrides)
    with torch.device('meta'):
        model = HybridLM(config)
    state, dropped = {}, {'visual': 0, 'mtp': 0}
    for name, tensor in tensors.items():
        if DROPPED.match(name):
            dropped['mtp' if name.startswith('mtp.') else 'visual'] += tensor.numel()
        elif name.startswith(TEXT_PREFIX):
            state[name[len(TEXT_PREFIX):]] = tensor.to(dtype)
        else:
            raise ValueError(f'unmapped donor tensor {name}')
    new = []
    if config.has_loop:
        state['loop_gain'] = torch.zeros(config.d_model)
        new.append('loop_gain')
    model.load_state_dict(state, strict=True, assign=True)     # any missing/extra/mis-shaped tensor raises
    dims = int(config.attn_head_dim * config.rope_fraction)
    model.inv_freq = 1.0 / config.rope_theta ** (torch.arange(0, dims, 2).float() / dims)
    report = {'copied_tensors': len(state) - len(new), 'new_parameters': new, 'dropped_parameters': dropped,
              'parameters': sum(p.numel() for p in model.parameters()),
              'attention_layers': attention_layers(model), 'loop': [config.loop_start, config.loop_end]}
    return model, report


def attention_layers(model: HybridLM):
    return [i for i, kind in enumerate(model.config.layer_types) if kind == ATTENTION]


def delta_init(model: HybridLM, layer: int, init: str = 'neighbour') -> GatedDeltaNet:
    """A Gated DeltaNet mixer to take an attention layer's place.

    'neighbour'  the donor's own Gated DeltaNet from the closest earlier delta layer
    'attention'  q/k/v/o projections from the attention layer itself (each 256-wide head split into two
                 128-wide ones, the 2 K/V heads repeated for the 8 query heads); the rest as 'neighbour',
                 with an identity convolution
    'fresh'      random projections
    """
    config, weight = model.config, model.embed_tokens.weight
    mixer = GatedDeltaNet(config)
    if init == 'fresh':
        return mixer.to(weight.device)
    source = next((i for i in range(layer - 1, -1, -1) if config.layer_types[i] == DELTA), None)
    if source is None:
        raise ValueError(f'no delta layer before layer {layer}')
    mixer.load_state_dict({k: v.detach().float() for k, v in model.layers[source].mixer.state_dict().items()})
    if init == 'attention':
        attention = model.layers[layer].mixer
        size = attention.heads * attention.dim
        if not size == mixer.kh * mixer.kd == mixer.vh * mixer.vd:
            raise ValueError("init 'attention' needs equal attention and delta widths")
        groups = attention.heads // attention.kv

        def expand(w):
            return w.view(attention.kv, attention.dim, -1).repeat_interleave(groups, 0).reshape(size, -1)
        with torch.no_grad():
            q = attention.q_proj.weight.view(attention.heads, 2, attention.dim, -1)[:, 0].reshape(size, -1)
            mixer.in_proj_qkv.weight.copy_(torch.cat([q, expand(attention.k_proj.weight), expand(attention.v_proj.weight)]))
            mixer.out_proj.weight.copy_(attention.o_proj.weight)
            mixer.conv1d.weight.zero_()
            mixer.conv1d.weight[..., -1] = 1.0
    elif init != 'neighbour':
        raise ValueError(f'unknown init {init!r}')
    return mixer.to(weight.device)


def replace_attention(model: HybridLM, mixers: Dict[int, GatedDeltaNet]) -> HybridLM:
    """A model whose given attention layers use the given delta mixers. All other modules are shared
    with ``model`` (no copies); ``model`` itself is unchanged."""
    config = copy.deepcopy(model.config)
    for layer in mixers:
        if config.layer_types[layer] != ATTENTION:
            raise ValueError(f'layer {layer} is not an attention layer')
        config.layer_types[layer] = DELTA
    replaced = copy.copy(model)
    replaced.config = config
    replaced._modules = dict(model._modules)
    layers = []
    for i, block in enumerate(model.layers):
        if i in mixers:
            block = copy.copy(block)
            block._modules = {k: v for k, v in block._modules.items() if k != 'self_attn'}
            block._modules['linear_attn'] = mixers[i]
        layers.append(block)
    replaced._modules['layers'] = torch.nn.ModuleList(layers)
    return replaced


def add_retention(model: HybridLM, layers: Iterable[int] = None, **settings) -> HybridLM:
    """A model with new retention gates on the given attention layers (default: all that are left). Weights are
    shared with ``model``, which is unchanged. ``settings``: the config's retention fields without the prefix."""
    config = copy.deepcopy(model.config)
    config.retention_layers = attention_layers(model) if layers is None else sorted(layers)
    for name, value in settings.items():
        if not hasattr(config, f'retention_{name}'):
            raise ValueError(f'unknown retention setting {name!r}')
        setattr(config, f'retention_{name}', value)
    config.__post_init__()
    gated = copy.copy(model)
    gated.config, gated._modules = config, dict(model._modules)
    blocks = []
    for i, block in enumerate(model.layers):
        if i in config.retention_layers:
            block, mixer = copy.copy(block), copy.copy(block.mixer)
            mixer._modules, mixer.config = dict(mixer._modules), config
            mixer.add_retention()
            for new in filter(None, (mixer.retention, mixer.fold)):
                new.to(mixer.q_proj.weight.device)
            block._modules = {**block._modules, 'self_attn': mixer}
        blocks.append(block)
    gated._modules['layers'] = torch.nn.ModuleList(blocks)
    return gated


def layers_to_convert(model: HybridLM, keep: Iterable[int] = ()) -> Sequence[int]:
    return [i for i in attention_layers(model) if i not in set(keep)]


# ------------------------------------------------------------------ checkpoints

def save_hybrid(path, model: HybridLM, skip: Iterable[str] = (), **extra):
    """Atomic save. ``skip``: parameter names left out (frozen donor tensors); ``load_hybrid`` then
    takes them from the pinned donor."""
    from dataclasses import asdict
    import os
    skip = set(skip)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {'format': FORMAT, 'config': asdict(model.config), 'from_donor': sorted(skip),
             'donor': {'repo': DONOR_REPO, 'revision': DONOR_REVISION, 'sha256': DONOR_SHA256},
             'model': {k: v for k, v in model.state_dict().items() if k not in skip}, **extra}
    temporary = path.with_suffix(path.suffix + '.tmp')
    with open(temporary, 'wb') as file:
        torch.save(state, file)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)
    return path


def read_hybrid(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(state, dict) or state.get('format') != FORMAT:
        raise ValueError(f'{path} is not a {FORMAT} checkpoint')
    return state


def load_hybrid(path, device='cpu', backend: Optional[str] = None, dtype=torch.float32):
    """-> (HybridLM in eval mode, checkpoint dict)."""
    state = read_hybrid(path)
    weights = dict(state['model'])
    if state['from_donor']:
        _, tensors, _ = load_donor(verify=False)
        for name in state['from_donor']:
            weights[name] = tensors[TEXT_PREFIX + name]
    config = HybridConfig(**state['config'])
    if backend is not None:
        config.backend = backend
    with torch.device('meta'):
        model = HybridLM(config)
    model.load_state_dict({k: v.to(dtype) for k, v in weights.items()}, strict=True, assign=True)
    dims = int(config.attn_head_dim * config.rope_fraction)
    model.inv_freq = 1.0 / config.rope_theta ** (torch.arange(0, dims, 2).float() / dims)
    return model.to(device).eval(), state


# ------------------------------------------------------------------ verification

@torch.no_grad()
def verify_against_transformers(model: HybridLM, ids, reference=None, iters=(1, 4)) -> Dict:
    """Max |logit difference| from the Transformers model, at each loop iteration count."""
    if reference is None:
        from transformers import AutoModelForCausalLM
        reference = AutoModelForCausalLM.from_pretrained(DONOR_REPO, revision=DONOR_REVISION, dtype=torch.float32)
    reference = reference.to(ids.device).eval()
    expected = reference(input_ids=ids, use_cache=False).logits.float()
    result = {'logit_rms': float(expected.pow(2).mean().sqrt())}
    for k in iters:
        logits, out = model.logits(ids, iters=k)
        difference = (logits.float() - expected).abs()
        result[f'iters{k}'] = {
            'max_abs_difference': float(difference.max()), 'mean_abs_difference': float(difference.mean()),
            'same_argmax': float((logits.argmax(-1) == expected.argmax(-1)).float().mean()),
            'residual': None if out['residual'] is None else float(out['residual'].max())}
    return result


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--loop', type=int, nargs=2, default=DEFAULT_LOOP, metavar=('START', 'END'))
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--verify-tokens', type=int, default=512)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args(argv)
    donor, tensors, provenance = load_donor()
    model, report = convert(donor, tensors, tuple(args.loop))
    report['donor'] = provenance
    if args.verify:
        from ..data.tokenizer import load_tokenizer
        text = Path(__file__).resolve().parents[2].joinpath('LICENSE').read_text()
        ids = torch.from_numpy(load_tokenizer(DONOR_REPO).encode(text).astype('int64'))[None, :args.verify_tokens]
        report['verify'] = {'device': args.device, 'tokens': ids.numel(),
                            **verify_against_transformers(model.to(args.device), ids.to(args.device))}
    if args.output:
        save_hybrid(args.output, model.cpu(), conversion=report)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
