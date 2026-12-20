"""The frozen Qwen, features from one of its layers, and LoRA wrapping."""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_backbone(cfg):
    """-> (model, tokenizer): frozen, bf16, SDPA, eval mode, on the GPU when there is one."""
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, revision=cfg.model_revision)
    model = AutoModelForCausalLM.from_pretrained(cfg.model_id, revision=cfg.model_revision, dtype=torch.bfloat16,
                                                 attn_implementation='sdpa')
    model.requires_grad_(False)
    return model.to('cuda' if torch.cuda.is_available() else 'cpu').eval(), tokenizer


def text_config(model):
    return model.config.get_text_config()


def feature_layers(cfg, model) -> tuple[int, int]:
    """(l_x, l_y), by default 3/4 and 1/2 of the depth."""
    n = text_config(model).num_hidden_layers
    return (round(0.75 * n) if cfg.l_x is None else cfg.l_x), (round(0.5 * n) if cfg.l_y is None else cfg.l_y)


class _Stop(Exception):
    pass


@torch.no_grad()
def layer_features(model, input_ids, attention_mask, layer: int) -> torch.Tensor:
    """``hidden_states[layer]``, the stream entering decoder layer ``layer``, as [B, T, d].

    A pre-hook on that layer keeps its input and raises, so later layers never run. Unlike calling the layers by
    hand, this leaves masks and positions to the model's own forward, so it works for Qwen3.5 and Qwen3 alike.
    """
    kept = []

    def stop(_, args, kwargs):
        kept.append(args[0] if args else kwargs['hidden_states'])
        raise _Stop

    handle = model.model.layers[layer].register_forward_pre_hook(stop, with_kwargs=True)
    try:
        model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    except _Stop:
        pass
    finally:
        handle.remove()
    return kept[0]


def add_lora(model, r: int, alpha: int):
    """LoRA on every linear layer except the LM head. The adapters are fp32; the base stays frozen bf16."""
    from peft import LoraConfig, get_peft_model
    return get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.05, target_modules='all-linear',
                                            task_type='CAUSAL_LM'))


def count_trainable(module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
