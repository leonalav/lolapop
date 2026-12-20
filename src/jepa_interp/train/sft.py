"""A0, A0+ and A1: LoRA fine-tuning on the answer, or on the execution trace and the answer.

    python -m jepa_interp.train.sft --config configs/a0_direct.yaml [--seed 1]

Writes runs/<arm>/seed<k>/adapter/. Rerunning resumes, or does nothing once the adapter exists.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..config import Config, load_config
from ..data.build import read_split
from ..data.format import cot_target, direct_prompt, direct_target
from ..models.backbone import add_lora, count_trainable, load_backbone
from .common import EpochBatches, fit, start_run
from .fused import FusedTrainer, supports


def encode(tokenizer, examples, arm: str) -> list[tuple[list[int], list[int]]]:
    """-> (prompt ids, target ids + EOS) per example. Tokenized apart, as they are when generating."""
    target = {'direct': direct_target, 'cot': cot_target}[arm]
    prompts = tokenizer([direct_prompt(e) for e in examples], add_special_tokens=False)['input_ids']
    targets = tokenizer([target(e) for e in examples], add_special_tokens=False)['input_ids']
    return [(p, t + [tokenizer.eos_token_id]) for p, t in zip(prompts, targets)]


def collate(rows, pad: int) -> dict:
    """Right-padded ids, mask and labels; labels are -100 everywhere but on the target."""
    width = max(len(p) + len(t) for p, t in rows)
    ids = torch.full((len(rows), width), pad)
    mask, labels = torch.zeros_like(ids), torch.full_like(ids, -100)
    for i, (p, t) in enumerate(rows):
        n = len(p) + len(t)
        ids[i, :n] = torch.tensor(p + t)
        mask[i, :n] = 1
        labels[i, len(p):n] = torch.tensor(t)
    return {'input_ids': ids, 'attention_mask': mask, 'labels': labels}


def chunked_cross_entropy(head, hidden, labels, chunk: int = 1024) -> torch.Tensor:
    """Mean cross-entropy of ``head(hidden)``, recomputing each chunk's logits in the backward pass: A1 has about
    7,000 targets per batch, whose fp32 logits over the 248K vocabulary would take 7 GB."""
    def part(h, y):
        return F.cross_entropy(head(h).float(), y, reduction='sum')
    total = sum(checkpoint(part, h, y, use_reentrant=False) for h, y in zip(hidden.split(chunk), labels.split(chunk)))
    return total / len(labels)


def target_loss(causal_lm, labels, **inputs) -> torch.Tensor:
    """Next-token loss with logits computed only where there is a label."""
    hidden = causal_lm.model(use_cache=False, **inputs).last_hidden_state[:, :-1]
    labels = labels[:, 1:]
    keep = labels != -100
    return chunked_cross_entropy(causal_lm.lm_head, hidden[keep], labels[keep])


def train(config: Config, examples, out: Path) -> list[float]:
    if not isinstance(config.lora_r, int):
        raise ValueError(f'lora_r is {config.lora_r!r}: compute the A0+ rank first (PLAN Task 9 step 6)')
    torch.manual_seed(config.seed)
    start_run(config, out)
    model, tokenizer = load_backbone(config)
    model = add_lora(model, config.lora_r, config.lora_alpha)
    model.gradient_checkpointing_enable({'use_reentrant': False})
    model.train()
    print(f'{config.arm}: {count_trainable(model):,} trainable parameters', flush=True)
    rows = encode(tokenizer, examples, config.arm)
    batches = EpochBatches([len(p) + len(t) for p, t in rows], config.train.batch_size, config.seed, config.train.epochs)
    causal_lm = model.get_base_model()
    fused = FusedTrainer(causal_lm) if supports(causal_lm) else None         # same loss, about twice as fast

    def loss_fn(_, indices):
        batch = collate([rows[i] for i in indices], tokenizer.pad_token_id)
        used = int(batch['attention_mask'].sum())
        batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
        if fused:
            return fused.loss(causal_lm.model.embed_tokens(batch['input_ids']), batch['labels']), used
        return target_loss(causal_lm, **batch), used

    losses = fit(config, out, {'lora': model}, batches, loss_fn)
    model.save_pretrained(out / 'adapter')
    return losses


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    parser.add_argument('--seed', type=int)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.seed is not None:
        config = replace(config, seed=args.seed)
    out = Path(config.run_dir) / Path(args.config).stem / f'seed{config.seed}'
    if (out / 'adapter').exists():
        print(f'{out} is finished')
        return
    train(config, read_split(config.data_dir, 'train'), out)


if __name__ == '__main__':
    main()
