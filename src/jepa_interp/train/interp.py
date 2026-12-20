"""Gate G2: train the interpreter to read true target embeddings, and measure how many answers it recovers.

    python -m jepa_interp.train.interp --config configs/g2_interp.yaml --mode slots --layer l_y

Writes runs/g2/<mode>_L<layer>/{interpreter.pt,summary_val.json}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ..config import Config, load_config
from ..data.build import read_split
from ..eval.metrics import exact_match
from ..models.backbone import count_trainable, load_backbone, text_config
from ..models.interpreter import Interpreter
from ..models.target import TargetEncoder
from .common import EpochBatches, fit, save_atomic, start_run, trainable_state


class TargetTable:
    """Targets of every distinct answer, encoded once and kept on the CPU in bf16."""

    def __init__(self, encoder: TargetEncoder, answers):
        self.index = {a: i for i, a in enumerate(sorted(set(answers)))}
        names, parts = list(self.index), []
        for start in range(0, len(names), 512):
            S, mask = encoder.encode(names[start:start + 512])
            parts.append((S.bfloat16().cpu(), mask.cpu()))
        self.S, self.mask = (torch.cat(p) for p in zip(*parts))

    def __call__(self, answers):
        rows = torch.tensor([self.index[a] for a in answers])
        return self.S[rows].cuda().float(), self.mask[rows].cuda()


def accuracy(interpreter, table, examples, batch: int = 256) -> float:
    interpreter.eval()
    right = 0
    for start in range(0, len(examples), batch):
        part = examples[start:start + batch]
        texts = interpreter.generate(*table([e.answer_str for e in part]))
        right += sum(exact_match(t, e.answer) for t, e in zip(texts, part))
    interpreter.train()
    return 100 * right / len(examples)


def train(config: Config, mode: str, layer: int, examples, val, out: Path) -> dict:
    torch.manual_seed(config.seed)
    start_run(config, out)
    frozen, tok = load_backbone(config)
    table = TargetTable(TargetEncoder(frozen, tok, layer, mode, config.m_slots),
                        [e.answer_str for e in [*examples, *val]])
    interpreter = Interpreter(frozen, tok, text_config(frozen).hidden_size, config.lora_r, config.lora_alpha)
    interpreter.train()
    answers = [e.answer_str for e in examples]
    batches = EpochBatches([len(a) for a in answers], config.train.batch_size, config.seed, config.train.epochs)

    def loss_fn(_, indices):
        part = [answers[i] for i in indices]
        S, mask = table(part)
        return interpreter.loss(S, mask, part), len(part) * (S.shape[1] + 8)

    losses = fit(config, out, {'interpreter': interpreter}, batches, loss_fn)
    save_atomic(out / 'interpreter.pt', {'mode': mode, 'layer': layer, **trainable_state({'interpreter': interpreter})})
    trained = {e.answer_str for e in examples}
    unseen = [e for e in val if e.answer_str not in trained]
    summary = {'mode': mode, 'layer': layer, 'em': accuracy(interpreter, table, val), 'n': len(val),
               'em_on_answers_not_in_train': accuracy(interpreter, table, unseen) if unseen else None,
               'n_not_in_train': len(unseen), 'final_loss': losses[-1],
               'trainable_parameters': count_trainable(interpreter)}
    (out / 'summary_val.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary), flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    parser.add_argument('--mode', choices=['pool', 'slots'], required=True)
    parser.add_argument('--layer', choices=['l_y', 'l_y_alt'], default='l_y')
    args = parser.parse_args(argv)
    config = load_config(args.config)
    from transformers import AutoConfig
    depth = AutoConfig.from_pretrained(config.model_id, revision=config.model_revision).get_text_config().num_hidden_layers
    half = round(0.5 * depth) if config.l_y is None else config.l_y
    layer = half if args.layer == 'l_y' else round(0.75 * depth)
    out = Path(config.run_dir) / 'g2' / f'{args.mode}_L{layer}'
    if (out / 'summary_val.json').exists():
        print((out / 'summary_val.json').read_text())
        return
    val = [e for level in ('D1', 'D2', 'D3') for e in read_split(config.data_dir, f'val_{level}')]
    train(config, args.mode, layer, read_split(config.data_dir, 'train'), val, out)


if __name__ == '__main__':
    main()
