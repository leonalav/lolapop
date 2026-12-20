"""A2: the looped JEPA predictor, then the interpreter on its predictions.

    python -m jepa_interp.train.latent --config configs/a2_latent.yaml [--seed 1]

Stage A trains the predictor alone, with k ~ Uniform{1..8} per batch, against the target selected by gate G2.
Stage B tunes the G2 interpreter for one epoch, half on true targets and half on detached predictions.
Writes runs/<config name>/seed<k>/{predictor.pt,interpreter.pt}. Rerunning resumes or skips finished stages.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import random

import torch
import yaml

from ..config import Config, load_config
from ..data.build import read_split
from ..data.format import direct_prompt, query_text
from ..models.backbone import count_trainable, feature_layers, layer_features, load_backbone, text_config
from ..models.interpreter import Interpreter
from ..models.predictor import LatentModel, jepa_loss
from ..models.target import TargetEncoder
from .common import EpochBatches, fit, load_trainable, save_atomic, start_run, trainable_state
from .interp import TargetTable

K_TRAIN = 8


def selected_target(config: Config) -> dict:
    """{'mode', 'layer', 'interpreter'} as chosen by gate G2."""
    return yaml.safe_load((Path(config.run_dir) / 'SELECTED_TARGET.yaml').read_text())


class Encoder:
    """Programs and queries -> the frozen model's features. The only place where program text enters the latent arm."""

    def __init__(self, model, tok, layer: int):
        self.model, self.tok, self.layer = model, tok, layer

    def tokens(self, examples):
        ids = lambda texts: self.tok(texts, add_special_tokens=False)['input_ids']
        return list(zip(ids([direct_prompt(e) for e in examples]), ids([query_text(e) for e in examples])))

    def _pad(self, rows):
        width, device = max(map(len, rows)), self.model.device
        ids = torch.tensor([r + [self.tok.pad_token_id] * (width - len(r)) for r in rows]).to(device)
        return ids, torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows]).to(device)

    @torch.no_grad()
    def __call__(self, rows):
        (code, code_mask), (query, query_mask) = (self._pad(part) for part in zip(*rows))
        return (layer_features(self.model, code, code_mask, self.layer), code_mask,
                self.model.model.embed_tokens(query), query_mask)


def train(config: Config, examples, val, out: Path, target: dict) -> dict:
    torch.manual_seed(config.seed)
    start_run(config, out)
    (out / 'target.yaml').write_text(yaml.safe_dump(target))
    frozen, tok = load_backbone(config)
    d = text_config(frozen).hidden_size
    encoder = Encoder(frozen, tok, feature_layers(config, frozen)[0])
    targets = TargetEncoder(frozen, tok, target['layer'], target['mode'], config.m_slots)
    table = TargetTable(targets, [e.answer_str for e in [*examples, *val]])
    latent = LatentModel(d, config.d_pred, targets.m).cuda()
    rows, answers = encoder.tokens(examples), [e.answer_str for e in examples]
    lengths = [len(code) for code, _ in rows]
    batches = lambda epochs: EpochBatches(lengths, config.train.batch_size, config.seed, epochs)

    def predict(step, indices, name):
        k = random.Random(f'{config.seed}-{name}-{step}').randint(1, K_TRAIN)
        return latent(*encoder([rows[i] for i in indices]), k)

    def loss_a(step, indices):
        S, mask = table([answers[i] for i in indices])
        return jepa_loss(predict(step, indices, 'A'), S, mask), sum(lengths[i] for i in indices)

    @torch.no_grad()
    def validate():
        latent.eval()
        val_rows, result = encoder.tokens(val), {}
        order = sorted(range(len(val)), key=lambda i: len(val_rows[i][0]))
        for k in (1, 2, 4, 8, 16):
            total = 0.0
            for start in range(0, len(val), 128):
                part = order[start:start + 128]
                with torch.autocast('cuda', torch.bfloat16):
                    S_hat = latent(*encoder([val_rows[i] for i in part]), k)
                total += float(jepa_loss(S_hat, *table([val[i].answer_str for i in part]))) * len(part)
            result[k] = total / len(val)
        latent.train()
        return result

    report = {'trainable_predictor': count_trainable(latent)}
    if not (out / 'predictor.pt').exists():
        report['val_loss_before'] = validate()
        fit(config, out, {'latent': latent}, batches(config.train.epochs), loss_a, 'stage_a')
        save_atomic(out / 'predictor.pt', trainable_state({'latent': latent}))
    load_trainable({'latent': latent}, torch.load(out / 'predictor.pt', weights_only=True))
    report['val_loss'] = validate()
    print(json.dumps(report), flush=True)

    interpreter = Interpreter(load_backbone(config)[0], tok, d, config.lora_r, config.lora_alpha)
    load_trainable({'interpreter': interpreter}, torch.load(target['interpreter'], weights_only=True))
    interpreter.train()
    latent.eval()
    report['trainable_interpreter'] = count_trainable(interpreter)
    report['trainable_total'] = report['trainable_predictor'] + report['trainable_interpreter']

    def loss_b(step, indices):
        part = [answers[i] for i in indices]
        S, mask = table(part)
        with torch.no_grad():
            S_hat = predict(step, indices, 'B').float()
        predicted = torch.arange(len(part), device=S.device) % 2 == 1
        S = torch.where(predicted[:, None, None], S_hat, S)
        mask = torch.where(predicted[:, None], 1, mask)             # a prediction's length is not known
        return interpreter.loss(S, mask, part), sum(lengths[i] for i in indices)

    if not (out / 'interpreter.pt').exists():
        fit(config, out, {'interpreter': interpreter}, batches(1), loss_b, 'stage_b', lr=config.train.lr_interpreter)
        save_atomic(out / 'interpreter.pt', trainable_state({'interpreter': interpreter}))
    (out / 'report.json').write_text(json.dumps(report, indent=1) + '\n')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    parser.add_argument('--seed', type=int)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.seed is not None:
        config = replace(config, seed=args.seed)
    out = Path(config.run_dir) / Path(args.config).stem / f'seed{config.seed}'
    val = [e for level in ('D1', 'D2', 'D3') for e in read_split(config.data_dir, f'val_{level}')]
    print(json.dumps(train(config, read_split(config.data_dir, 'train'), val, out, selected_target(config))))


if __name__ == '__main__':
    main()
