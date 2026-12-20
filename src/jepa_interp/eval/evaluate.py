"""Evaluate a finished run on one or more splits.

    python -m jepa_interp.eval.evaluate --run runs/a1_cot/seed0 --split test_D3 [val_D1 ...] [--k 1 8]

Writes results_<split>[_k<k>].jsonl and summary_<split>[_k<k>].json into the run; existing summaries are kept.
gen_tokens counts decode steps: every generated token including the end-of-text token, for every arm.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from ..config import load_config
from ..data.build import read_split
from ..data.format import direct_prompt
from ..models.backbone import load_backbone
from .flops import inference_flops
from .metrics import exact_match

BATCH = 64


def decode(tokenizer, generated) -> tuple[list[str], list[int]]:
    """Text and decode steps of each row, up to and including its first end-of-text token."""
    texts, counts = [], []
    for row in generated.tolist():
        end = row.index(tokenizer.eos_token_id) if tokenizer.eos_token_id in row else None
        texts.append(tokenizer.decode(row if end is None else row[:end]))
        counts.append(len(row) if end is None else end + 1)
    return texts, counts


def write(run: Path, name: str, rows: list[dict], extra: dict) -> dict:
    mean = lambda key: sum(r[key] for r in rows) / len(rows)
    summary = {'n': len(rows), 'em': 100 * mean('correct'), 'mean_gen_tokens': mean('gen_tokens'),
               'mean_flops': mean('flops'), **extra}
    (run / f'results_{name}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (run / f'summary_{name}.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(run, name, json.dumps(summary), flush=True)
    return summary


class TextArm:
    """A0, A0+ and A1: the prompt goes in, greedy text comes out."""

    def __init__(self, run: Path, config):
        from peft import PeftModel
        base, self.tokenizer = load_backbone(config)
        self.n_params = base.num_parameters()
        self.model = PeftModel.from_pretrained(base, run / 'adapter').eval()
        self.arm, self.config = config.arm, config

    @torch.no_grad()
    def evaluate(self, examples, max_new: int | None = None) -> tuple[list[dict], dict]:
        max_new = max_new or (self.config.max_new_cot if self.arm == 'cot' else self.config.max_new_short)
        prompts = [direct_prompt(e) for e in examples]
        lengths = [len(i) for i in self.tokenizer(prompts, add_special_tokens=False)['input_ids']]
        order = sorted(range(len(examples)), key=lambda i: (examples[i].steps, lengths[i]))     # similar output lengths
        rows, start = [None] * len(examples), time.perf_counter()
        for begin in range(0, len(order), BATCH):
            part = order[begin:begin + BATCH]
            enc = self.tokenizer([prompts[i] for i in part], return_tensors='pt', padding=True, padding_side='left',
                                 add_special_tokens=False).to('cuda')
            with torch.autocast('cuda', torch.bfloat16):
                out = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                          eos_token_id=self.tokenizer.eos_token_id,
                                          pad_token_id=self.tokenizer.pad_token_id)
            for i, text, count in zip(part, *decode(self.tokenizer, out[:, enc['input_ids'].shape[1]:])):
                rows[i] = {'id': examples[i].id, 'pred_text': text, 'correct': exact_match(text, examples[i].answer),
                           'gen_tokens': count,
                           'flops': inference_flops(self.arm, self.n_params, lengths[i], count)}
        return rows, {'wall_s': time.perf_counter() - start, 'max_new_tokens': max_new,
                      'hit_token_limit': sum(r['gen_tokens'] >= max_new for r in rows) / len(rows)}


class LatentArm:
    """A2 and A3: program -> features -> k silent iterations -> interpreter. Only the answer is decoded."""

    def __init__(self, run: Path, config):
        import yaml
        from ..models.backbone import feature_layers, text_config
        from ..models.interpreter import Interpreter
        from ..models.predictor import LatentModel
        from ..models.target import TargetEncoder
        from ..train.common import load_trainable
        from ..train.latent import Encoder
        frozen, self.tokenizer = load_backbone(config)
        target, c = yaml.safe_load((run / 'target.yaml').read_text()), text_config(frozen)
        layer = feature_layers(config, frozen)[0]
        self.encoder = Encoder(frozen, self.tokenizer, layer)
        self.targets = TargetEncoder(frozen, self.tokenizer, target['layer'], target['mode'], config.m_slots)
        self.latent = LatentModel(c.hidden_size, config.d_pred, self.targets.m).cuda().eval()
        load_trainable({'latent': self.latent}, torch.load(run / 'predictor.pt', weights_only=True))
        model = load_backbone(config)[0]
        self.interpreter = Interpreter(model, self.tokenizer, c.hidden_size, config.lora_r, config.lora_alpha)
        load_trainable({'interpreter': self.interpreter}, torch.load(run / 'interpreter.pt', weights_only=True))
        self.interpreter.eval()
        self.config, self.n_params, self.l_x_frac = config, frozen.num_parameters(), layer / c.num_hidden_layers
        self.pred_params = sum(p.numel() for p in self.latent.parameters())

    @torch.no_grad()
    def evaluate(self, examples, k: int) -> tuple[list[dict], dict]:
        from .diagnostics import latent_nn_em, round_trip_cos
        tokens = self.encoder.tokens(examples)
        order = sorted(range(len(examples)), key=lambda i: len(tokens[i][0]))
        rows, states, start = [None] * len(examples), [], time.perf_counter()
        for begin in range(0, len(order), BATCH):
            part = order[begin:begin + BATCH]
            with torch.autocast('cuda', torch.bfloat16):
                S = self.latent(*self.encoder([tokens[i] for i in part]), k)
            ones = torch.ones(S.shape[:2], device=S.device)          # the answer's length is not given away
            out = self.interpreter.generate_ids(S.float(), ones, self.config.max_new_short)
            states.append(S.float())
            for i, text, count in zip(part, *decode(self.tokenizer, out)):
                prompt = sum(map(len, tokens[i]))
                rows[i] = {'id': examples[i].id, 'pred_text': text, 'correct': exact_match(text, examples[i].answer),
                           'gen_tokens': count,
                           'flops': inference_flops('latent', self.n_params, prompt, count, l_x_frac=self.l_x_frac,
                                                    pred_params=self.pred_params, k=k, m=S.shape[1])}
        wall = time.perf_counter() - start
        S_hat = torch.cat(states)
        ones = torch.ones(S_hat.shape[:2], device=S_hat.device)
        nearest = latent_nn_em(S_hat, ones, sorted({e.answer_str for e in examples}), self.targets)
        cos = round_trip_cos(S_hat, ones, [rows[i]['pred_text'] for i in order], self.targets).tolist()
        for i, pick, c in zip(order, nearest, cos):
            rows[i] |= {'latent_nn': pick, 'latent_correct': pick == examples[i].answer_str, 'round_trip_cos': c}
        mean = lambda key: sum(r[key] for r in rows) / len(rows)
        return rows, {'wall_s': wall, 'k': k, 'latent_nn_em': 100 * mean('latent_correct'),
                      'round_trip_cos_mean': mean('round_trip_cos')}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--split', nargs='+', required=True)
    parser.add_argument('--k', type=int, nargs='+')
    parser.add_argument('--max-new', type=int, help='override the token limit; adds _max<N> to the file names')
    parser.add_argument('--limit', type=int, help='first N examples, for debugging; adds _first<N>')
    args = parser.parse_args(argv)
    config = load_config(str(args.run / 'config.yaml'))
    suffix = (f'_max{args.max_new}' if args.max_new else '') + (f'_first{args.limit}' if args.limit else '')
    latent, arm = config.arm == 'latent', None
    for split in args.split:
        for k in (args.k or [1, 2, 4, 8, 16]) if latent else [None]:
            name = split + suffix + (f'_k{k}' if latent else '')
            if (args.run / f'summary_{name}.json').exists():
                print(f'{name} is done')
                continue
            arm = arm or (LatentArm if latent else TextArm)(args.run, config)
            write(args.run, name, *arm.evaluate(read_split(config.data_dir, split)[:args.limit], k if latent else args.max_new))


if __name__ == '__main__':
    main()
