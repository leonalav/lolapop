"""Evaluate pretrained / Q&A-fine-tuned checkpoints side by side.

    python scripts/qa_eval.py --run base=runs/ab/gla/best.pt --run masked=runs/qa/masked/best.pt --out runs/qa/eval.json

Per checkpoint (all at K=1, the depth the models were trained at):
  - answer CE on held-out TinyChat conversations (in-domain),
  - answer CE on held-out everyday-conversations (out-of-domain, adult assistant style),
  - story CE on the TinyStories validation split (forgetting of pretraining),
  - generation on held-out first questions: EOS-stop rate, mean reply length, distinct-reply rate,
  - multi-turn memory probes: does the reply contain a fact given earlier in the chat,
  - randomized recall probes (data/qa_recall/probes.jsonl): held-out values stated 0-6 turns
    earlier; greedy accuracy overall, by distractor-turn count and by slot,
  - fixed hand-written questions, sampled replies kept for reading.
"""
import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import EOS_TOKEN_ID, BinaryDataset, GPT2Tokenizer  # noqa: E402
from src.data.qa import QARowDataset, encode_prompt  # noqa: E402

QUESTIONS = [
    'What is your name?',
    'Do you have a pet?',
    'What color is the sky?',
    'Why do birds fly?',
    'What do you like to eat?',
    'Can you tell me a story about a cat?',
    'How many legs does a dog have?',
    'What should I do if I feel sad?',
    'Where do fish live?',
    'What is your favorite game?',
]
# (history, question, any-of keywords that a correct reply must contain)
MEMORY_PROBES = [
    ([('My name is Sam.', 'Nice to meet you, Sam!')], 'What is my name?', ['sam']),
    ([('I have a dog named Max.', 'Max is a nice name for a dog.')], "What is my dog's name?", ['max']),
    ([('My favorite color is green.', 'Green is a pretty color.')], 'What is my favorite color?', ['green']),
    ([('I live in Paris.', 'Paris is a beautiful city.')], 'Where do I live?', ['paris']),
    ([('I am seven years old.', 'Seven is a fun age!')], 'How old am I?', ['seven', '7']),
    ([('My sister is called Lily.', 'Lily is a lovely name.')], "What is my sister's name?", ['lily']),
    ([('I ate a red apple today.', 'Apples are tasty and healthy.')], 'What did I eat today?', ['apple']),
    ([('My cat is black.', 'Black cats are beautiful.')], 'What color is my cat?', ['black']),
]


def load(path, device):
    from src.training.finetune_qa import build_model
    from src.training.train import TrainConfig
    state = torch.load(path, map_location=device, weights_only=True)
    known = TrainConfig.__dataclass_fields__
    config = TrainConfig(**{k: v for k, v in state['config'].items() if k in known})
    model = build_model(config)
    model.load_state_dict(state['model'])
    return model.eval(), state


@torch.no_grad()
def ce(model, dataset, device, max_rows, batch=16):
    total, count = 0., 0
    for start in range(0, min(len(dataset), max_rows), batch):
        rows = [dataset[i] for i in range(start, min(len(dataset), max_rows, start + batch))]
        x = torch.stack([r[0] for r in rows]).to(device)
        y = torch.stack([r[1] for r in rows]).to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            hidden = model(x, K=1, return_hidden=True)['hidden']
        for i in range(len(x)):
            logits = model.lm_head(hidden[i]).float()
            total += F.cross_entropy(logits, y[i], ignore_index=-100, reduction='sum').item()
        count += int((y != -100).sum())
    return total / count


@torch.no_grad()
def reply(model, ids, device, generator, max_new=64, temperature=.7, top_k=40):
    """Sampled continuation until EOS; returns (new token ids, stopped_on_eos).

    The model is strictly causal, so right-padding to a fixed bucket length leaves
    position len-1 unchanged while keeping kernel shapes (and Triton autotuning) fixed.
    """
    ids = list(ids)
    out = []
    for _ in range(max_new):
        bucket = -(-len(ids) // 128) * 128
        x = torch.full((1, bucket), EOS_TOKEN_ID, dtype=torch.long, device=device)
        x[0, :len(ids)] = torch.tensor(ids, device=device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            hidden = model(x, K=1, return_hidden=True)['hidden'][:, len(ids) - 1]
        logits = model.lm_head(hidden).float()[0]
        if temperature == 0:
            token = int(logits.argmax())
        else:
            top = torch.topk(logits / temperature, top_k)
            token = int(top.indices[torch.multinomial(torch.softmax(top.values, -1), 1, generator=generator)])
        if token == EOS_TOKEN_ID:
            return out, True
        out.append(token)
        ids.append(token)
    return out, False


def evaluate(name, path, args, tokenizer, device):
    model, state = load(path, device)
    result = {'checkpoint': str(path), 'step': state.get('step')}
    result['tinychat_answer_ce'] = ce(model, QARowDataset(args.tinychat, 'validation'), device, args.rows)
    result['everyday_answer_ce'] = ce(model, QARowDataset(args.everyday, 'validation'), device, args.rows)
    stories = json.loads((args.stories / 'manifest.json').read_text())
    result['story_ce'] = ce(model, BinaryDataset(args.stories / stories['splits']['validation']['bin'], 512),
                            device, args.rows)

    generator = torch.Generator(device=device).manual_seed(0)
    held_out = [json.loads(line)['turns'][0][0] for line in (args.tinychat / 'validation.jsonl').open()][:args.gen]
    replies = [reply(model, encode_prompt(tokenizer, q), device, generator) for q in held_out]
    texts = [tokenizer.decode(r).strip() for r, _ in replies]
    result['heldout_eos_rate'] = sum(stopped for _, stopped in replies) / len(replies)
    result['heldout_mean_reply_tokens'] = sum(len(r) for r, _ in replies) / len(replies)
    result['heldout_distinct_reply_rate'] = len(set(texts)) / len(texts)
    result['heldout_samples'] = [{'q': q, 'a': a} for q, a in list(zip(held_out, texts))[:8]]

    hits, memory = 0, []
    for history, question, keys in MEMORY_PROBES:
        # Greedy so the probe measures the model's best guess, not sampling luck.
        r, _ = reply(model, encode_prompt(tokenizer, question, history), device, generator, temperature=0)
        text = tokenizer.decode(r).strip()
        hit = any(k in text.lower() for k in keys)
        hits += hit
        memory.append({'history': history, 'q': question, 'a': text, 'hit': hit})
    result['memory_hit_rate'] = hits / len(MEMORY_PROBES)
    if args.recall_probes.exists():
        result['recall_answer_ce'] = ce(model, QARowDataset(args.recall_probes.parent, 'validation'), device, args.rows)
        by_fill, by_slot, examples = {}, {}, []
        for line in args.recall_probes.open(encoding='utf-8'):
            p = json.loads(line)
            r, _ = reply(model, encode_prompt(tokenizer, p['question'], p['history']), device, generator,
                         max_new=24, temperature=0)
            text = tokenizer.decode(r).strip()
            hit = any(a.lower() in text.lower() for a in p['accepted'])
            by_fill.setdefault(p['fillers'], []).append(hit)
            by_slot.setdefault(p['slot'], []).append(hit)
            if len(examples) < 6 and p['fillers'] >= 2:
                examples.append({'q': p['question'], 'expected': p['accepted'][0], 'a': text, 'hit': hit})
        everything = [h for hits in by_fill.values() for h in hits]
        result['recall_accuracy'] = sum(everything) / len(everything)
        result['recall_by_fillers'] = {k: sum(v) / len(v) for k, v in sorted(by_fill.items())}
        result['recall_by_slot'] = {k: sum(v) / len(v) for k, v in sorted(by_slot.items())}
        result['recall_examples'] = examples
    result['memory_probes'] = memory
    result['fixed_questions'] = [{'q': q, 'a': tokenizer.decode(reply(model, encode_prompt(tokenizer, q), device,
                                                                      generator)[0]).strip()} for q in QUESTIONS]
    del model
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', action='append', required=True, help='name=path/to/checkpoint.pt')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--tinychat', type=Path, default=ROOT / 'data/qa_tinychat')
    parser.add_argument('--everyday', type=Path, default=ROOT / 'data/qa_everyday')
    parser.add_argument('--stories', type=Path, default=ROOT / 'data/tinystories_ab')
    parser.add_argument('--recall-probes', type=Path, default=ROOT / 'data/qa_recall/probes.jsonl')
    parser.add_argument('--rows', type=int, default=400, help='max packed rows per CE set')
    parser.add_argument('--gen', type=int, default=100, help='held-out first questions to generate for')
    args = parser.parse_args()
    tokenizer, device = GPT2Tokenizer(), 'cuda'
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    for item in args.run:
        name, path = item.split('=', 1)
        results[name] = evaluate(name, Path(path), args, tokenizer, device)
        r = results[name]
        print(f"[{name}] tinychat {r['tinychat_answer_ce']:.3f} everyday {r['everyday_answer_ce']:.3f} "
              f"story {r['story_ce']:.3f} eos {r['heldout_eos_rate']:.2f} memory {r['memory_hit_rate']:.2f} "
              f"recall {r.get('recall_accuracy', float('nan')):.3f}", flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))
    cols = ('tinychat_answer_ce', 'everyday_answer_ce', 'story_ce', 'heldout_eos_rate',
            'heldout_mean_reply_tokens', 'heldout_distinct_reply_rate', 'memory_hit_rate',
            'recall_answer_ce', 'recall_accuracy')
    print('\n| run | ' + ' | '.join(cols) + ' |\n|' + '---|' * (len(cols) + 1))
    for name, r in results.items():
        print(f'| {name} | ' + ' | '.join(f"{r.get(c, float('nan')):.3f}" for c in cols) + ' |')
    print('\nrecall accuracy by distractor turns between fact and question:')
    for name, r in results.items():
        if 'recall_by_fillers' in r:
            print(f'  {name:14s} ' + ' '.join(f'{k}:{v:.2f}' for k, v in r['recall_by_fillers'].items()))


if __name__ == '__main__':
    main()
