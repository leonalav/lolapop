"""Bounded-logit teacher-forced evaluation and reproducible correctness checks."""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from .engine import InferenceEngine


@dataclass
class Example:
    ids: torch.Tensor
    valid: torch.Tensor


def tokenizer():
    import tiktoken
    return tiktoken.get_encoding('gpt2')


def load_examples(path, max_tokens=None, pad_id=None):
    """Read JSONL text/token rows, a text file, or .pt IDs with lengths/mask.

    Explicit masks preserve a real EOS target while excluding padded copies.
    pad_id instead reproduces ignore_index (it excludes *all* matching IDs).
    """
    path = Path(path)
    encoding = None
    if path.suffix == '.pt':
        obj = torch.load(path, map_location='cpu', weights_only=True)
        if torch.is_tensor(obj):
            rows = [{'input_ids': r} for r in (obj if obj.ndim == 2 else obj[None])]
        else:
            ids = obj['input_ids']
            rows = []
            for i, row in enumerate(ids):
                item = {'input_ids': row}
                if 'attention_mask' in obj:
                    item['attention_mask'] = obj['attention_mask'][i]
                elif 'lengths' in obj:
                    item['attention_mask'] = torch.arange(len(row)) < obj['lengths'][i]
                rows.append(item)
    elif path.suffix in ('.jsonl', '.json'):
        with path.open(encoding='utf-8') as f:
            rows = json.load(f) if path.suffix == '.json' else [json.loads(line) for line in f if line.strip()]
    else:
        rows = [{'text': path.read_text(encoding='utf-8')}]
    examples = []
    for row in rows:
        if isinstance(row, str):
            row = {'text': row}
        if 'input_ids' in row:
            ids = torch.as_tensor(row['input_ids'], dtype=torch.long)
        else:
            encoding = encoding or tokenizer()
            ids = torch.tensor(encoding.encode(row['text']), dtype=torch.long)
        valid = torch.as_tensor(row.get('attention_mask', torch.ones_like(ids)), dtype=torch.bool)
        if ids.ndim != 1 or valid.shape != ids.shape:
            raise ValueError('Each example must contain 1D IDs and a matching mask')
        if pad_id is not None:
            valid = valid & (ids != pad_id)
        if max_tokens is not None:
            ids, valid = ids[:max_tokens], valid[:max_tokens]
        if len(ids) >= 2:
            examples.append(Example(ids, valid))
    if not examples:
        raise ValueError('Evaluation needs at least one example containing two tokens')
    return examples


@torch.inference_mode()
def evaluate(engine, examples, objective='next', head_chunk_size=16):
    if objective not in ('next', 'identity'):
        raise ValueError('objective must be next or identity')
    if head_chunk_size < 1:
        raise ValueError('head_chunk_size must be positive')
    sums = {'real': 0., 'padding': 0.}
    counts = {'real': 0, 'padding': 0}
    tick_sum, processed = 0, 0
    per_example = []
    start_time = time.perf_counter()
    for example in examples:
        ids, valid = example.ids, example.valid
        if objective == 'next':
            inputs, targets, mask = ids[:-1], ids[1:], valid[1:]
        else:
            inputs, targets, mask = ids, ids, valid
        state = engine.new_state(1)
        example_sum, example_count = 0., 0
        # Vocabulary tensors are at most [1, head_chunk_size, V]. Never B*T*V.
        for start in range(0, len(inputs), engine.chunk_size):
            chunk = inputs[start:start+engine.chunk_size][None]
            if engine.halt == 'none':
                hidden = engine._chunk_hidden(chunk, state)
                pieces = ((offset, engine._head(hidden[:, offset:offset+head_chunk_size])[0],
                           engine.K * min(head_chunk_size, chunk.shape[1]-offset))
                          for offset in range(0, chunk.shape[1], head_chunk_size))
            else:
                def halted_pieces():
                    for offset, token in enumerate(chunk.unbind(1)):
                        out = engine.step(token, state)
                        yield offset, out.logits, int(out.ticks.sum())
                pieces = halted_pieces()
            for offset, logits, ticks in pieces:
                pos = start + offset
                loss = F.cross_entropy(logits, targets[pos:pos+len(logits)], reduction='none')
                selected = mask[pos:pos+len(logits)]
                for name, keep in [('real', selected), ('padding', ~selected)]:
                    sums[name] += float(loss[keep].double().sum())
                    counts[name] += int(keep.sum())
                example_sum += float(loss[selected].double().sum())
                example_count += int(selected.sum())
                tick_sum += ticks
                processed += len(logits)
        if example_count:
            per_example.append(example_sum / example_count)
    if counts['real'] == 0:
        raise ValueError('Evaluation contains no real targets after shifting and masking')
    elapsed = time.perf_counter() - start_time
    def metrics(total, count):
        ce = total / count if count else None
        return dict(tokens=count, cross_entropy=ce,
                    perplexity=math.exp(ce) if ce is not None and ce < 709 else None)
    return dict(objective=objective, K=engine.K, halt=engine.halt,
                halt_threshold=engine.halt_threshold if engine.halt != 'none' else None,
                real=metrics(sums['real'], counts['real']), padding=metrics(sums['padding'], counts['padding']),
                all=metrics(sum(sums.values()), sum(counts.values())),
                example_cross_entropies=per_example, mean_ticks=tick_sum / processed,
                work_tokens=processed, work_metrics_include_padding=True,
                elapsed_seconds=elapsed, tokens_per_second=processed / elapsed,
                state_bytes=engine.new_state(1).nbytes)


def overlap(train_examples, heldout_examples):
    def signatures(examples):
        return {hashlib.sha256(e.ids[e.valid].numpy().tobytes()).hexdigest() for e in examples}
    return dict(train_unique=len(signatures(train_examples)), heldout_unique=len(signatures(heldout_examples)),
                exact_token_overlap=len(signatures(train_examples) & signatures(heldout_examples)),
                limitation='Exact matching of supplied, possibly truncated records only; not a complete contamination audit.')


@torch.inference_mode()
def verify(model, sequence_length=17, decode_tokens=4, chunk_size=5):
    """Independent full-sequence reference vs engine, on the loaded weights."""
    generator = torch.Generator().manual_seed(2026)
    ids = torch.randint(0, min(model.vocab_size, 50257), (2, sequence_length), generator=generator)
    records = []
    for K in (1, 4):
        engine = InferenceEngine(model, K=K, chunk_size=chunk_size)
        expected = model(ids, K=K)['logits']
        split = min(7, sequence_length-1)
        out = engine.prefill(ids[:, :split])
        before = out.state.nbytes
        pieces = [out.logits]
        for token in ids[:, split:].unbind(1):
            out = engine.step(token, out.state)
            pieces.append(out.logits)
        actual = torch.stack(pieces, 1)
        error = float((actual - expected[:, split-1:]).abs().max())
        torch.testing.assert_close(actual, expected[:, split-1:], atol=1e-4, rtol=1e-5)
        assert out.state.nbytes == before
        assert all(s.dtype == torch.float32 for s in out.state.matrices())
        changed = ids.clone()
        changed[:, split:] = (changed[:, split:] + 11) % model.vocab_size
        future = model(changed, K=K)['logits']
        causal_error = float((future[:, :split] - expected[:, :split]).abs().max())
        assert causal_error <= 1e-5
        batch = engine.generate(ids[:, :split], max_new_tokens=decode_tokens, temperature=0)
        assert torch.equal(batch, engine.generate(ids[:, :split], max_new_tokens=decode_tokens, temperature=0))
        assert all(torch.equal(batch[i:i+1], engine.generate(ids[i:i+1, :split],
                   max_new_tokens=decode_tokens, temperature=0)) for i in range(2))
        records.append(dict(K=K, max_logit_error=error, causality_error=causal_error,
                            greedy_repeat_and_batch_equal=True, constant_state_bytes=before))
    return records
