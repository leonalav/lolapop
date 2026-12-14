"""Training acceptance and GPU parity measured in token-weighted CE.

These are evaluation tools, not new inference features. CPU generation delegates
to the accepted inference engine. GPU evaluation uses the model training forward
in eval mode with its regular CUDA projections, plus the explicitly chosen GLA.
"""
from contextlib import nullcontext
import copy
import hashlib
import json
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F

if __package__ == 'training':
    from inference.checkpoints import load_checkpoint
    from inference.engine import InferenceEngine
    from inference.evaluation import Example, evaluate, tokenizer
    from models.training_gla import backend_environment, configure_gla_backend, configure_fp32_cuda
else:
    from ..inference.checkpoints import load_checkpoint
    from ..inference.engine import InferenceEngine
    from ..inference.evaluation import Example, evaluate, tokenizer
    from ..models.training_gla import backend_environment, configure_gla_backend, configure_fp32_cuda


def document_examples(path, limit=500, max_tokens=512):
    """Append genuine EOS before capping a story; truncation never invents EOS."""
    if limit < 1 or max_tokens < 2:
        raise ValueError('Positive story count and at least two tokens are required')
    encoding, examples = tokenizer(), []
    with Path(path).open(encoding='utf-8-sig') as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if 'input_ids' in row:
                ids = list(row['input_ids'])
                if not ids or ids[-1] != 50256:
                    ids.append(50256)
            else:
                ids = encoding.encode_ordinary(row['text']) + [50256]
            ids = torch.tensor(ids[:max_tokens], dtype=torch.long)
            if len(ids) >= 2:
                examples.append(Example(ids, torch.ones_like(ids, dtype=torch.bool)))
            if len(examples) == limit:
                break
    if not examples:
        raise ValueError('No documents with next-token targets found')
    return examples


@torch.inference_mode()
def model_ce(model, examples, K=4, head_chunk_size=128, batch_size=4):
    """Score the actual model path, including real EOS, without B*T*V logits."""
    if head_chunk_size < 1 or batch_size < 1:
        raise ValueError('head_chunk_size and batch_size must be positive')
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    total_loss, total_tokens = 0., 0
    started = time.perf_counter()
    try:
        for start in range(0, len(examples), batch_size):
            group = examples[start:start+batch_size]
            length = max(len(e.ids) - 1 for e in group)
            inputs = torch.full((len(group), length), 50256 if model.vocab_size > 50256 else 0, dtype=torch.long)
            labels = torch.full_like(inputs, -100)
            for i, example in enumerate(group):
                n = len(example.ids) - 1
                inputs[i, :n] = example.ids[:-1]
                labels[i, :n] = torch.where(example.valid[1:], example.ids[1:], -100)
            hidden = model(inputs.to(device), K=K, return_hidden=True)['hidden']
            targets = labels.flatten().to(device)
            keep = targets != -100
            hidden, targets = hidden.reshape(-1, hidden.shape[-1])[keep], targets[keep]
            for offset in range(0, len(targets), head_chunk_size):
                end = offset + head_chunk_size
                logits = F.linear(hidden[offset:end], model.embeddings.weight).float()
                total_loss += float(F.cross_entropy(logits, targets[offset:end], reduction='sum'))
            total_tokens += len(targets)
    finally:
        model.train(was_training)
    if not total_tokens:
        raise ValueError('No real targets to score')
    elapsed = time.perf_counter() - started
    ce = total_loss / total_tokens
    return dict(K=K, tokens=total_tokens, cross_entropy=ce, perplexity=math.exp(ce) if ce < 709 else None,
                elapsed_seconds=elapsed, tokens_per_second=total_tokens / elapsed)


def write_result(result, path):
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return result


def compare_backends(checkpoint_path, examples, output_path=None, Ks=(1, 4),
                     num_heads=8, if_k=None, batch_size=4):
    """Report unavailable without CUDA; never pass an unexecuted GPU check."""
    result = dict(environment=backend_environment(), passed=False)
    if not torch.cuda.is_available():
        return write_result(dict(result, status='unavailable', reason='CUDA is unavailable; GPU/CPU CE was not measured'), output_path)
    if not examples:
        raise ValueError('Backend comparison requires fixed validation documents')
    cpu_model, settings = load_checkpoint(checkpoint_path, num_heads=num_heads, if_k=if_k)
    # Disable TF32 rounding for a useful fp32 comparison around hard IF boundaries.
    configure_fp32_cuda()
    result['environment'] = backend_environment()
    digest = hashlib.sha256()
    for example in examples:
        digest.update(len(example.ids).to_bytes(8, 'little'))
        digest.update(example.ids.numpy().astype('<i8').tobytes())
        digest.update(example.valid.numpy().tobytes())
    result['evaluation_tokens_and_masks_sha256'] = digest.hexdigest()
    gpu_model = copy.deepcopy(cpu_model).cuda()
    result.update(status='measured', model=settings, stories=len(examples), checks=[])
    try:
        for K in Ks:
            cpu = evaluate(InferenceEngine(cpu_model, K=K), examples)
            cpu_ce = cpu['real']['cross_entropy']
            configure_gla_backend(gpu_model, 'reference')
            reference = model_ce(gpu_model, examples, K=K, batch_size=batch_size)
            # Check plain CUDA training projection/recurrent path independently
            # before adding the chunk kernel, as requested for checkpoint 900.
            plain_delta = abs(reference['cross_entropy'] - cpu_ce)
            configure_gla_backend(gpu_model, 'fla')
            chunk = model_ce(gpu_model, examples, K=K, batch_size=batch_size)
            chunk_delta = abs(chunk['cross_entropy'] - cpu_ce)
            result['checks'].append(dict(K=K, cpu_scan=cpu, gpu_reference=reference, gpu_chunk=chunk,
                gpu_cpu_ce_delta=plain_delta, gpu_cpu_tolerance=.05,
                chunk_cpu_ce_delta=chunk_delta, chunk_cpu_tolerance=.02,
                passed=plain_delta <= .05 and chunk_delta <= .02))
            write_result(result, output_path)
        result['passed'] = all(check['passed'] for check in result['checks'])
    except (RuntimeError, ImportError) as exc:
        result.update(status='error', reason=str(exc), passed=False)
        write_result(result, output_path)
        raise
    return write_result(result, output_path)


def acceptance_gates(sweep, stories, eos_finished, eos_total):
    """Select depth on validation, and report measured generalization evidence."""
    by_K = {entry['K']: entry for entry in sweep}
    if 1 not in by_K or 4 not in by_K:
        raise ValueError('Acceptance requires K=1 and K=4 validation measurements')
    best = min(sweep, key=lambda entry: (entry['validation_ce'], entry['K']))
    gap = best['validation_ce'] - best['train_ce']
    gates = dict(heldout_sample=stories >= 500, train_validation_gap=abs(gap) < .3,
                 eos_completion=eos_total > 0 and eos_finished == eos_total)
    return dict(passed=all(gates.values()), gates=gates, selected_K=best['K'], gap_nats=gap,
                drop_to_shallow=by_K[4]['validation_ce'] >= by_K[1]['validation_ce'],
                eos_finished=eos_finished, eos_prompts=eos_total,
                limitation='EOS gate covers these prompts and generation limit only; not all possible continuations.')


def eos_probe(model, examples, K, prompts=8, max_new_tokens=256):
    """Exercise the accepted CPU engine; no new GPU generation implementation."""
    engine = InferenceEngine(model.cpu().float(), K=K)
    records = []
    for example in examples[:prompts]:
        prompt = example.ids[:min(12, max(1, len(example.ids)-1))][None]
        generated = engine.generate(prompt, max_new_tokens=max_new_tokens, temperature=0,
                                    eos_token_id=50256)[0]
        continuation = generated[len(prompt[0]):]
        records.append(dict(prompt_ids=prompt[0].tolist(), new_tokens=len(continuation),
                            ended_with_eos=bool(len(continuation) and continuation[-1] == 50256),
                            token_ids=continuation.tolist()))
    return dict(finished=sum(row['ended_with_eos'] for row in records), total=len(records),
                max_new_tokens=max_new_tokens, greedy=True, records=records)
