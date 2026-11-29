"""Direct checkpoint 900 GPU training-path vs CPU scan CE, and FLA CE gate."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from src.training.assessment import compare_backends, document_examples


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path('src/models/lolapop_checkpoints/model_900.pt'))
    parser.add_argument('--data', type=Path, default=Path('data/tinystories/validation.jsonl'))
    parser.add_argument('--stories', type=int, default=500)
    parser.add_argument('--max-tokens', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--num-heads', type=int, default=8)
    parser.add_argument('--if-k', type=float, default=None)
    parser.add_argument('--output', type=Path, default=Path('reports/gpu_cpu_parity.json'))
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    examples = document_examples(args.data, args.stories, args.max_tokens) if torch.cuda.is_available() else []
    if torch.cuda.is_available() and len(examples) < args.stories:
        parser.error('validation data has fewer stories than requested')
    result = compare_backends(args.checkpoint, examples, args.output, num_heads=args.num_heads,
                              if_k=args.if_k, batch_size=args.batch_size)
    if examples:
        result['data'] = str(args.data.resolve())
        result['data_sha256'] = hashlib.sha256(args.data.read_bytes()).hexdigest()
        result['max_tokens'] = args.max_tokens
        args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
