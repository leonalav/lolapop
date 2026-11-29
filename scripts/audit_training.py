"""At-scale checkpoint/depth audit and explicit generalization/EOS gates."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from src.inference.checkpoints import load_checkpoint
from src.models.training_gla import backend_environment, configure_gla_backend, configure_fp32_cuda
from src.training.assessment import acceptance_gates, document_examples, eos_probe, model_ce, write_result
from src.training.train import load_manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=Path('data/tinystories/manifest.json'))
    parser.add_argument('--stories', type=int, default=500)
    parser.add_argument('--max-tokens', type=int, default=512)
    parser.add_argument('--K', type=int, nargs='+', default=[1, 2, 3, 4])
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--eos-prompts', type=int, default=8)
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--smoke', action='store_true', help='Permit a small tool smoke test; acceptance will not pass')
    parser.add_argument('--output', type=Path, default=Path('reports/retraining_audit.json'))
    args = parser.parse_args(argv)
    if not {1, 4}.issubset(args.K) or any(K < 1 for K in args.K):
        parser.error('K sweep must include 1 and 4 and contain positive tick counts')
    if not args.smoke and (args.stories < 500 or args.max_tokens < 512):
        parser.error('A real audit requires at least 500 held-out stories with a 512-token cap')
    if args.eos_prompts < 1 or args.max_new_tokens < 1:
        parser.error('EOS probe needs positive prompt and generation counts')
    torch.set_num_threads(args.threads)
    configure_fp32_cuda()
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable; choose --device cpu explicitly for a slower CPU audit')
    manifest = load_manifest(args.manifest)
    for name in ('validation', 'train_probe'):
        if not manifest['splits'][name].get('jsonl_sha256'):
            parser.error('Audit requires checksummed JSONL sources; prepare the corpus with the current data pipeline')
    validation = document_examples(args.manifest.parent / manifest['splits']['validation']['jsonl'], args.stories, args.max_tokens)
    train = document_examples(args.manifest.parent / manifest['splits']['train_probe']['jsonl'], args.stories, args.max_tokens)
    if not args.smoke and (len(validation) < args.stories or len(train) < args.stories):
        parser.error('Both validation and candidate training samples must meet the requested story count')
    model, settings = load_checkpoint(args.checkpoint)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    config = saved.get('config', {})
    if config.get('data_hash') != manifest['data_hash']:
        parser.error('Checkpoint training-data hash does not match this manifest; this is not a provenance-verified new run')
    model = model.to(args.device)
    configure_gla_backend(model, 'fla' if args.device == 'cuda' else 'reference')
    result = dict(environment=backend_environment(), model=settings, data_hash=manifest['data_hash'],
                  stories=len(validation), train_probe_stories=len(train), max_tokens=args.max_tokens,
                  smoke=args.smoke, sweep=[], passed=False)
    for K in args.K:
        probe, heldout = model_ce(model, train, K=K, batch_size=args.batch_size), model_ce(model, validation, K=K, batch_size=args.batch_size)
        result['sweep'].append(dict(K=K, train_ce=probe['cross_entropy'], validation_ce=heldout['cross_entropy'],
                                     train=probe, validation=heldout))
        write_result(result, args.output)
        print(f'K={K}: train CE {probe["cross_entropy"]:.4f}, validation CE {heldout["cross_entropy"]:.4f}', flush=True)
    selected = min(result['sweep'], key=lambda row: (row['validation_ce'], row['K']))['K']
    result['eos'] = eos_probe(model, validation, K=selected, prompts=args.eos_prompts, max_new_tokens=args.max_new_tokens)
    result['acceptance'] = acceptance_gates(result['sweep'], len(validation), result['eos']['finished'], result['eos']['total'])
    result['passed'] = result['acceptance']['passed'] and not args.smoke
    write_result(result, args.output)
    print(json.dumps(result['acceptance'], indent=2))
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
