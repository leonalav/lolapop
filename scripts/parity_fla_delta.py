"""Gates G1 (FLA vs reference scan) and G2 (bf16 autocast vs fp32), plan §5.

    python scripts/parity_fla_delta.py --checkpoint checkpoints/converted_init.pt \
        --manifest data/fineweb_edu_1p2b/manifest.json --output reports/eq/parity.json

Full-model CE on 200 held-out sequences at n_solve in {0, 4, 8} (= 1, 5, 9 iterations).
G1: fp32, TF32 off; |CE(FLA chunk) - CE(Python reference scan)| <= 0.02 nats.
G2: FLA; |CE(bf16 autocast) - CE(fp32)| <= 0.02 nats, spikes off, for the eager modules and for
    the training path (compiled fused blocks + CUDA-graphed iterations, src/models/fused.py).
No CUDA -> status 'unavailable' and exit code 2; an unexecuted gate never passes.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference.checkpoints import load_checkpoint  # noqa: E402
from src.training.assessment import ce_by_iterations  # noqa: E402
from src.training.distill import fixed_windows  # noqa: E402

TOLERANCE = 0.02


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('reports/eq/parity.json'))
    parser.add_argument('--sequences', type=int, default=200)
    parser.add_argument('--seq-len', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=50)
    parser.add_argument('--n-solve', type=int, nargs='+', default=[0, 4, 8])
    args = parser.parse_args(argv)
    result = {'checkpoint': str(args.checkpoint), 'sequences': args.sequences, 'seq_len': args.seq_len,
              'tolerance_nats': TOLERANCE, 'passed': False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        result.update(status='unavailable', reason='CUDA unavailable; G1/G2 not measured')
        args.output.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result))
        sys.exit(2)
    import fla
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, _ = load_checkpoint(args.checkpoint, device='cuda')
    model.spike_schedule([])
    batches = fixed_windows(args.manifest, 'validation', args.seq_len, args.sequences, args.batch_size)
    iterations = [n + 1 for n in args.n_solve]
    result.update(status='measured', fla_version=fla.__version__, torch=torch.__version__,
                  device=torch.cuda.get_device_name(), checks={})
    timings = {}
    measured = {}
    for name, backend, precision, fused in (('reference_fp32', 'reference', 'fp32', False),
                                            ('fla_fp32', 'fla', 'fp32', False), ('fla_bf16', 'fla', 'bf16', False),
                                            ('fused_bf16', 'fla', 'bf16', True)):
        model.set_backend(backend)
        model.set_fused(fused)
        model.set_cuda_graphs(fused)
        started = time.perf_counter()
        measured[name] = ce_by_iterations(model, batches, iterations, 'cuda', precision)
        timings[name] = time.perf_counter() - started
    for n, iters in zip(args.n_solve, iterations):
        ref, fla_32, fla_16, fused_16 = (measured[k][iters]['ce']
                                         for k in ('reference_fp32', 'fla_fp32', 'fla_bf16', 'fused_bf16'))
        result['checks'][f'n_solve={n}'] = {
            'iterations': iters, 'tokens': measured['fla_fp32'][iters]['tokens'],
            'ce_reference_fp32': ref, 'ce_fla_fp32': fla_32, 'ce_fla_bf16': fla_16, 'ce_fused_bf16': fused_16,
            'G1_delta': abs(fla_32 - ref), 'G2_delta': max(abs(fla_16 - fla_32), abs(fused_16 - fla_32)),
            'G2_delta_eager': abs(fla_16 - fla_32), 'G2_delta_fused': abs(fused_16 - fla_32)}
    checks = result['checks'].values()
    result['G1'] = {'max_delta': max(c['G1_delta'] for c in checks)}
    result['G1']['passed'] = result['G1']['max_delta'] <= TOLERANCE
    result['G2'] = {'max_delta': max(c['G2_delta'] for c in checks)}
    result['G2']['passed'] = result['G2']['max_delta'] <= TOLERANCE
    result['passed'] = result['G1']['passed'] and result['G2']['passed']
    result['seconds'] = timings
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    if not result['G1']['passed']:
        sys.exit(1)  # G1 failure stops the pipeline; G2 failure is handled by the caller (fp32 fallback)


if __name__ == '__main__':
    main()
