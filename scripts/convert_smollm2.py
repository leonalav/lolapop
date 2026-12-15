"""Convert SmolLM2-135M into a calibrated Lolapop-EQ initialisation.

    python scripts/convert_smollm2.py --core 14 15 --manifest data/fineweb_edu_1p2b/manifest.json
    # 84M layout with the donor's softmax attention kept in the prelude and coda:
    python scripts/convert_smollm2.py --core 20 21 --prelude 0 1 2 3 4 5 --coda-count 6 \
        --attention prelude coda --manifest ... --output checkpoints/....pt
    # full depth, function-preserving (starts exactly at the donor):
    python scripts/convert_smollm2.py --core 20 21 --prelude $(seq 0 19) --coda-count 8 \
        --attention prelude core coda --core-mode feedback --manifest ... --output ...

Writes checkpoints/converted_init.pt and reports/eq/conversion.json (mapped tensors,
calibration RMS, parameter count, and the converted model's CE next to the donor's).
"""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.convert.smollm2 import DONOR_REPO, calibrate, convert, default_layer_map, load_donor  # noqa: E402
from src.data.dataset import BinaryDataset, load_manifest  # noqa: E402
from src.inference.checkpoints import save_checkpoint  # noqa: E402
from src.models.teacher import Teacher  # noqa: E402
from src.training.losses import sequence_ce  # noqa: E402


def validation_batches(manifest_path, count, seq_len, batch_size):
    manifest = load_manifest(manifest_path, verify_bins=False)
    data = BinaryDataset(Path(manifest_path).parent / manifest['splits']['validation']['bin'], seq_len,
                         pad_id=manifest['eos_token_id'])
    rows = [data[i] for i in range(min(count, len(data)))]
    return [(torch.stack([r[0] for r in rows[i:i + batch_size]]), torch.stack([r[1] for r in rows[i:i + batch_size]]))
            for i in range(0, len(rows), batch_size)]


def build(core, manifest, device='cuda', calibration_sequences=64, seq_len=512, donor_repo=DONOR_REPO,
          revision=None, eval_sequences=32, prelude=(0, 1), coda_count=2, attention_blocks=(), attention_window=0,
          core_mode='yz'):
    donor_config, tensors, provenance = load_donor(donor_repo, revision)
    layer_map = default_layer_map(donor_config, core, prelude=prelude, coda_count=coda_count)
    model, report = convert(donor_config, tensors, layer_map, attention_blocks=list(attention_blocks),
                            attention_window=attention_window, core_mode=core_mode)
    donor = Teacher(donor_repo, dtype=torch.float32, device=device, revision=provenance['revision'])
    if core_mode == 'yz':   # feedback mode has no inject/f norms: the core reads the raw stream
        batches = validation_batches(manifest, calibration_sequences, seq_len, 8)
        report['calibration'] = calibrate(model, lambda ids: donor.hidden_states(ids.to(device)),
                                          [ids for ids, _ in batches], layer_map)
        report['calibration']['sequences'] = calibration_sequences
        report['calibration']['seq_len'] = seq_len
    report['donor'] = provenance
    model = model.to(device).eval()
    if eval_sequences:
        held = validation_batches(manifest, calibration_sequences + eval_sequences, seq_len, 8)[calibration_sequences // 8:]
        donor_ce = sequence_ce(lambda ids: donor.final_hidden(ids), donor.head_weight(), held, device)
        report['initial_ce'] = {'sequences': eval_sequences, 'seq_len': seq_len, 'donor_135m': donor_ce}
        for iters in (1, 4):
            report['initial_ce'][f'converted_iters{iters}'] = sequence_ce(
                lambda ids, iters=iters: model.decode(model.solve(ids, max_iters=iters, tol=0)['y'])[0],
                model.embed.weight, held, device)
    del donor
    return model.cpu(), report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--core', type=int, nargs=2, required=True, metavar=('C', 'C1'))
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('checkpoints/converted_init.pt'))
    parser.add_argument('--report', type=Path, default=Path('reports/eq/conversion.json'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--donor', default=DONOR_REPO)
    parser.add_argument('--revision')
    parser.add_argument('--calibration-sequences', type=int, default=64)
    parser.add_argument('--eval-sequences', type=int, default=32)
    parser.add_argument('--prelude', type=int, nargs='+', default=[0, 1], help='donor layers for the prelude')
    parser.add_argument('--coda-count', type=int, default=2, help='the last N donor layers form the coda')
    parser.add_argument('--attention', nargs='*', default=[],
                        help="blocks that keep the donor's softmax attention: prelude, core, coda or e.g. coda.3")
    parser.add_argument('--attention-window', type=int, default=0, help='sliding window (0: full causal)')
    parser.add_argument('--core-mode', choices=['yz', 'feedback'], default='yz',
                        help="feedback: function-preserving recurrent depth (see EQConfig.core_mode)")
    args = parser.parse_args(argv)
    if args.core[1] != args.core[0] + 1:
        parser.error('--core takes two consecutive layers')
    model, report = build(args.core, args.manifest, args.device, args.calibration_sequences,
                          donor_repo=args.donor, revision=args.revision, eval_sequences=args.eval_sequences,
                          prelude=args.prelude, coda_count=args.coda_count, attention_blocks=args.attention,
                          attention_window=args.attention_window, core_mode=args.core_mode)
    save_checkpoint(args.output, model, conversion={k: v for k, v in report.items() if k != 'mapping'})
    report['checkpoint'] = str(args.output)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    summary = {k: report[k] for k in ('layer_map', 'mapped_tensors', 'parameters', 'dropped_donor_layers')}
    summary.update(calibration={k: report['calibration'][k] for k in
                                ('donor_rms_core_in', 'donor_rms_coda_in', 'inject_scale_rms', 'f_scale_rms')}
                   if 'calibration' in report else None, initial_ce=report.get('initial_ce'))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
