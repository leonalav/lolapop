"""Mixed continued-pretraining data: fresh general documents plus math, in one packed manifest.

    python -m src.data.mix --base data/fineweb_edu_1p2b/manifest.json --output-dir data/mix_math30 \
        --general-tokens 280M --math L2=50M L3-textbook=25M L3-multistyle=25M L3-qa=20M

- validation / train_probe are byte-identical copies of the base manifest's, so held-out CE stays
  comparable with runs on the base data. Their texts are excluded from the new training split.
- validation_math holds the first unique documents of each math component (an equal share of
  ``--math-validation-documents``), excluded from training: a math-domain held-out CE.
- train.bin holds the general documents, then each math component, up to its token cap (complete
  documents). Order inside the file does not matter: the trainer reads a seeded permutation of
  windows. Exact-text dedup runs across every component.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import tempfile
import time
from typing import Dict, Iterable, List

from .dataset import (ENCODE_BATCH, _Dedup, _file_sha256, _finish, _manifest_head, _PackedWriter,
                      _write_audit_split, load_manifest, parse_count)


def prepare_mix(base_manifest, components: List[Dict], output_dir, tokenizer, *, seed: int = 42,
                math_validation_documents: int = 1000, progress=None):
    """``components``: dicts with name, domain ('general' or 'math'), records (texts), tokens (cap),
    source, revision and optional extra (recorded in the manifest)."""
    base_path = Path(base_manifest).resolve()
    base = load_manifest(base_path, verify_bins=False)
    math_parts = [c for c in components if c['domain'] == 'math']
    if not components or any(c['domain'] not in ('general', 'math') or c['tokens'] <= 0 for c in components):
        raise ValueError("components need domain 'general'/'math' and a positive token cap")
    holdout_each = math.ceil(math_validation_documents / len(math_parts)) if math_parts else 0
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.prepare-', dir=output) as temporary:
        stage = Path(temporary)
        splits = {}
        for name in ('validation', 'train_probe'):          # copied, checksum-verified
            split = dict(base['splits'][name])
            for key in ('bin', 'jsonl'):
                shutil.copyfile(base_path.parent / split[key], stage / split[key])
            if _file_sha256(stage / split['bin']) != split['sha256'] or \
                    _file_sha256(stage / split['jsonl']) != split['jsonl_sha256']:
                raise ValueError(f'base {name} split does not match its manifest checksum')
            splits[name] = split
        dedup = _Dedup(stage / 'seen.sqlite')
        excluded = 0
        with (stage / base['splits']['validation']['jsonl']).open(encoding='utf-8') as held_out:
            for line in held_out:
                excluded += dedup.unique(json.loads(line)['text'])
        writer = _PackedWriter(stage / 'train.bin', tokenizer)
        math_validation, recorded = [], []
        try:
            for component in components:
                start_tokens, start_docs = writer.tokens, writer.documents
                duplicates, holdout, pending = 0, 0, []
                for text in component['records']:
                    if not dedup.unique(text):
                        duplicates += 1
                        continue
                    if component['domain'] == 'math' and holdout < holdout_each:
                        math_validation.append((len(math_validation), text))
                        holdout += 1
                        continue
                    pending.append(text)
                    if len(pending) >= ENCODE_BATCH:
                        writer.write_batch(pending)
                        pending.clear()
                        if progress:
                            progress(component['name'], writer.tokens - start_tokens, component['tokens'])
                        if writer.tokens - start_tokens >= component['tokens']:
                            break
                if pending:
                    writer.write_batch(pending)
                written = writer.tokens - start_tokens
                if written < component['tokens']:
                    raise ValueError(f"{component['name']} supplied {written} tokens; requested {component['tokens']}")
                records = component['records']
                recorded.append({
                    'name': component['name'], 'domain': component['domain'], 'source': component['source'],
                    'revision': component['revision'], 'token_cap': component['tokens'], 'tokens': written,
                    'documents': writer.documents - start_docs, 'duplicates_dropped': duplicates,
                    'held_out_documents': holdout,
                    'filtered_out_documents': getattr(records, 'dropped', 0), **component.get('extra', {})})
        finally:
            train_metadata = writer.close()
            dedup.close()
        splits['train'] = train_metadata
        if math_validation:
            splits['validation_math'] = _write_audit_split(math_validation, stage, 'validation_math', tokenizer)
        total = train_metadata['tokens']
        for part in recorded:
            part['fraction'] = round(part['tokens'] / total, 4)
        manifest = _manifest_head(
            tokenizer, base['seq_len'], seed, 'mix', 'per-component',
            {'validation': 'copied-from-base-manifest', 'train_probe': 'copied-from-base-manifest',
             'validation_math': 'first-unique-documents-per-math-component',
             'train': 'components-in-order-until-each-token-cap',
             'dedup': 'exact-text-sha256-across-components-and-base-validation'},
            base_manifest={'path': str(base_path), 'data_hash': base['data_hash']},
            components=recorded, base_validation_texts_excluded=excluded, splits=splits)
        if manifest['tokenizer'] != base['tokenizer']:
            raise ValueError('tokenizer differs from the base manifest')
        return _finish(stage, output, manifest)


def _parse_math(items: Iterable[str]):
    parts = []
    for item in items:
        name, _, count = item.partition('=')
        if not count:
            raise ValueError(f'--math takes SUBSET=TOKENS, got {item!r}')
        parts.append((name, parse_count(count)))
    return parts


def main(argv=None):
    import argparse
    from .sources import ULTRADATA_MATH_SUBSETS, fineweb_edu_after, ultradata_math
    from .tokenizer import DONOR_REPO, load_tokenizer
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base', type=Path, required=True, help='FineWeb-Edu manifest the run trained on')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--general-tokens', default='0', help='fresh FineWeb-Edu tokens, e.g. 280M')
    parser.add_argument('--math', nargs='*', default=[], metavar='SUBSET=TOKENS',
                        help=f'UltraData-Math subsets {sorted(ULTRADATA_MATH_SUBSETS)}, e.g. L2=50M')
    parser.add_argument('--math-revision', default='main')
    parser.add_argument('--math-validation-documents', type=int, default=1000)
    parser.add_argument('--max-cjk-fraction', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--tokenizer-repo', default=DONOR_REPO)
    parser.add_argument('--tokenizer-dir', type=Path)
    args = parser.parse_args(argv)
    tokenizer = load_tokenizer(args.tokenizer_repo, local_dir=args.tokenizer_dir)
    components = []
    general = parse_count(args.general_tokens)
    if general:
        records, source, revision, skipped = fineweb_edu_after(args.base)
        components.append({'name': 'fineweb_edu', 'domain': 'general', 'records': records, 'tokens': general,
                           'source': source, 'revision': revision, 'extra': {'skipped_records': skipped}})
    for offset, (subset, tokens) in enumerate(_parse_math(args.math)):
        records, source, revision = ultradata_math(subset, revision=args.math_revision, seed=args.seed + offset,
                                                   max_cjk_fraction=args.max_cjk_fraction)
        components.append({'name': f'ultradata_math_{subset}', 'domain': 'math', 'records': records,
                           'tokens': tokens, 'source': source, 'revision': revision,
                           'extra': {'max_cjk_fraction': args.max_cjk_fraction}})
    started, last = time.time(), [0.]

    def progress(name, tokens, cap):
        now = time.time()
        if now - last[0] > 30:
            last[0] = now
            print(f'{name}: {tokens / 1e6:.1f}M / {cap / 1e6:.0f}M tokens ({now - started:.0f}s)', flush=True)

    manifest = prepare_mix(args.base, components, args.output_dir, tokenizer, seed=args.seed,
                           math_validation_documents=args.math_validation_documents, progress=progress)
    verified = load_manifest(manifest)
    print(json.dumps({'manifest': str(manifest), 'verified': True, 'seconds': round(time.time() - started, 1),
                      'components': [{k: c[k] for k in ('name', 'tokens', 'fraction', 'documents')}
                                     for c in verified['components']]}))
    return manifest


if __name__ == '__main__':
    import os
    import sys
    main()
    # Same as src.data.dataset: the datasets streaming reader's native thread aborts at finalization.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
