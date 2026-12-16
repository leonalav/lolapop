"""One packed next-token pipeline with fixed held-out provenance.

Tokenizer-agnostic: the tokenizer object supplies ``encode``/``encode_batch``,
``eos_id`` and ``vocab_size`` (see ``src.data.tokenizer``). Binary files hold only
little-endian token ids, no headers: uint16 when the vocabulary fits, else uint32
(the manifest ``format`` says which). Every document ends with exactly one
EOS, including the last one.

Training windows are T+1 tokens read at stride T: EOS is always a real target and
-100 marks only the missing tail labels of the final partial window.

    python -m src.data.dataset --source fineweb_edu --tokens 20M --output-dir data/fw_smoke
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import sqlite3
import tempfile
from typing import Iterable, Iterator, Mapping
import uuid

import numpy as np
import torch
from torch.utils.data import Dataset

FORMAT = 'packed-uint16-le-v2'
FORMAT_32 = 'packed-uint32-le-v2'            # vocabularies above 65,536 ids (Qwen: 248,320)
TOKEN_DTYPES = {FORMAT: '<u2', FORMAT_32: '<u4'}
ENCODE_BATCH = 512


def packed_format(vocab_size: int) -> str:
    """The manifest format whose token type holds every id of this vocabulary."""
    if not 0 < vocab_size <= 1 << 32:
        raise ValueError(f'unsupported vocabulary size {vocab_size}')
    return FORMAT if vocab_size <= 1 << 16 else FORMAT_32


def manifest_dtype(manifest) -> str:
    return TOKEN_DTYPES[manifest['format']]


class BinaryDataset(Dataset):
    """Memory-mapped packed stream, with every real next-token label once.

    Row i starts at i * seq_len and reads seq_len + 1 tokens; the last one is the
    next row's first context token. Missing tail inputs are filled with ``pad_id``
    (their labels are -100, so the value never reaches the loss).
    """

    def __init__(self, bin_path, seq_len: int, pad_id: int, dtype: str = '<u2'):
        if seq_len <= 0:
            raise ValueError('seq_len must be positive')
        self.bin_path = str(bin_path)
        self.seq_len, self.pad_id = seq_len, pad_id
        size = Path(bin_path).stat().st_size
        width = np.dtype(dtype).itemsize
        if size % width:
            raise ValueError(f'Packed {np.dtype(dtype).name} file has an incomplete token')
        self.num_tokens = size // width
        self.data = np.memmap(bin_path, dtype=dtype, mode='r') if size else np.empty(0, dtype=dtype)

    def __len__(self):
        return (max(0, self.num_tokens - 1) + self.seq_len - 1) // self.seq_len

    def __getitem__(self, idx):
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        start = idx * self.seq_len
        inputs = torch.full((self.seq_len,), self.pad_id, dtype=torch.int64)
        targets = torch.full((self.seq_len,), -100, dtype=torch.int64)
        context = np.array(self.data[start:start + self.seq_len], dtype=np.int64)
        labels = np.array(self.data[start + 1:start + self.seq_len + 1], dtype=np.int64)
        inputs[:len(context)] = torch.from_numpy(context)
        targets[:len(labels)] = torch.from_numpy(labels)
        return inputs, targets


def _text(record):
    if isinstance(record, str):
        return record
    if isinstance(record, Mapping):
        value = record.get('text', record.get('story'))
        if isinstance(value, str):
            return value
    raise ValueError("Each document must be a string or contain a string 'text'/'story'")


class _PackedWriter:
    """Write and hash incrementally; EOS appended exactly once per document."""

    def __init__(self, path, tokenizer):
        self.path = Path(path)
        self.file = self.path.open('wb')
        self.tokenizer = tokenizer
        if not 0 <= tokenizer.eos_id < tokenizer.vocab_size:
            raise ValueError('packing requires 0 <= eos_id < vocab_size')
        self.dtype = TOKEN_DTYPES[packed_format(tokenizer.vocab_size)]
        self.eos = np.asarray([tokenizer.eos_id], dtype=self.dtype).tobytes()
        self.digest = hashlib.sha256()
        self.tokens = 0
        self.documents = 0

    def _write_ids(self, ids):
        ids = np.asarray(ids)
        if ids.ndim != 1 or (ids.size and (int(ids.min()) < 0 or int(ids.max()) >= self.tokenizer.vocab_size)):
            raise ValueError('Token ids must be 1-D and inside the vocabulary')
        payload = ids.astype(self.dtype).tobytes() + self.eos
        self.file.write(payload)
        self.digest.update(payload)
        self.tokens += len(ids) + 1
        self.documents += 1

    def write(self, text):
        self._write_ids(self.tokenizer.encode(text))

    def write_batch(self, texts):
        encode = getattr(self.tokenizer, 'encode_batch', None)
        for ids in (encode(texts) if encode else [self.tokenizer.encode(t) for t in texts]):
            self._write_ids(ids)

    def close(self):
        self.file.close()
        return {'bin': self.path.name, 'tokens': self.tokens, 'documents': self.documents,
                'sha256': self.digest.hexdigest()}


def _reservoir_add(sample, item, seen_count, capacity, rng):
    if len(sample) < capacity:
        sample.append(item)
    elif capacity:
        index = rng.randrange(seen_count)
        if index < capacity:
            sample[index] = item


def _write_audit_split(records, directory, name, tokenizer):
    writer = _PackedWriter(directory / f'{name}.bin', tokenizer)
    audit_path = directory / f'{name}.jsonl'
    audit_digest = hashlib.sha256()
    try:
        with audit_path.open('wb') as audit:
            for _, text in sorted(records):
                writer.write(text)
                payload = (json.dumps({'text': text}, ensure_ascii=False) + '\n').encode('utf-8')
                audit.write(payload)
                audit_digest.update(payload)
    finally:
        result = writer.close()
    result.update(jsonl=audit_path.name, jsonl_sha256=audit_digest.hexdigest())
    return result


def _publish_files(stage, output, names):
    """Copy every file first, then publish manifest.json last."""
    pending = []
    try:
        for name in names:
            temporary = output / f'.{name}.{uuid.uuid4().hex}.publishing'
            pending.append((temporary, output / name))
            shutil.copyfile(stage / name, temporary)
        for temporary, destination in sorted(pending, key=lambda pair: pair[1].name == 'manifest.json'):
            temporary.replace(destination)
    finally:
        for temporary, _ in pending:
            temporary.unlink(missing_ok=True)


class _Dedup:
    """Exact-text dedup through an on-disk SQLite table of sha256 digests."""

    def __init__(self, path):
        self.connection = sqlite3.connect(path)
        self.connection.execute('CREATE TABLE seen (digest BLOB PRIMARY KEY) WITHOUT ROWID')

    def unique(self, text):
        digest = hashlib.sha256(text.encode('utf-8')).digest()
        return self.connection.execute('INSERT OR IGNORE INTO seen VALUES (?)', (digest,)).rowcount == 1

    def close(self):
        self.connection.close()


def _finish(stage, output, manifest):
    manifest['data_hash'] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    names = []
    for split in manifest['splits'].values():
        names += [split['bin']] + ([split['jsonl']] if split.get('jsonl') else [])
    _publish_files(stage, output, (*names, 'manifest.json'))
    return output / 'manifest.json'


def _manifest_head(tokenizer, seq_len, seed, source, revision, selection, **extra):
    describe = getattr(tokenizer, 'describe', None)
    return {'format': packed_format(tokenizer.vocab_size), 'seq_len': seq_len, 'seed': seed, 'eos_token_id': tokenizer.eos_id,
            'source': source, 'revision': revision,
            'tokenizer': describe() if describe else {'name': type(tokenizer).__name__,
                                                      'vocab_size': tokenizer.vocab_size,
                                                      'eos_id': tokenizer.eos_id},
            'selection': selection, **extra}


def prepare_stream(records: Iterable, output_dir, tokenizer, *, seq_len: int = 2048,
                   train_tokens: int | None, validation_documents: int = 2000,
                   train_probe_documents: int = 2000, seed: int = 42,
                   source: str = 'local-records', revision: str = 'local', progress=None):
    """Split a single ordered stream (e.g. FineWeb-Edu) into train/validation/probe.

    The first ``validation_documents`` unique documents in the deterministic stream
    order are held out; every later document whose exact text matches a held-out
    or earlier one is dropped. Training continues until ``train_tokens`` (complete
    documents; None = exhaust the stream). A seeded reservoir over the training
    documents selects the fixed train probe.
    """
    if seq_len <= 0 or validation_documents <= 0 or train_probe_documents <= 0:
        raise ValueError('seq_len and validation/probe document counts must be positive')
    if train_tokens is not None and train_tokens <= 0:
        raise ValueError('train_tokens must be positive or None')
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.prepare-', dir=output) as temporary:
        stage = Path(temporary)
        dedup = _Dedup(stage / 'seen.sqlite')
        validation, probe, duplicates = [], [], 0
        probe_rng = random.Random(seed + 1)
        writer = _PackedWriter(stage / 'train.bin', tokenizer)
        try:
            pending = []

            def flush():
                writer.write_batch([text for _, text in pending])
                pending.clear()

            for record in records:
                text = _text(record)
                if not dedup.unique(text):
                    duplicates += 1
                    continue
                if len(validation) < validation_documents:
                    validation.append((len(validation), text))
                    continue
                count = writer.documents + len(pending) + 1
                pending.append((count, text))
                _reservoir_add(probe, (count, text), count, train_probe_documents, probe_rng)
                if len(pending) >= ENCODE_BATCH:
                    flush()
                    if progress:
                        progress(writer.tokens, writer.documents)
                    if train_tokens is not None and writer.tokens >= train_tokens:
                        break
            if pending:
                flush()
        finally:
            train_metadata = writer.close()
            dedup.close()
        if len(validation) < validation_documents:
            raise ValueError(f'stream supplied {len(validation)} validation documents; requested {validation_documents}')
        if train_metadata['documents'] < train_probe_documents:
            raise ValueError('stream supplied fewer training documents than the train probe needs')
        if train_tokens is not None and train_metadata['tokens'] < train_tokens:
            raise ValueError(f"stream supplied {train_metadata['tokens']} train tokens; requested {train_tokens}")
        validation_metadata = _write_audit_split(validation, stage, 'validation', tokenizer)
        probe_metadata = _write_audit_split(probe, stage, 'train_probe', tokenizer)
        manifest = _manifest_head(
            tokenizer, seq_len, seed, source, revision,
            {'validation': 'first-unique-documents-in-stream-order',
             'train': 'subsequent-unique-documents-until-token-cap',
             'train_probe': 'seeded-uniform-training-reservoir',
             'dedup': 'exact-text-sha256'},
            train_token_cap=train_tokens, duplicates_dropped=duplicates,
            splits={'train': train_metadata, 'validation': validation_metadata,
                    'train_probe': probe_metadata})
        return _finish(stage, output, manifest)


def prepare_from_records(train_records: Iterable, validation_records: Iterable, output_dir, tokenizer, *,
                         seq_len: int = 2048, train_documents: int | None = None,
                         validation_documents: int = 2000, train_probe_documents: int = 2000,
                         seed: int = 42, source: str = 'local-records', revision: str = 'local'):
    """Two official splits (e.g. TinyStories): seeded validation reservoir, all
    validation text excluded from train, seeded probe reservoir over train."""
    if seq_len <= 0 or validation_documents <= 0 or train_probe_documents <= 0:
        raise ValueError('seq_len and validation/probe document counts must be positive')
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.prepare-', dir=output) as temporary:
        stage = Path(temporary)
        dedup = _Dedup(stage / 'seen.sqlite')
        try:
            validation, seen = [], 0
            validation_rng = random.Random(seed)
            for record in validation_records:
                text = _text(record)
                if dedup.unique(text):
                    seen += 1
                    _reservoir_add(validation, (seen, text), seen, validation_documents, validation_rng)
            if len(validation) < validation_documents:
                raise ValueError(f'validation source supplied {len(validation)} unique documents')
            validation_metadata = _write_audit_split(validation, stage, 'validation', tokenizer)
            probe, probe_rng = [], random.Random(seed + 1)
            writer = _PackedWriter(stage / 'train.bin', tokenizer)
            try:
                for record in train_records:
                    text = _text(record)
                    if not dedup.unique(text):
                        continue
                    writer.write(text)
                    _reservoir_add(probe, (writer.documents, text), writer.documents,
                                   train_probe_documents, probe_rng)
                    if train_documents is not None and writer.documents == train_documents:
                        break
            finally:
                train_metadata = writer.close()
        finally:
            dedup.close()
        if train_metadata['documents'] == 0:
            raise ValueError('training source supplied no unique documents')
        probe_metadata = _write_audit_split(probe, stage, 'train_probe', tokenizer)
        manifest = _manifest_head(
            tokenizer, seq_len, seed, source, revision,
            {'validation': 'seeded-uniform-unique-reservoir',
             'train': 'first-unique-excluding-all-official-validation',
             'train_probe': 'seeded-uniform-training-reservoir', 'dedup': 'exact-text-sha256'},
            splits={'train': train_metadata, 'validation': validation_metadata,
                    'train_probe': probe_metadata})
        return _finish(stage, output, manifest)


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        while block := file.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(path, verify_bins: bool = True):
    """Verify the provenance hash and every split checksum before use."""
    path = Path(path).resolve()
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest.get('format') not in TOKEN_DTYPES:
        raise ValueError(f"manifest format {manifest.get('format')!r} is not one of {sorted(TOKEN_DTYPES)} "
                         '(legacy GPT-2 data?)')
    provenance = {k: v for k, v in manifest.items() if k != 'data_hash'}
    digest = hashlib.sha256(json.dumps(provenance, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if digest != manifest.get('data_hash'):
        raise ValueError('manifest provenance hash mismatch')
    for name in ('train', 'validation', 'train_probe'):
        if name not in manifest['splits']:
            raise ValueError(f'manifest has no {name} split')
    for name, split in manifest['splits'].items():     # also extra held-out splits (validation_math)
        if verify_bins and _file_sha256(path.parent / split['bin']) != split['sha256']:
            raise ValueError(f'manifest checksum mismatch for {name}')
        if split.get('jsonl') and _file_sha256(path.parent / split['jsonl']) != split['jsonl_sha256']:
            raise ValueError(f'manifest JSONL checksum mismatch for {name}')
    return manifest


def parse_count(value: str) -> int:
    """'20M' -> 20_000_000, '1.2B' -> 1_200_000_000, '5000' -> 5000."""
    match = re.fullmatch(r'\s*([0-9]*\.?[0-9]+)\s*([kKmMbB]?)\s*', str(value))
    if not match:
        raise ValueError(f'cannot parse count {value!r}')
    scale = {'': 1, 'k': 10**3, 'm': 10**6, 'b': 10**9}[match.group(2).lower()]
    return int(round(float(match.group(1)) * scale))


def main(argv=None):
    import argparse
    import time
    from .sources import SOURCES, TWO_SPLIT
    from .tokenizer import DONOR_REPO, load_tokenizer
    parser = argparse.ArgumentParser(description='Prepare packed data with fixed held-out splits')
    parser.add_argument('--source', choices=sorted(SOURCES), default='fineweb_edu')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--tokens', default='20M', help="train token cap, e.g. 20M or 1.2B; 'all' = no cap")
    parser.add_argument('--seq-len', type=int, default=2048)
    parser.add_argument('--validation-documents', type=int, default=2000)
    parser.add_argument('--train-probe-documents', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--revision', default='main', help='dataset revision (resolved to a commit sha)')
    parser.add_argument('--tokenizer-repo', default=DONOR_REPO)
    parser.add_argument('--tokenizer-revision', help='tokenizer repo revision (default: the pinned donor, or main)')
    parser.add_argument('--tokenizer-dir', type=Path, help='local dir with tokenizer.json + config.json')
    parser.add_argument('--local-jsonl', type=Path, help='local JSONL stream instead of the Hub')
    args = parser.parse_args(argv)
    tokenizer = load_tokenizer(args.tokenizer_repo, args.tokenizer_revision, local_dir=args.tokenizer_dir)
    records, source, revision = SOURCES[args.source](revision=args.revision, local_jsonl=args.local_jsonl)
    cap = None if args.tokens == 'all' else parse_count(args.tokens)
    started, last = time.time(), [0.]

    def progress(tokens, documents):
        now = time.time()
        if now - last[0] > 30:
            last[0] = now
            print(f'{tokens / 1e6:.1f}M tokens, {documents} docs, '
                  f'{tokens / max(now - started, 1e-9) / 1e6:.2f}M tok/s', flush=True)

    if args.source in TWO_SPLIT:
        train, validation = records
        manifest = prepare_from_records(train, validation, args.output_dir, tokenizer, seq_len=args.seq_len,
                                        validation_documents=args.validation_documents,
                                        train_probe_documents=args.train_probe_documents,
                                        seed=args.seed, source=source, revision=revision)
    else:
        manifest = prepare_stream(records, args.output_dir, tokenizer, seq_len=args.seq_len, train_tokens=cap,
                                  validation_documents=args.validation_documents,
                                  train_probe_documents=args.train_probe_documents, seed=args.seed,
                                  source=source, revision=revision, progress=progress)
    load_manifest(manifest)
    print(json.dumps({'manifest': str(manifest), 'verified': True,
                      'seconds': round(time.time() - started, 1)}))
    return manifest


if __name__ == '__main__':
    import os
    import sys
    main()
    # The datasets streaming reader leaves a native thread that aborts during interpreter
    # finalization (PyGILState_Release). All output is written and verified at this point.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
