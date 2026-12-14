"""Document sources, each pinned to an immutable Hub revision.

fineweb_edu   HuggingFaceFW/fineweb-edu (ODC-By 1.0), streamed in its fixed shard
              order; one ordered stream, split by ``prepare_stream``.
tinystories   roneneldan/TinyStories, kept as a probe corpus; two official splits.
"""
from __future__ import annotations

import json
from pathlib import Path

FINEWEB_EDU = 'HuggingFaceFW/fineweb-edu'
FINEWEB_EDU_CONFIG = 'sample-10BT'
TINYSTORIES = 'roneneldan/TinyStories'


def _jsonl(path):
    with Path(path).open(encoding='utf-8-sig') as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def _resolve(repo, revision):
    from huggingface_hub import HfApi
    sha = HfApi().dataset_info(repo, revision=revision).sha
    if not sha:
        raise RuntimeError(f'could not resolve {repo}@{revision} to a commit')
    return sha


def fineweb_edu(revision='main', local_jsonl=None, config=FINEWEB_EDU_CONFIG):
    """-> (records, source, resolved_revision). No shuffling: shard order is the order."""
    if local_jsonl is not None:
        return _jsonl(local_jsonl), f'local-jsonl:{Path(local_jsonl).name}', 'local'
    from datasets import load_dataset
    sha = _resolve(FINEWEB_EDU, revision)
    stream = load_dataset(FINEWEB_EDU, name=config, split='train', revision=sha, streaming=True)
    return (row['text'] for row in stream), f'{FINEWEB_EDU}/{config}', sha


def tinystories(revision='main', local_jsonl=None):
    """-> ((train, validation), source, resolved_revision)."""
    if local_jsonl is not None:
        raise ValueError('tinystories needs both official splits; use prepare_from_records directly')
    from datasets import load_dataset
    sha = _resolve(TINYSTORIES, revision)
    train = load_dataset(TINYSTORIES, split='train', revision=sha, streaming=True)
    validation = load_dataset(TINYSTORIES, split='validation', revision=sha, streaming=True)
    return (train, validation), TINYSTORIES, sha


SOURCES = {'fineweb_edu': fineweb_edu, 'tinystories': tinystories}
TWO_SPLIT = {'tinystories'}
