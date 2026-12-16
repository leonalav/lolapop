"""Document sources, each pinned to an immutable Hub revision.

fineweb_edu   HuggingFaceFW/fineweb-edu (ODC-By 1.0), streamed in its fixed shard
              order; one ordered stream, split by ``prepare_stream``.
tinystories   roneneldan/TinyStories, kept as a probe corpus; two official splits.
ultradata_math  openbmb/UltraData-Math (Apache-2.0) subsets, for the math mix (src.data.mix).
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import re
from typing import Mapping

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


def fineweb_edu_after(base_manifest, revision=None):
    """FineWeb-Edu documents the base manifest never read: the same pinned, ordered stream with
    the records ``prepare_stream`` consumed (held-out + duplicates + training) skipped.
    -> (records, source, revision, skipped)."""
    manifest = json.loads(Path(base_manifest).read_text(encoding='utf-8'))
    if not str(manifest.get('source', '')).startswith(FINEWEB_EDU):
        raise ValueError(f"{base_manifest} was not built from {FINEWEB_EDU}")
    splits = manifest['splits']
    skip = splits['validation']['documents'] + manifest['duplicates_dropped'] + splits['train']['documents']
    records, source, sha = fineweb_edu(revision=revision or manifest['revision'])
    if sha != manifest['revision']:
        raise ValueError(f"revision {sha} differs from the base manifest's {manifest['revision']}")
    return itertools.islice(records, skip, None), f'{source}[after {skip} records]', sha, skip


ULTRADATA_MATH = 'openbmb/UltraData-Math'
ULTRADATA_MATH_SUBSETS = {          # short name -> dataset config (all have a 'content' column)
    'L1': 'UltraData-Math-L1',
    'L2': 'UltraData-Math-L2-preview',
    'L3-conversation': 'UltraData-Math-L3-Conversation-Synthetic',
    'L3-multistyle': 'UltraData-Math-L3-Multi-Style-Synthetic',
    'L3-qa': 'UltraData-Math-L3-QA-Synthetic',
    'L3-textbook': 'UltraData-Math-L3-Textbook-Exercise-Synthetic',
}
_CJK = re.compile(r'[぀-ヿ㐀-䶿一-鿿가-힯]')


def cjk_fraction(text: str) -> float:
    return len(_CJK.findall(text)) / max(1, len(text))


class FilteredTexts:
    """Iterate texts, dropping empty and CJK-heavy documents (the corpus is meant to be English);
    ``kept``/``dropped`` count what passed."""

    def __init__(self, texts, max_cjk_fraction: float = 0.01):
        self.texts, self.max_cjk_fraction = texts, max_cjk_fraction
        self.kept = self.dropped = 0

    def __iter__(self):
        for text in self.texts:
            if isinstance(text, str) and text.strip() and cjk_fraction(text) <= self.max_cjk_fraction:
                self.kept += 1
                yield text
            else:
                self.dropped += 1


def ultradata_math(subset, revision='main', seed=42, shuffle_buffer=10_000, max_cjk_fraction=0.01, local_jsonl=None):
    """openbmb/UltraData-Math (Apache-2.0) subset, shard order and a buffer shuffled with ``seed``
    so a token cap does not take only the first crawl dump. -> (FilteredTexts, source, revision)."""
    if local_jsonl is not None:
        texts = (row['content'] if isinstance(row, Mapping) else row for row in _jsonl(local_jsonl))
        return FilteredTexts(texts, max_cjk_fraction), f'local-jsonl:{Path(local_jsonl).name}', 'local'
    if subset not in ULTRADATA_MATH_SUBSETS:
        raise ValueError(f'unknown UltraData-Math subset {subset!r}; choose from {sorted(ULTRADATA_MATH_SUBSETS)}')
    from datasets import load_dataset
    sha = _resolve(ULTRADATA_MATH, revision)
    config = ULTRADATA_MATH_SUBSETS[subset]
    stream = load_dataset(ULTRADATA_MATH, name=config, split='train', revision=sha, streaming=True)
    if shuffle_buffer:
        stream = stream.shuffle(seed=seed, buffer_size=shuffle_buffer)
    return (FilteredTexts((row['content'] for row in stream), max_cjk_fraction),
            f'{ULTRADATA_MATH}/{config}', sha)


SOURCES = {'fineweb_edu': fineweb_edu, 'tinystories': tinystories}
TWO_SPLIT = {'tinystories'}
