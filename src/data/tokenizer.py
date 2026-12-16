"""Donor tokenizers (SmolLM2, Qwen3.5) via the Rust `tokenizers` library.

No Transformers import on the data path. Every id that matters (EOS, BOS, vocab
size) is read from the donor's own files, never hard-coded:

  * ``tokenizer.json``   - the BPE model and its special tokens
  * ``config.json``      - ``eos_token_id``, ``bos_token_id``, ``vocab_size``
                           (the embedding row count the model is built with). Nested
                           ``text_config`` values are read for multimodal donors. A donor
                           without a BOS token (Qwen) gets ``bos_id = eos_id``; nothing
                           inserts BOS into the data.

Literal special-token spellings inside a document stay ordinary text
(``encode_special_tokens = True``): a web page containing the string
"<|endoftext|>" must not inject a document boundary.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

DONOR_REPO = 'HuggingFaceTB/SmolLM2-135M'
QWEN35_REPO = 'Qwen/Qwen3.5-0.8B'
PINNED_REVISIONS = {QWEN35_REPO: '2fc06364715b967f1860aea9cf38778875588b17'}


class DonorTokenizer:
    """Thin wrapper exposing encode/decode/eos_id/bos_id/vocab_size."""

    def __init__(self, directory, name: str | None = None, revision: str | None = None):
        from tokenizers import Tokenizer
        directory = Path(directory)
        tokenizer_file = directory / 'tokenizer.json'
        self.tokenizer = Tokenizer.from_file(str(tokenizer_file))
        self.tokenizer.encode_special_tokens = True
        config = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
        config = {**config, **config.get('text_config', {})}
        if config.get('bos_token_id') is None:
            config['bos_token_id'] = config.get('eos_token_id')
        for key in ('eos_token_id', 'bos_token_id', 'vocab_size'):
            if not isinstance(config.get(key), int):
                raise ValueError(f'donor config.json must define integer {key}')
        self.eos_id = self.eos_token_id = config['eos_token_id']
        self.bos_id = config['bos_token_id']
        self.vocab_size = config['vocab_size']
        if self.tokenizer.get_vocab_size(with_added_tokens=True) > self.vocab_size:
            raise ValueError('tokenizer has more ids than the model embedding rows')
        self.dtype = np.uint16 if self.vocab_size <= 1 << 16 else np.uint32
        self.name = name or directory.name
        self.revision = revision or 'local'
        self.sha256 = hashlib.sha256(tokenizer_file.read_bytes()).hexdigest()

    def encode(self, text: str) -> np.ndarray:
        return np.asarray(self.tokenizer.encode(text, add_special_tokens=False).ids, dtype=self.dtype)

    def encode_batch(self, texts: Sequence[str]) -> list[np.ndarray]:
        encodings = self.tokenizer.encode_batch(list(texts), add_special_tokens=False)
        return [np.asarray(e.ids, dtype=self.dtype) for e in encodings]

    def decode(self, token_ids: Iterable[int]) -> str:
        return self.tokenizer.decode([int(t) for t in token_ids], skip_special_tokens=False)

    def describe(self) -> dict:
        return {'name': self.name, 'revision': self.revision, 'vocab_size': self.vocab_size,
                'eos_id': self.eos_id, 'bos_id': self.bos_id, 'tokenizer_json_sha256': self.sha256}


def load_tokenizer(repo: str = DONOR_REPO, revision: str | None = None, local_dir=None) -> DonorTokenizer:
    """Load from a local directory, or download tokenizer.json + config.json from the Hub."""
    if local_dir is not None:
        return DonorTokenizer(local_dir, name=str(local_dir), revision='local')
    from huggingface_hub import hf_hub_download
    revision = revision or PINNED_REVISIONS.get(repo)
    paths = [hf_hub_download(repo, f, revision=revision) for f in ('tokenizer.json', 'config.json')]
    directory = Path(paths[0]).parent
    # Snapshot directories are named by the resolved commit sha.
    return DonorTokenizer(directory, name=repo, revision=directory.name)
