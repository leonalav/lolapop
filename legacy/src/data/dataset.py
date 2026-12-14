"""One packed uint16 next-token pipeline with fixed held-out provenance.

Binary files contain only little-endian uint16 token IDs, without headers or
length fields. Every document ends with GPT-2 EOS, including the final one.
"""

import hashlib
import json
from pathlib import Path
import random
import shutil
import sqlite3
import tempfile
from typing import Iterable, Mapping
import uuid

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

try:
    import tiktoken
except ImportError:
    tiktoken = None

EOS_TOKEN_ID = 50256


class GPT2Tokenizer:
    """GPT-2 tokenizer; vocabulary is padded to 50,304 for model alignment."""

    eos_token_id = EOS_TOKEN_ID
    vocab_size = 50304
    name = "gpt2"

    def __init__(self):
        if tiktoken is None:
            raise ImportError("tiktoken required; install via: pip install tiktoken")
        self.enc = tiktoken.get_encoding("gpt2")

    def encode(self, text: str) -> np.ndarray:
        # Literal special-token spellings in a story remain ordinary text.
        return np.asarray(self.enc.encode_ordinary(text), dtype=np.uint16)

    def decode(self, token_ids) -> str:
        return self.enc.decode(np.asarray(token_ids).tolist())


class BinaryDataset(Dataset):
    """Memory-mapped packed stream, with every real next-token label once.

    Row i starts at i * seq_len and reads seq_len + 1 tokens. The last
    token is the next row's first context token. Only missing tail targets
    become -100; EOS is always a real target. The stream's first token has
    no preceding context and is therefore the only unscored real token.
    """

    def __init__(self, bin_path, seq_len: int = 512):
        if seq_len <= 0:
            raise ValueError("seq_len must be positive")
        self.bin_path = str(bin_path)
        self.seq_len = seq_len
        size = Path(bin_path).stat().st_size
        if size % 2:
            raise ValueError("Packed uint16 file has an incomplete token")
        self.num_tokens = size // 2
        self.data = (np.memmap(bin_path, dtype="<u2", mode="r")
                     if size else np.empty(0, dtype="<u2"))

    def __len__(self):
        return (max(0, self.num_tokens - 1) + self.seq_len - 1) // self.seq_len

    def __getitem__(self, idx):
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        start = idx * self.seq_len
        inputs = torch.full((self.seq_len,), EOS_TOKEN_ID, dtype=torch.int64)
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
        value = record.get("text", record.get("story"))
        if isinstance(value, str):
            return value
    raise ValueError("Each story must be a string or contain a string 'text'/'story'")


class _PackedWriter:
    """Write and hash incrementally, retaining at most one tokenized story."""

    def __init__(self, path, tokenizer):
        self.path = Path(path)
        self.file = self.path.open("wb")
        self.tokenizer = tokenizer
        self.digest = hashlib.sha256()
        self.tokens = 0
        self.stories = 0

    def write(self, text):
        ids = np.asarray(self.tokenizer.encode(text))
        if ids.ndim != 1 or (ids.size and (np.any(ids < 0) or np.any(ids > 65535))):
            raise ValueError("Token IDs must fit uint16")
        payload = np.asarray(ids, dtype="<u2").tobytes() + np.asarray([EOS_TOKEN_ID], dtype="<u2").tobytes()
        self.file.write(payload)
        self.digest.update(payload)
        self.tokens += len(ids) + 1
        self.stories += 1

    def close(self):
        self.file.close()
        return {"bin": self.path.name, "tokens": self.tokens,
                "stories": self.stories, "sha256": self.digest.hexdigest()}


def create_bin_dataset(texts: Iterable, output_path, tokenizer, seq_len: int = 512):
    """Stream complete documents and EOS, retaining the final partial window."""
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    writer = _PackedWriter(output_path, tokenizer)
    try:
        for record in texts:
            writer.write(_text(record))
    finally:
        result = writer.close()
    return result


def _reservoir_add(sample, item, seen_count, capacity, rng):
    if len(sample) < capacity:
        sample.append(item)
    elif capacity:
        index = rng.randrange(seen_count)
        if index < capacity:
            sample[index] = item


def _write_audit_split(records, directory, name, tokenizer):
    writer = _PackedWriter(directory / f"{name}.bin", tokenizer)
    audit_path = directory / f"{name}.jsonl"
    audit_digest = hashlib.sha256()
    try:
        with audit_path.open("wb") as audit:
            for _, text in sorted(records):
                writer.write(text)
                payload = (json.dumps({"text": text}, ensure_ascii=False) + "\n").encode("utf-8")
                audit.write(payload)
                audit_digest.update(payload)
    finally:
        result = writer.close()
    result.update(jsonl=audit_path.name, jsonl_sha256=audit_digest.hexdigest())
    return result


def _publish_files(stage, output, names):
    """Copy into output-inherited permissions, then publish the manifest last.

    Moving files directly from TemporaryDirectory retains its private ACL on
    Windows. copyfile creates fresh files under output without copying source
    permissions. All copies complete before replacing any published files.
    """
    pending = []
    try:
        for name in names:
            temporary = output / f".{name}.{uuid.uuid4().hex}.publishing"
            pending.append((temporary, output / name))
            shutil.copyfile(stage / name, temporary)
        for temporary, destination in sorted(pending, key=lambda pair: pair[1].name == "manifest.json"):
            temporary.replace(destination)
    finally:
        for temporary, _ in pending:
            temporary.unlink(missing_ok=True)


def prepare_from_records(
    train_records: Iterable, validation_records: Iterable, output_dir,
    *, seq_len: int = 512, train_stories: int | None = 100000,
    validation_stories: int = 2000, train_probe_stories: int = 2000,
    seed: int = 42, smoke_allow_small: bool = False, tokenizer=None,
    source: str = "local-records", revision: str = "local",
):
    """Prepare reproducible splits without loading the training corpus in RAM.

    Validation is a uniform seeded reservoir of unique official validation
    stories; all official validation text is excluded from training. Training
    uses the first requested unique non-validation stories (None means full).
    A separate seeded reservoir selects the fixed candidate training probe.
    Exact-text duplicate tracking uses a temporary SQLite table on disk.
    A successful call returns the Path to manifest.json. Small training sets
    require explicit smoke mode and are identified in the manifest.
    """
    if seq_len <= 0 or validation_stories <= 0 or train_probe_stories <= 0:
        raise ValueError("seq_len and validation/probe story counts must be positive")
    if train_stories is not None and train_stories <= 0:
        raise ValueError("train_stories must be positive or None for the full corpus")
    if not smoke_allow_small and train_stories is not None and train_stories < 100000:
        raise ValueError("At least 100000 training stories required; use smoke_allow_small explicitly")
    tokenizer = tokenizer if tokenizer is not None else GPT2Tokenizer()
    if getattr(tokenizer, "eos_token_id", EOS_TOKEN_ID) != EOS_TOKEN_ID:
        raise ValueError("The packed GPT-2 pipeline requires EOS 50256")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    # Stage all files: a failed preparation must not leave a valid-looking manifest.
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=output) as temporary:
        stage = Path(temporary)
        connection = sqlite3.connect(stage / "seen.sqlite")
        try:
            connection.execute("CREATE TABLE seen (text TEXT PRIMARY KEY) WITHOUT ROWID")
            def unique(text):
                return connection.execute("INSERT OR IGNORE INTO seen VALUES (?)", (text,)).rowcount == 1

            validation = []
            val_count = 0
            validation_rng = random.Random(seed)
            for record in validation_records:
                text = _text(record)
                if unique(text):
                    val_count += 1
                    _reservoir_add(validation, (val_count, text), val_count, validation_stories, validation_rng)
            if len(validation) < validation_stories:
                raise ValueError(f"validation source supplied {len(validation)} unique stories; requested {validation_stories}")
            validation_metadata = _write_audit_split(validation, stage, "validation", tokenizer)
            probe = []
            probe_rng = random.Random(seed + 1)
            writer = _PackedWriter(stage / "train.bin", tokenizer)
            try:
                for record in train_records:
                    text = _text(record)
                    if not unique(text):
                        continue
                    writer.write(text)
                    _reservoir_add(probe, (writer.stories, text), writer.stories, train_probe_stories, probe_rng)
                    if train_stories is not None and writer.stories == train_stories:
                        break
            finally:
                train_metadata = writer.close()
            if train_stories is not None and train_metadata["stories"] < train_stories:
                raise ValueError(f"train source supplied {train_metadata['stories']} unique non-validation stories; requested {train_stories}")
            if train_metadata["stories"] == 0 or (not smoke_allow_small and train_metadata["stories"] < 100000):
                raise ValueError("At least 100000 train stories required outside explicit smoke mode")
            probe_metadata = _write_audit_split(probe, stage, "train_probe", tokenizer)
        finally:
            connection.close()
        manifest = {
            "format": "packed-uint16-le-v1", "seq_len": seq_len,
            "seed": seed, "eos_token_id": EOS_TOKEN_ID,
            "source": source, "revision": revision,
            "tokenizer": {"name": getattr(tokenizer, "name", type(tokenizer).__name__),
                          "vocab_size": getattr(tokenizer, "vocab_size", 50304)},
            "smoke_allow_small": smoke_allow_small,
            "selection": {"validation": "seeded-uniform-unique-reservoir",
                          "train": "first-unique-excluding-all-official-validation",
                          "train_probe": "seeded-uniform-training-reservoir"},
            "splits": {"train": train_metadata, "validation": validation_metadata,
                       "train_probe": probe_metadata},
        }
        manifest["data_hash"] = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        _publish_files(stage, output, (
            "train.bin", "validation.bin", "train_probe.bin",
            "validation.jsonl", "train_probe.jsonl", "manifest.json",
        ))
    return output / "manifest.json"


def _jsonl_records(path):
    with Path(path).open(encoding="utf-8-sig") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def prepare_tinystories(
    output_dir="./data", seq_len: int = 512, train_stories: int | None = 100000,
    validation_stories: int = 2000, seed: int = 42, revision: str = "main",
    *, train_probe_stories: int = 2000, smoke_allow_small: bool = False,
    local_train_jsonl=None, local_validation_jsonl=None, tokenizer=None,
):
    """Stream official TinyStories at a resolved immutable HF revision.

    Local JSONL pairs bypass Hugging Face and the optional datasets package.
    Set train_stories=None to process the full training split.
    """
    if (local_train_jsonl is None) != (local_validation_jsonl is None):
        raise ValueError("Both local_train_jsonl and local_validation_jsonl are required")
    if local_train_jsonl is not None:
        train = _jsonl_records(local_train_jsonl)
        validation = _jsonl_records(local_validation_jsonl)
        source = "local-jsonl"
        resolved_revision = "local"
    else:
        try:
            from datasets import load_dataset
            from huggingface_hub import HfApi
        except ImportError as error:
            raise ImportError("Install datasets and huggingface_hub, or provide local JSONL paths") from error
        source = "roneneldan/TinyStories"
        resolved_revision = HfApi().dataset_info(source, revision=revision).sha
        if not resolved_revision:
            raise RuntimeError("Could not resolve TinyStories to an immutable revision")
        train = load_dataset(source, split="train", revision=resolved_revision, streaming=True)
        validation = load_dataset(source, split="validation", revision=resolved_revision, streaming=True)
    return prepare_from_records(
        train, validation, output_dir, seq_len=seq_len, train_stories=train_stories,
        validation_stories=validation_stories, train_probe_stories=train_probe_stories,
        seed=seed, smoke_allow_small=smoke_allow_small, tokenizer=tokenizer,
        source=source, revision=resolved_revision,
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Prepare packed TinyStories data and fixed evaluation splits")
    parser.add_argument("--output-dir", default="data/tinystories")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--train-stories", type=int, default=100000)
    parser.add_argument("--validation-stories", type=int, default=2000)
    parser.add_argument("--train-probe-stories", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--smoke-allow-small", action="store_true")
    parser.add_argument("--local-train-jsonl")
    parser.add_argument("--local-validation-jsonl")
    arguments = vars(parser.parse_args())
    if arguments.pop("full"):
        arguments["train_stories"] = None
    print(prepare_tinystories(**arguments))
