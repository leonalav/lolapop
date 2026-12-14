"""Packed next-token data must preserve boundaries, EOS, and held-out provenance."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import dataset as data


class TinyTokenizer:
    """Local deterministic character tokenizer; no download in pipeline tests."""
    eos_token_id = 50256
    vocab_size = 50304

    def encode(self, text):
        return np.array([ord(char) for char in text], dtype=np.uint16)


def test_packed_windows_score_every_real_target_once_including_eos(tmp_path):
    path = tmp_path / "tokens.bin"
    np.array([10, 11, 50256, 12, 13, 14, 50256, 15], dtype=np.uint16).tofile(path)
    dataset = data.BinaryDataset(path, seq_len=3)
    assert len(dataset) == 3
    pairs = [dataset[index] for index in range(len(dataset))]
    assert all(x.dtype == y.dtype == torch.int64 and x.shape == y.shape == (3,) for x, y in pairs)
    assert [x.tolist() for x, _ in pairs] == [[10, 11, 50256], [12, 13, 14], [50256, 15, 50256]]
    assert [y.tolist() for _, y in pairs] == [[11, 50256, 12], [13, 14, 50256], [15, -100, -100]]
    assert torch.cat([y[y != -100] for _, y in pairs]).tolist() == [11, 50256, 12, 13, 14, 50256, 15]
    with pytest.raises(IndexError):
        dataset[len(dataset)]


@pytest.mark.parametrize("tokens,expected", [([], 0), ([8], 0), ([8, 9], 1), ([8, 9, 10, 11], 1)])
def test_small_and_exact_boundary_streams(tmp_path, tokens, expected):
    path = tmp_path / "tokens.bin"
    np.array(tokens, dtype=np.uint16).tofile(path)
    dataset = data.BinaryDataset(path, seq_len=3)
    assert len(dataset) == expected


def test_last_minibatch_has_only_remaining_rows(tmp_path):
    path = tmp_path / "tokens.bin"
    np.arange(8, dtype=np.uint16).tofile(path)
    batches = list(data.DataLoader(data.BinaryDataset(path, 3), batch_size=2, shuffle=False))
    assert [len(x) for x, _ in batches] == [2, 1]


def test_stream_writer_keeps_short_tail_and_eos(tmp_path):
    path = tmp_path / "train.bin"
    data.create_bin_dataset(iter(["ab", "c"]), path, TinyTokenizer(), seq_len=512)
    assert np.fromfile(path, dtype=np.uint16).tolist() == [97, 98, 50256, 99, 50256]


def build_records(output_dir, seed=42):
    return data.prepare_from_records(
        iter([{"story": "a"}, {"text": "a"}, "overlap", "b", "c", "d", "e"]),
        iter(["v", "overlap", "v", "w", "x", "y"]),
        output_dir, train_stories=5, validation_stories=5, train_probe_stories=2,
        seed=seed, smoke_allow_small=True, tokenizer=TinyTokenizer(), revision="fixture-v1",
    )


def test_manifest_deduplicates_and_pins_reproducible_split_content(tmp_path):
    first_path = build_records(tmp_path / "first")
    second_path = build_records(tmp_path / "second")
    first = json.loads(Path(first_path).read_text())
    second = json.loads(Path(second_path).read_text())
    assert first == second
    assert first["eos_token_id"] == 50256
    assert first["seed"] == 42 and first["revision"] == "fixture-v1"
    assert first["source"] and first["tokenizer"] and len(first["data_hash"]) == 64
    assert first["splits"]["train"]["stories"] == 5
    assert first["splits"]["validation"]["stories"] == 5
    assert first["splits"]["train_probe"]["stories"] == 2
    for split in first["splits"].values():
        packed = Path(first_path).parent / split["bin"]
        assert hashlib.sha256(packed.read_bytes()).hexdigest() == split["sha256"]
        tokens = np.fromfile(packed, dtype=np.uint16)
        assert len(tokens) == split["tokens"]
        assert np.count_nonzero(tokens == 50256) == split["stories"]
    validation = [json.loads(line)["text"] for line in (Path(first_path).parent / "validation.jsonl").read_text().splitlines()]
    probe = [json.loads(line)["text"] for line in (Path(first_path).parent / "train_probe.jsonl").read_text().splitlines()]
    assert set(validation) == {"v", "overlap", "w", "x", "y"}
    assert len(set(probe)) == 2 and set(probe).issubset({"a", "b", "c", "d", "e"})
    train_tokens = np.fromfile(Path(first_path).parent / first["splits"]["train"]["bin"], dtype=np.uint16).tolist()
    assert train_tokens == [97, 50256, 98, 50256, 99, 50256, 100, 50256, 101, 50256]


def test_validation_and_probe_are_fixed_seed_samples(tmp_path):
    kwargs = dict(train_stories=10, validation_stories=4, train_probe_stories=3, smoke_allow_small=True, tokenizer=TinyTokenizer())
    paths = [data.prepare_from_records((f"t{i}" for i in range(20)), (f"v{i}" for i in range(20)), tmp_path / str(seed), seed=seed, **kwargs) for seed in [42, 7]]
    assert (paths[0].parent / "validation.jsonl").read_bytes() != (paths[1].parent / "validation.jsonl").read_bytes()
    assert (paths[0].parent / "train_probe.jsonl").read_bytes() != (paths[1].parent / "train_probe.jsonl").read_bytes()


def test_small_training_requires_explicit_smoke_mode(tmp_path):
    with pytest.raises(ValueError, match="100,?000|100000"):
        data.prepare_from_records(["a"], ["v"], tmp_path, train_stories=1, tokenizer=TinyTokenizer())


def test_requested_training_count_cannot_silently_use_exhausted_source(tmp_path):
    with pytest.raises(ValueError, match="train"):
        data.prepare_from_records(["a", "a"], ["v"], tmp_path, train_stories=2, validation_stories=1, smoke_allow_small=True, tokenizer=TinyTokenizer())


def test_local_jsonl_preparation_does_not_require_huggingface(tmp_path):
    train = tmp_path / "source_train.jsonl"
    val = tmp_path / "source_validation.jsonl"
    train.write_text('{"text":"abc"}\n{"story":"def"}\n', encoding="utf-8")
    val.write_text('{"text":"xyz"}\n', encoding="utf-8")
    manifest = data.prepare_tinystories(tmp_path / "result", train_stories=2, validation_stories=1, train_probe_stories=1, smoke_allow_small=True, tokenizer=TinyTokenizer(), local_train_jsonl=train, local_validation_jsonl=val)
    result = json.loads(manifest.read_text())
    assert result["splits"]["train"]["stories"] == 2
    assert result["revision"] == "local"


def test_audit_jsonl_hashes_are_bound_into_manifest(tmp_path):
    manifest_path = build_records(tmp_path / "prepared")
    manifest = json.loads(manifest_path.read_text())
    for name in ("validation", "train_probe"):
        split = manifest["splits"][name]
        assert split["jsonl"] == f"{name}.jsonl"
        audit_path = manifest_path.parent / split["jsonl"]
        original_hash = hashlib.sha256(audit_path.read_bytes()).hexdigest()
        assert split["jsonl_sha256"] == original_hash
        audit_path.write_text('{"text":"tampered document"}\n', encoding="utf-8")
        assert hashlib.sha256(audit_path.read_bytes()).hexdigest() != split["jsonl_sha256"]
    recorded_hash = manifest.pop("data_hash")
    assert hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == recorded_hash
    manifest["splits"]["validation"]["jsonl_sha256"] = "0" * 64
    assert hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest() != recorded_hash


def test_publication_copies_out_of_private_staging(tmp_path):
    stage = tmp_path / "private"
    output = tmp_path / "published"
    stage.mkdir()
    output.mkdir()
    (stage / "train.bin").write_bytes(b"packed data")
    (stage / "manifest.json").write_text("{}", encoding="utf-8")
    data._publish_files(stage, output, ("train.bin", "manifest.json"))
    assert (output / "train.bin").read_bytes() == b"packed data"
    # Copying retains the private original; moving it would retain its ACL too.
    assert (stage / "train.bin").read_bytes() == b"packed data"
    assert (stage / "manifest.json").read_text() == "{}"
    assert sorted(path.name for path in output.iterdir()) == ["manifest.json", "train.bin"]


def test_failed_publication_cleans_partial_copy_and_keeps_manifest_unpublished(tmp_path, monkeypatch):
    stage = tmp_path / "private"
    output = tmp_path / "published"
    stage.mkdir()
    output.mkdir()
    (stage / "train.bin").write_bytes(b"packed data")
    (stage / "manifest.json").write_text("{}", encoding="utf-8")

    def interrupted_copy(source, destination):
        Path(destination).write_bytes(b"partial")
        raise OSError("interrupted disk write")

    monkeypatch.setattr(shutil, "copyfile", interrupted_copy)
    with pytest.raises(OSError, match="interrupted"):
        data._publish_files(stage, output, ("train.bin", "manifest.json"))
    assert list(output.iterdir()) == []
