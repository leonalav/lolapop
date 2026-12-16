"""WP1: donor tokenizer wrapper and tokenizer-agnostic packed data."""
import json
from pathlib import Path

import numpy as np
import pytest

from src.data.dataset import BinaryDataset, load_manifest, manifest_dtype, parse_count, prepare_from_records, prepare_stream
from src.data.tokenizer import DonorTokenizer

CORPUS = ['the cat sat on the mat', 'a dog ran in the park', 'birds sing in the morning light',
          'educational text about photosynthesis and plants', 'numbers like 12 and 345 appear']


def make_tokenizer(directory, vocab_size=300, eos=0):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=['<|endoftext|>'],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tokenizer.train_from_iterator(CORPUS * 20, trainer)
    directory.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(directory / 'tokenizer.json'))
    (directory / 'config.json').write_text(json.dumps(
        {'eos_token_id': eos, 'bos_token_id': eos, 'vocab_size': vocab_size}))
    return DonorTokenizer(directory)


@pytest.fixture
def tok(tmp_path):
    return make_tokenizer(tmp_path / 'tok')


def docs(n, prefix='doc'):
    return [f'{prefix} {i}: ' + CORPUS[i % len(CORPUS)] for i in range(n)]


def test_round_trip_and_ids_read_from_config(tok):
    for text in CORPUS + ['unseen wörds ✓ 2026']:
        assert tok.decode(tok.encode(text)) == text
    assert (tok.eos_id, tok.bos_id, tok.vocab_size) == (0, 0, 300)
    assert tok.encode('x').dtype == np.uint16


def test_literal_special_token_text_is_not_a_boundary(tok):
    ids = tok.encode('before <|endoftext|> after')
    assert tok.eos_id not in ids.tolist()
    assert tok.decode(ids) == 'before <|endoftext|> after'


def test_vocab_over_uint16_packs_uint32(tmp_path):
    directory = tmp_path / 'big'
    make_tokenizer(directory, vocab_size=300)
    # Nested text_config and no BOS, as in Qwen3.5's config.json
    (directory / 'config.json').write_text(json.dumps({'text_config': {'eos_token_id': 69999, 'vocab_size': 70000}}))
    tok = DonorTokenizer(directory)
    assert (tok.eos_id, tok.bos_id, tok.encode('x').dtype) == (69999, 69999, np.uint32)
    path = prepare_stream(docs(60), tmp_path / 'out', tok, seq_len=16, train_tokens=None,
                          validation_documents=5, train_probe_documents=5)
    manifest = load_manifest(path)
    assert manifest['format'] == 'packed-uint32-le-v2' and manifest_dtype(manifest) == '<u4'
    train = np.fromfile(tmp_path / 'out' / 'train.bin', dtype='<u4')
    assert train[-1] == 69999 and len(train) == manifest['splits']['train']['tokens']
    inputs, labels = BinaryDataset(tmp_path / 'out' / 'train.bin', 16, 69999, dtype='<u4')[0]
    assert inputs.tolist() == train[:16].tolist() and labels.tolist() == train[1:17].tolist()


def test_eos_appended_once_per_document_and_windows(tok, tmp_path):
    records = docs(40)
    manifest_path = prepare_stream(records, tmp_path / 'out', tok, seq_len=16, train_tokens=None,
                                   validation_documents=5, train_probe_documents=4)
    manifest = load_manifest(manifest_path)
    train = np.fromfile(tmp_path / 'out' / 'train.bin', dtype='<u2')
    assert manifest['splits']['train']['documents'] == 35
    assert int((train == tok.eos_id).sum()) == 35 and train[-1] == tok.eos_id
    expected = np.concatenate([np.append(tok.encode(t), tok.eos_id) for t in records[5:]])
    np.testing.assert_array_equal(train, expected)
    dataset = BinaryDataset(tmp_path / 'out' / 'train.bin', seq_len=16, pad_id=tok.eos_id)
    labels = np.concatenate([dataset[i][1].numpy() for i in range(len(dataset))])
    real = labels[labels != -100]
    np.testing.assert_array_equal(real, train[1:])  # every real next-token label exactly once
    assert (labels == -100).sum() < 16


def test_no_validation_text_in_train_and_duplicates_dropped(tok, tmp_path):
    records = docs(30)
    records = records[:10] + records[:3] + records[10:]  # exact repeats of held-out docs
    path = prepare_stream(records, tmp_path / 'out', tok, seq_len=16, train_tokens=None,
                          validation_documents=6, train_probe_documents=3)
    manifest = load_manifest(path)
    validation = [json.loads(l)['text'] for l in (tmp_path / 'out' / 'validation.jsonl').read_text().splitlines()]
    assert validation == records[:6]
    assert manifest['duplicates_dropped'] == 3
    train = np.fromfile(tmp_path / 'out' / 'train.bin', dtype='<u2').tobytes()
    for text in validation:
        assert np.append(tok.encode(text), tok.eos_id).astype('<u2').tobytes() not in train
    probe = [json.loads(l)['text'] for l in (tmp_path / 'out' / 'train_probe.jsonl').read_text().splitlines()]
    assert len(probe) == 3 and not set(probe) & set(validation)


def test_token_cap_and_manifest_hash_stable(tok, tmp_path):
    hashes = []
    for run in ('a', 'b'):
        path = prepare_stream(docs(60), tmp_path / run, tok, seq_len=16, train_tokens=50,
                              validation_documents=4, train_probe_documents=2, seed=7)
        manifest = load_manifest(path)
        assert manifest['splits']['train']['tokens'] >= 50
        hashes.append(manifest['data_hash'])
    assert hashes[0] == hashes[1]


def test_manifest_tamper_detected(tok, tmp_path):
    path = prepare_stream(docs(20), tmp_path / 'o', tok, seq_len=8, train_tokens=None,
                          validation_documents=3, train_probe_documents=2)
    with (tmp_path / 'o' / 'train.bin').open('r+b') as f:
        f.write(b'\x01\x00')
    with pytest.raises(ValueError, match='checksum'):
        load_manifest(path)


def test_two_split_preparation_excludes_validation(tok, tmp_path):
    validation, train = docs(8, 'val'), docs(20, 'tr') + docs(8, 'val')
    path = prepare_from_records(train, validation, tmp_path / 'o', tok, seq_len=8,
                                validation_documents=4, train_probe_documents=2)
    assert load_manifest(path)['splits']['train']['documents'] == 20


def test_parse_count():
    assert parse_count('20M') == 20_000_000 and parse_count('1.2B') == 1_200_000_000
    assert parse_count('5000') == 5000 and parse_count('2k') == 2000


def test_real_donor_tokenizer_if_cached():
    try:
        from huggingface_hub import try_to_load_from_cache
        from src.data.tokenizer import DONOR_REPO
        files = [try_to_load_from_cache(DONOR_REPO, f) for f in ('tokenizer.json', 'config.json')]
    except Exception:
        files = [None]
    if not all(isinstance(f, str) for f in files):
        pytest.skip('SmolLM2 tokenizer not in the local HF cache')
    tok = DonorTokenizer(Path(files[0]).parent)
    assert (tok.eos_id, tok.vocab_size) == (0, 49152)
    text = 'Photosynthesis converts light energy into chemical energy.'
    assert tok.decode(tok.encode(text)) == text
