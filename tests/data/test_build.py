from collections import Counter

from jepa_interp.data.build import audit, read_split

SPLITS = ['train', 'val_D1', 'val_D2', 'val_D3', 'test_D1', 'test_D2', 'test_D3', 'test_D4']


def test_splits_disjoint_under_normalized_hash(built):
    owners = Counter(h for s in SPLITS for h in {e.nhash for e in read_split(built.data_dir, s)})
    assert max(owners.values()) == 1


def test_split_sizes_and_unique(built):
    for s in SPLITS:
        examples = read_split(built.data_dir, s)
        assert len(examples) == (3 * built.n_train if s == 'train' else 32)
        assert len({e.nhash for e in examples}) == len(examples)


def test_trace_token_cap(built, tokenizer):
    for s in SPLITS[:-1]:
        for e in read_split(built.data_dir, s):
            assert len(tokenizer(e.trace_str)['input_ids']) <= 300
            assert len(tokenizer(e.answer_str)['input_ids']) <= 16


def test_audit(built):
    result = audit(built, 100)
    assert result['agree'] == result['audited'] == 100 and result['hashes_in_two_splits'] == 0
