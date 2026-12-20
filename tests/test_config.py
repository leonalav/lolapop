import pytest

from jepa_interp.config import load_config

BASE = "model_id: some/model\nlora_r: 16\ntrain:\n  lr: 0.001\n  batch_size: 4\n"


def write(tmp_path, arm):
    (tmp_path / 'base.yaml').write_text(BASE)
    (tmp_path / 'arm.yaml').write_text('defaults: base.yaml\n' + arm)
    return str(tmp_path / 'arm.yaml')


def test_load_merges_base(tmp_path):
    config = load_config(write(tmp_path, 'lora_r: 64\ntrain:\n  batch_size: 8\n'))
    assert (config.model_id, config.lora_r) == ('some/model', 64)
    assert (config.train.lr, config.train.batch_size) == (0.001, 8)


@pytest.mark.parametrize('arm', ['lora_rank: 8\n', 'train:\n  learning_rate: 1\n'])
def test_missing_key_raises(tmp_path, arm):
    with pytest.raises(KeyError):
        load_config(write(tmp_path, arm))
