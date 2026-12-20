from pathlib import Path

import pytest
import torch

from jepa_interp.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / 'configs'


def pytest_collection_modifyitems(items):
    if not torch.cuda.is_available():
        for item in items:
            if 'gpu' in item.keywords:
                item.add_marker(pytest.mark.skip(reason='needs a GPU'))


@pytest.fixture(scope='session')
def config():
    return load_config(str(CONFIGS / 'smoke.yaml'))


@pytest.fixture(scope='session')
def tokenizer(config):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(config.model_id, revision=config.model_revision)


@pytest.fixture(scope='session')
def built(config, tokenizer, tmp_path_factory):
    """The smoke-sized dataset, built once."""
    from dataclasses import replace
    from jepa_interp.data.build import build
    config = replace(config, data_dir=str(tmp_path_factory.mktemp('programs')))
    build(config, tokenizer, workers=4)
    return config
