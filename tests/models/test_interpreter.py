from dataclasses import replace
import inspect

import pytest
import torch

from jepa_interp.data.build import read_split
from jepa_interp.models.backbone import load_backbone
from jepa_interp.models.interpreter import SUFFIX, Interpreter
from jepa_interp.train.interp import train

pytestmark = pytest.mark.gpu


def test_interpreter_input_has_no_program_tokens(config):
    assert list(inspect.signature(Interpreter.build_inputs).parameters) == ['self', 'S', 'S_mask']
    model, tok = load_backbone(config)
    interpreter = Interpreter(model, tok, 1024)
    S, mask = torch.randn(3, 16, 1024, device='cuda'), torch.ones(3, 16, device='cuda')
    embeds, attention = interpreter.build_inputs(S, mask)
    suffix = tok(SUFFIX)['input_ids']
    assert embeds.shape == (3, 16 + len(suffix), 1024) and attention.shape == embeds.shape[:2]
    assert torch.equal(embeds[0, 16:], interpreter.embed(torch.tensor(suffix, device='cuda')))
    assert torch.allclose(embeds, interpreter.build_inputs(7 * S, mask)[0], atol=1e-2)      # scale is ignored


def test_overfit_tiny_autoencode(built, tmp_path):
    seen, examples = set(), []
    for e in read_split(built.data_dir, 'train'):
        if e.answer_str not in seen and len(examples) < 32:
            seen.add(e.answer_str)
            examples.append(e)
    config = replace(built, train=replace(built.train, batch_size=32, epochs=200, max_steps=200, lr=1e-3))
    assert train(config, 'slots', 12, examples, examples, tmp_path)['em'] == 100
