"""Numerical comparison and acceptance gates must report missing evidence."""
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_eos_loader_caps_real_documents_without_inventing_endings(tmp_path):
    from training.assessment import document_examples
    path = tmp_path / 'stories.jsonl'
    path.write_text(json.dumps({'text': 'a b c d e f g'}) + '\n' + json.dumps({'text': 'yes'}) + '\n')
    examples = document_examples(path, limit=2, max_tokens=4)
    assert len(examples[0].ids) == 4
    assert examples[0].ids[-1] != 50256
    assert examples[1].ids[-1] == 50256
    assert examples[1].valid.all()


def test_model_ce_is_token_weighted_and_keeps_eos():
    from training.assessment import model_ce
    from inference.evaluation import Example
    from models.architecture import SpikingGLATransformer
    torch.set_num_threads(1)
    torch.manual_seed(17)
    model = SpikingGLATransformer(vocab_size=31, d_model=16, d_ff=32, num_heads=2).eval()
    examples = [Example(torch.tensor([1, 2, 3]), torch.tensor([True, True, True])),
                Example(torch.tensor([4, 5, 6, 7, 8]), torch.ones(5, dtype=torch.bool))]
    result = model_ce(model, examples, K=4, head_chunk_size=2)
    with torch.no_grad():
        total = sum(torch.nn.functional.cross_entropy(model(e.ids[:-1][None], K=4)['logits'][0],
                    e.ids[1:], reduction='sum').item() for e in examples)
    assert result['tokens'] == 6
    assert result['cross_entropy'] == pytest.approx(total / 6, abs=1e-5)


def test_generalization_gate_requires_sample_size_gap_and_eos():
    from training.assessment import acceptance_gates
    sweep = [{'K':1,'train_ce':2.0,'validation_ce':2.2}, {'K':4,'train_ce':1.9,'validation_ce':2.4}]
    result = acceptance_gates(sweep, stories=500, eos_finished=8, eos_total=8)
    assert result['selected_K'] == 1 and result['drop_to_shallow'] is True
    assert result['passed'] is True
    assert acceptance_gates(sweep, stories=8, eos_finished=8, eos_total=8)['passed'] is False
    assert acceptance_gates(sweep, stories=500, eos_finished=7, eos_total=8)['passed'] is False
    sweep[0]['validation_ce'] = 3.0
    assert acceptance_gates(sweep, stories=500, eos_finished=8, eos_total=8)['passed'] is False


def test_comparison_without_cuda_is_unavailable_not_passing(tmp_path):
    if torch.cuda.is_available():
        pytest.skip('This test checks reporting on CPU-only hosts')
    from training.assessment import compare_backends
    result = compare_backends(None, [], output_path=tmp_path / 'unavailable.json')
    assert result['status'] == 'unavailable'
    assert result['passed'] is False
    assert 'CUDA' in result['reason']
    assert json.loads((tmp_path / 'unavailable.json').read_text()) == result
