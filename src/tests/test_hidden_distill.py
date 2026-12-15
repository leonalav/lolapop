"""Layer-wise (hidden-state) distillation in stage 2: matched blocks, scale-free loss, logging."""
import json
from pathlib import Path

import torch

from src.tests.test_resume_robust import base, with_output  # noqa: F401  (module fixture)
from src.training.distill import hidden_match_loss, run_stage


def test_hidden_match_loss_is_scale_free_and_positive_for_different_directions():
    torch.manual_seed(0)
    target = torch.randn(2, 5, 8) * torch.tensor([1., 1, 1, 1, 1, 1, 1, 200.])   # one massive channel
    assert float(hidden_match_loss(3.7 * target, target)) < 1e-10                 # same direction, any scale
    assert float(hidden_match_loss(torch.randn(2, 5, 8), target)) > 0.1
    student = torch.randn(2, 5, 8, requires_grad=True)
    hidden_match_loss(student, target).backward()
    assert torch.isfinite(student.grad).all() and student.grad.abs().sum() > 0


def test_stage2_matches_prelude_and_coda_blocks_to_the_donor(base, tmp_path):  # noqa: F811
    _, config, teachers = base
    run = with_output(config, tmp_path / 'hidden', lambda_hidden=0.5)
    trainer, result = run_stage(run, 2, teachers=teachers)
    assert result is not None
    # tiny layer map: prelude [0, 1], core [2, 3], coda [4, 5]; the iterated core is not matched
    assert trainer.hidden_targets == {'prelude.0': 1, 'prelude.1': 2, 'coda.0': 5, 'coda.1': 6}
    log = [json.loads(l) for l in (tmp_path / 'hidden/logs/stage2.jsonl').read_text().splitlines()]
    values = [r['hidden'] for r in log if r['event'] == 'train']
    assert values and all(v == v and v > 0 for v in values)


def test_hidden_distillation_is_off_by_default(base, tmp_path):  # noqa: F811
    _, config, teachers = base
    trainer, _ = run_stage(with_output(config, tmp_path / 'plain'), 2, teachers=teachers, max_steps=1)
    assert trainer.hidden_targets == {}
    log = [json.loads(l) for l in (tmp_path / 'plain/logs/stage2.jsonl').read_text().splitlines()]
    assert all('hidden' not in r for r in log if r['event'] == 'train')
