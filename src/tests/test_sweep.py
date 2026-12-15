"""Distillation variants in the fused head loss, and the resumable LR/distillation sweep runner."""
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml

from src.tests.test_resume_robust import base, with_output  # noqa: F401  (module fixture)
from src.training.losses import fused_kl_ce, teacher_log_probs
from src.training.sweep import run_sweep, set_dotted, variant_config
from src.training.distill import run_stage


def reference_kd(hidden, weight, labels, teacher_logits, kl_coef, ce_coef, temperature, topk):
    logits = hidden.reshape(-1, hidden.shape[-1]) @ weight.T
    y = labels.reshape(-1)
    mask = y != -100
    ce = F.cross_entropy(logits[mask], y[mask], reduction='sum')
    lt = F.log_softmax(teacher_logits / temperature, -1)
    if topk:
        values, index = lt.topk(topk, -1)
        pt = torch.zeros_like(lt).scatter(-1, index, F.softmax(values, -1))
    else:
        pt = lt.exp()
    log_ps = F.log_softmax(logits / temperature, -1)
    kl_rows = (pt * (torch.where(pt > 0, pt.log(), torch.zeros_like(pt)) - log_ps)).sum(-1)
    kl = kl_rows[mask].sum() * temperature ** 2
    return kl_coef * kl + ce_coef * ce, ce, kl


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
@pytest.mark.parametrize('temperature,topk', [(2.0, 0), (1.0, 5), (1.5, 7)])
def test_fused_distillation_variants_match_autograd(device, temperature, topk):
    torch.manual_seed(0)
    hidden = torch.randn(3, 7, 16, device=device, requires_grad=True)
    weight = torch.randn(50, 16, device=device, requires_grad=True)
    teacher_hidden, teacher_weight = torch.randn(3, 7, 12, device=device), torch.randn(50, 12, device=device)
    labels = torch.randint(0, 50, (3, 7), device=device); labels[2, 5:] = -100
    targets = teacher_log_probs(teacher_hidden, teacher_weight, chunk=5)
    reference, ce, kl = reference_kd(hidden, weight, labels, targets.logits.float(), 0.3, 0.7, temperature, topk)
    expected = torch.autograd.grad(reference, (hidden, weight))
    loss, ce2, kl2 = fused_kl_ce(hidden, weight, labels, targets, 0.3, 0.7, chunk=4, temperature=temperature, topk=topk)
    actual = torch.autograd.grad(loss, (hidden, weight))
    torch.testing.assert_close(loss, reference, atol=1e-4, rtol=1e-5)
    torch.testing.assert_close((ce2, kl2), (ce.detach(), kl.detach()), atol=1e-4, rtol=1e-5)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)


def test_default_variant_is_the_original_kernel():
    torch.manual_seed(1)
    hidden, weight = torch.randn(2, 5, 8), torch.randn(30, 8)
    labels = torch.randint(0, 30, (2, 5))
    targets = teacher_log_probs(torch.randn(2, 5, 6), torch.randn(30, 6))
    plain = fused_kl_ce(hidden, weight, labels, targets, 0.5, 0.2, chunk=3)
    explicit = fused_kl_ce(hidden, weight, labels, targets, 0.5, 0.2, chunk=3, temperature=1.0, topk=0)
    assert all(torch.equal(a, b) for a, b in zip(plain, explicit))
    with pytest.raises(ValueError):
        fused_kl_ce(hidden, weight, labels, targets, temperature=0.0)


def test_variant_config_applies_overrides_and_sweep_defaults(base):  # noqa: F811
    _, config, _ = base
    built = variant_config(config, Path('/tmp/x'), 256, {'stages.2.lr': 1e-3, 'train.lr_scale': None})
    assert built['stages'][2]['lr'] == 1e-3 and built['stages'][2]['tokens'] == 256
    assert built['hub']['enabled'] is False and built['data']['start_fresh'] is True
    assert built['run']['output_dir'] == '/tmp/x' and config['run']['output_dir'] != '/tmp/x'   # base untouched
    nested = {}
    set_dotted(nested, 'a.2.b', 1)
    assert nested == {'a': {2: {'b': 1}}}


def test_sweep_runs_phases_from_one_checkpoint_resumes_and_writes_best(base, tmp_path):  # noqa: F811
    _, config, teachers = base
    trained = with_output(config, tmp_path / 'trained')
    run_stage(trained, 2, teachers=teachers)
    base_path = tmp_path / 'base.yaml'
    base_path.write_text(yaml.safe_dump(dict(trained, hub={'repo_id': 'unused/repo', 'path_prefix': 'grow'}),
                                        sort_keys=False))
    spec = {'base_config': str(base_path), 'init': str(Path(trained['run']['output_dir']) / 'stage2' / 'final.pt'),
            'output_dir': str(tmp_path / 'sweep'), 'tokens': 256,
            'phases': [{'name': 'lr', 'variants': [{'name': 'a', 'overrides': {'stages.2.lr': 1e-4}},
                                                   {'name': 'b', 'overrides': {'stages.2.lr': 3e-3}}]},
                       {'name': 'distill', 'from_best': True,
                        'variants': [{'name': 'top5', 'overrides': {'train.kd_topk': 5}}]}]}
    calls = []

    def runner(name, cfg, init, output):           # real training in-process (CPU) instead of a subprocess
        calls.append(name)
        if not (output / 'stage2' / 'final.pt').exists():
            run_stage(cfg, 2, init=str(init), teachers=teachers)
        from src.training.sweep import final_eval
        return {'name': name, 'status': 'done', **final_eval(output)}

    result = run_sweep(spec, runner=runner)
    summary = json.loads((tmp_path / 'sweep' / 'summary.json').read_text())
    assert [r['name'] for r in summary] == ['a', 'b', 'top5'] and calls == ['a', 'b', 'top5']
    lr_best = min(summary[:2], key=lambda r: r['val_ce_iters8'])
    assert summary[2]['overrides'] == {**lr_best['overrides'], 'train.kd_topk': 5}       # stacked on the winner
    best = yaml.safe_load(Path(result['best_config']).read_text())
    winner = min(summary, key=lambda r: r['val_ce_iters8'])
    assert result['best'] == winner['name'] and best['hub']['path_prefix'] == f"grow_{winner['name']}"
    assert best['run']['output_dir'].endswith('_' + winner['name'])
    assert (tmp_path / 'sweep' / 'init.pt').exists() and 'sha256' in json.loads((tmp_path / 'sweep' / 'init.json').read_text())
    assert '| lr | a | done |' in (tmp_path / 'sweep' / 'summary.md').read_text()
    log = [json.loads(l) for l in (tmp_path / 'sweep/lr/a/logs/stage2.jsonl').read_text().splitlines()]
    assert not any(r['event'] == 'data_switch' for r in log)          # same manifest: cursor carried over
    calls.clear()
    run_sweep(spec, runner=runner)                                    # resumable: finished variants are reused
    assert len(json.loads((tmp_path / 'sweep' / 'summary.json').read_text())) == 3


def test_run_variant_trains_in_a_subprocess_and_skips_when_done(base, tmp_path):  # noqa: F811
    from src.training.sweep import run_variant
    _, config, teachers = base
    trained = with_output(config, tmp_path / 'trained')
    run_stage(trained, 2, teachers=teachers)
    init = Path(trained['run']['output_dir']) / 'stage2' / 'final.pt'
    output = tmp_path / 'variant'
    cfg = variant_config(trained, output, 256, {'stages.2.lr': 1e-3, 'train.temperature': 2.0})
    result = run_variant('v', cfg, init, output)
    assert result['status'] == 'done' and 'val_ce_iters8' in result, (output / 'train.out').read_text()[-2000:]
    first = (output / 'stage2' / 'final.pt').stat().st_mtime
    assert run_variant('v', cfg, init, output)['status'] == 'done'
    assert (output / 'stage2' / 'final.pt').stat().st_mtime == first             # not retrained


def test_changed_settings_retrain_a_variant_and_keep_the_old_run(base, tmp_path):  # noqa: F811
    from src.training.sweep import run_variant
    _, config, teachers = base
    trained = with_output(config, tmp_path / 'trained')
    run_stage(trained, 2, teachers=teachers)
    init = Path(trained['run']['output_dir']) / 'stage2' / 'final.pt'
    output = tmp_path / 'variant'
    assert run_variant('v', variant_config(trained, output, 256, {'stages.2.lr': 1e-3}), init, output)['status'] == 'done'
    changed = variant_config(trained, output, 256, {'stages.2.lr': 3e-4})
    assert run_variant('v', changed, init, output)['status'] == 'done'
    assert yaml.safe_load((output / 'config.yaml').read_text())['stages'][2]['lr'] == 3e-4
    stale = list(tmp_path.glob('variant.stale-*'))
    assert len(stale) == 1 and (stale[0] / 'stage2' / 'final.pt').exists()
