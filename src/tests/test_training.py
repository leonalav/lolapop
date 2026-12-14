"""WP6 trainer on CPU: every stage runs, exact resume, chunked KL, schedules, FD Jacobian."""
import random

import pytest
import torch
import torch.nn.functional as F

from src.data.dataset import prepare_stream
from src.training import schedule
from src.training.distill import run_stage, stage_settings
from src.training.losses import jacobian_fd, kl_ce_sums
from src.models.equilibrium import EQConfig, EquilibriumLM, jacobian_penalty

pytest.importorskip('transformers')


@pytest.fixture(scope='module')
def smoke_config(tmp_path_factory):
    from src.tests.test_data import CORPUS, make_tokenizer
    root = tmp_path_factory.mktemp('smoke')
    tokenizer = make_tokenizer(root / 'tok', vocab_size=300)
    records = [f'document {i}: ' + ' '.join(CORPUS[(i + j) % len(CORPUS)] for j in range(6)) for i in range(400)]
    manifest = prepare_stream(records, root / 'data', tokenizer, seq_len=32, train_tokens=None,
                              validation_documents=20, train_probe_documents=20)
    train = dict(device='cpu', precision='fp32', micro_batch=2, seq_len=32, tokens_per_step=128, kl_chunk=40,
                 eval_interval_steps=1000, eval_sequences=4, log_interval_steps=1, checkpoint_minutes=1e9)
    stages = {1: {'tokens': 640}, 2: {'tokens': 640, 'solve_max': 2, 'gamma_every': 2, 'gamma_start_fraction': 0.0},
              3: {'tokens': 640, 'solve_max': 2}}
    return {'run': {'output_dir': str(root / 'out')}, 'data': {'manifest': str(manifest)},
            'model': {'init': 'tiny-random'}, 'teacher': {'donor': 'tiny-random', 'logits': 'tiny-random'},
            'train': train, 'stages': stages}


def test_all_three_stages_run_and_chain(smoke_config):
    teachers = {}
    trainer, final = run_stage(smoke_config, 1, teachers=teachers)
    assert final is not None and set(final['heldout_nmse']) == {'0', '1', '2', '3', '4', '5'}
    assert trainer.step == 5 and trainer.tokens == 640
    frozen = [n for n, p in trainer.model.named_parameters() if not p.requires_grad]
    assert frozen and all('.mix.' not in n for n in frozen)
    cursor = trainer.data.cursor
    trainer2, final2 = run_stage(smoke_config, 2, teachers=teachers)
    assert trainer2.data.cursor == cursor + 20  # continues the stage-1 data cursor
    assert {'val_ce_iters1', 'val_ce_iters8', 'gap'} <= set(final2)
    assert all(p.requires_grad for p in trainer2.model.parameters())
    trainer3, final3 = run_stage(smoke_config, 3, teachers=teachers)
    assert set(final3['spike_rates']) == {f'{g}.{i}' for g in ('prelude', 'core', 'coda') for i in (0, 1)}
    assert all(b.ffn.gate.quantize for _, b in trainer3.model.named_blocks())


def test_resume_mid_stage_gives_identical_next_step(smoke_config, tmp_path):
    config = dict(smoke_config, run={'output_dir': str(tmp_path / 'resume')})
    teachers = {}
    trainer, _ = run_stage(config, 1, teachers=teachers)
    trainer_a, _ = run_stage(config, 2, max_steps=2, teachers=teachers)
    path = trainer_a.save('latest.pt')
    expected = trainer_a.train_step()
    trainer_b, _ = run_stage(config, 2, resume=str(path), max_steps=0, teachers=teachers)
    assert trainer_b.step == 2
    actual = trainer_b.train_step()
    assert actual['n_solve'] == expected['n_solve'] and actual['jacobian_step'] == expected['jacobian_step']
    assert actual['loss'] == pytest.approx(expected['loss'], rel=1e-6, abs=1e-7)


def test_chunked_kl_equals_unchunked():
    torch.manual_seed(0)
    hidden = torch.randn(3, 7, 16, requires_grad=True)
    weight = torch.randn(50, 16, requires_grad=True)
    teacher_hidden, teacher_weight = torch.randn(3, 7, 12), torch.randn(50, 12)
    labels = torch.randint(0, 50, (3, 7)); labels[2, 5:] = -100
    ce, kl = kl_ce_sums(hidden, weight, labels, teacher_hidden, teacher_weight, chunk=4)
    logits = (hidden @ weight.T).reshape(-1, 50)
    teacher = (teacher_hidden @ teacher_weight.T).reshape(-1, 50)
    mask = labels.reshape(-1) != -100
    kl_ref = F.kl_div(F.log_softmax(logits, -1)[mask], F.log_softmax(teacher, -1)[mask], log_target=True,
                      reduction='sum')
    ce_ref = F.cross_entropy(logits, labels.reshape(-1), ignore_index=-100, reduction='sum')
    torch.testing.assert_close(kl, kl_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ce, ce_ref, atol=1e-5, rtol=1e-5)
    grads = torch.autograd.grad(kl + ce, (hidden, weight))
    grads_ref = torch.autograd.grad(kl_ref + ce_ref, (hidden, weight))
    for a, b in zip(grads, grads_ref):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_schedules_at_given_token_counts():
    assert schedule.solve_upper(0, 1000, 8, 0.5) == 0
    assert schedule.solve_upper(250, 1000, 8, 0.5) == 4
    assert schedule.solve_upper(500, 1000, 8, 0.5) == 8 == schedule.solve_upper(900, 1000, 8, 0.5)
    rng = random.Random(0)
    assert all(schedule.sample_n_solve(250, 1000, 8, 0.5, rng) <= 4 for _ in range(200))
    assert schedule.gamma_at(199, 1000, 0.2, 0.5) == 0 and schedule.gamma_at(200, 1000, 0.2, 0.5) == 0.5
    assert schedule.gamma_at(500, 1000, 0.2, 0.5, boosted=1.0) == 1.0
    assert schedule.residual_rising([.1, .2, .3]) and not schedule.residual_rising([.3, .2, .3])
    phases = [['coda'], ['coda', 'core'], ['coda', 'core', 'prelude']]
    assert schedule.spike_phase(0, 900, phases) == ['coda']
    assert schedule.spike_phase(300, 900, phases) == ['coda', 'core']
    assert schedule.spike_phase(899, 900, phases) == ['coda', 'core', 'prelude']
    assert schedule.lr_at(0, 1000, 1.0, 0.05) == pytest.approx(1 / 50)
    assert schedule.lr_at(50, 1000, 1.0, 0.05) == pytest.approx(1.0)
    assert schedule.lr_at(1000, 1000, 1.0, 0.05) == pytest.approx(0.1)


def test_finite_difference_jacobian_matches_exact_jvp():
    torch.manual_seed(0)
    model = EquilibriumLM(EQConfig(vocab_size=50, d_model=16, num_heads=2, d_ff=24)).eval()
    out = model(torch.randint(0, 50, (1, 5)), n_solve=2, grad_steps=1)
    y, z = (t.detach() for t in out['u'])
    x = out['x']
    torch.manual_seed(1)
    fd = jacobian_fd(model, (y, z), x, relative_step=1e-3)
    torch.manual_seed(1)
    ey, ez = torch.randn_like(y), torch.randn_like(z)
    _, (jy, jz) = torch.func.jvp(lambda a, b: model.phi(a, b, x)[:2], (y, z), (ey, ez))
    exact = (jy.pow(2).sum() + jz.pow(2).sum()) / (jy.numel() + jz.numel())
    torch.testing.assert_close(fd, exact, rtol=2e-2, atol=1e-6)
    # Same expectation as the VJP (Hutchinson) form used on CPU.
    samples = torch.stack([jacobian_penalty(model, (y, z), x).detach() for _ in range(300)]).mean()
    fd_mean = torch.stack([jacobian_fd(model, (y, z), x, 1e-3).detach() for _ in range(300)]).mean()
    torch.testing.assert_close(samples, fd_mean, rtol=0.1, atol=1e-6)


def test_stage_settings_reject_bad_accumulation(smoke_config):
    config = dict(smoke_config, train=dict(smoke_config['train'], tokens_per_step=100))
    with pytest.raises(ValueError, match='multiple'):
        stage_settings(config, 2)


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_fused_head_matches_reference_loss_and_gradients(device):
    from src.training.losses import fused_kl_ce, teacher_log_probs
    torch.manual_seed(0)
    hidden = torch.randn(3, 7, 16, device=device, requires_grad=True)
    weight = torch.randn(50, 16, device=device, requires_grad=True)
    teacher_hidden, teacher_weight = torch.randn(3, 7, 12, device=device), torch.randn(50, 12, device=device)
    labels = torch.randint(0, 50, (3, 7), device=device); labels[2, 5:] = -100
    ce, kl = kl_ce_sums(hidden, weight, labels, teacher_hidden, teacher_weight, chunk=4)
    reference = 0.3 * kl + 0.7 * ce
    expected = torch.autograd.grad(reference, (hidden, weight))
    targets = teacher_log_probs(teacher_hidden, teacher_weight, chunk=5)
    torch.testing.assert_close(targets.log_probs(), F.log_softmax(teacher_hidden.reshape(-1, 12) @ teacher_weight.T, -1))
    loss, ce2, kl2 = fused_kl_ce(hidden, weight, labels, targets, 0.3, 0.7, chunk=4)
    actual = torch.autograd.grad(2.0 * loss, (hidden, weight))
    torch.testing.assert_close(loss, reference, atol=1e-4, rtol=1e-5)
    torch.testing.assert_close((ce2, kl2), (ce.detach(), kl.detach()), atol=1e-4, rtol=1e-5)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, 2.0 * b, atol=1e-5, rtol=1e-4)
