import torch

from jepa_interp.models.predictor import Predictor, jepa_loss


def inputs(b=3, t=20):
    torch.manual_seed(0)
    mask = torch.ones(b, t)
    mask[0, 12:] = 0
    return torch.randn(b, t, 512), mask


def test_predictor_shapes():
    model, (ctx, mask) = Predictor(512, m=16, d_out=1024), inputs()
    assert model(ctx, mask, 3).shape == (3, 16, 1024)
    outs = model(ctx, mask, 5, return_all=True)
    assert len(outs) == 5 and torch.allclose(outs[2], model(ctx, mask, 3), atol=1e-5)


def test_predictor_finite_at_k16():
    model, (ctx, mask) = Predictor(512, m=16, d_out=1024), inputs()
    outs = model(10 * ctx, mask, 16, return_all=True)
    assert all(o.isfinite().all() for o in outs) and outs[-1].norm() < 10 * outs[0].norm()


def test_weights_shared_across_k():
    model, (ctx, mask) = Predictor(512, m=16, d_out=1024), inputs()
    sizes = set()
    for k in (1, 8):
        model.zero_grad(set_to_none=True)
        model(ctx, mask, k).sum().backward()
        sizes.add(sum(p.numel() for p in model.parameters() if p.grad is not None))
    assert sizes == {sum(p.numel() for p in model.parameters())}


def test_padding_is_ignored():
    model, (ctx, mask) = Predictor(512, m=4, d_out=64).eval(), inputs()
    changed = ctx.clone()
    changed[0, 12:] = 99
    assert torch.allclose(model(ctx, mask, 4), model(changed, mask, 4), atol=1e-5)


def test_jepa_loss_zero_on_identity():
    t, mask = torch.randn(2, 16, 64), torch.ones(2, 16)
    assert jepa_loss(t, t, mask) < 1e-5
    mask[:, 3:] = 0
    other = t.clone()
    other[:, 3:] = 0
    assert jepa_loss(other, t, mask) < 1e-5 and jepa_loss(5 * t, t, mask) < 1e-5 and jepa_loss(-t, t, mask) > 1.9
