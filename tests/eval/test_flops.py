from jepa_interp.eval.flops import inference_flops


def test_flops_monotone():
    assert inference_flops('cot', 100, 50, 200) > inference_flops('direct', 100, 50, 5)
    assert inference_flops('direct', 100, 50, 5) == 2 * 100 * 55
    latent = [inference_flops('latent', 100, 50, 5, l_x_frac=0.75, pred_params=10, k=k) for k in (1, 8)]
    assert latent[0] == 2 * 75 * 50 + 2 * 10 * 66 + 2 * 100 * 21 and latent[1] > latent[0]
