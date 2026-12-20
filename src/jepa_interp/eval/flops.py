"""Analytic inference FLOPs: 2 per parameter and token, with a K/V cache."""


def inference_flops(arm: str, n_params: int, prompt_len: int, gen_len: int, *, l_x_frac: float = 1.0,
                    pred_params: int = 0, k: int = 0, m: int = 16) -> float:
    if arm in ('direct', 'cot'):
        return 2.0 * n_params * (prompt_len + gen_len)
    if arm != 'latent':
        raise ValueError(f'unknown arm {arm!r}')
    return (2.0 * n_params * l_x_frac * prompt_len + 2.0 * pred_params * k * (m + prompt_len)
            + 2.0 * n_params * (m + gen_len))
