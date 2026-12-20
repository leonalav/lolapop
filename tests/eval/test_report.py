import json

import pytest

from jepa_interp.eval.report import BEGIN, best_latent, collect, gates, main


def results(best=66.0, val=None, tokens=4.0, curve=None):
    entry = lambda em, gen=4.0, **extra: {'em': [em], 'mean_gen_tokens': [gen], 'mean_flops': [1e9], 'wall_s': [1.0],
                                          **{k: [v] for k, v in extra.items()}}
    curve = curve or {1: best - 10, 2: best - 6, 4: best - 3, 8: best, 16: best - 1}
    latent = {f'test_D3_k{k}': entry(v, tokens, latent_nn_em=v + 1) for k, v in curve.items()}
    latent |= {f'val_D3_k{k}': entry(v) for k, v in (val or curve).items()}
    return {'a0_direct': {'test_D3': entry(50.0), 'test_D1': entry(90.0)}, 'a1_cot': {'test_D3': entry(80.0, 200.0)},
            'a2_latent': {**latent, 'test_D1_k1': entry(86.0)}}


def test_gate_logic():
    found = gates(results(66.0), [{'mode': 'pool', 'layer': 12, 'em': 60.0}, {'mode': 'slots', 'layer': 12, 'em': 98.0}])
    assert found['G4 Thesis']['gap_closed'] == 0.533 and found['G4 Thesis']['pass']
    assert all(found[g]['pass'] for g in ('G1 Headroom', 'G2 Decodability', 'G3 Sanity'))
    assert not gates(results(60.0))['G4 Thesis']['pass']


def test_g4_needs_few_tokens_and_no_drop_over_k():
    assert not gates(results(tokens=4.5))['G4 Thesis']['pass']
    assert not gates(results(curve={1: 70.0, 2: 68.0, 4: 67.0, 8: 66.0, 16: 60.0}))['G4 Thesis']['pass']
    assert gates(results(curve={1: 67.0, 2: 66.5, 4: 66.0, 8: 66.0, 16: 60.0}))['G4 Thesis']['pass']


def test_k_is_chosen_on_validation():
    chosen = results(val={1: 1.0, 2: 9.0, 4: 3.0, 8: 4.0, 16: 5.0})
    assert best_latent(chosen) == ('a2_latent', 2)
    assert gates(chosen)['G4 Thesis']['em'] == 60.0             # not the best test score, 66


@pytest.mark.parametrize('a1, expected', [(65.0, False), (69.9, False), (70.0, True)])
def test_g1_thresholds(a1, expected):
    r = results()
    r['a1_cot']['test_D3']['em'] = [a1]
    assert gates(r)['G1 Headroom']['pass'] is expected


def test_report_files(tmp_path):
    for arm, names in results().items():
        for seed in (0, 1):
            run = tmp_path / arm / f'seed{seed}'
            run.mkdir(parents=True)
            for name, entry in names.items():
                (run / f'summary_{name}.json').write_text(json.dumps({k: v[0] + seed for k, v in entry.items()}))
    (tmp_path / 'GATES.md').write_text('# Gate results\n\n## G0 Data: PASS\n')
    main(['--runs', str(tmp_path)])
    main(['--runs', str(tmp_path)])
    text = (tmp_path / 'GATES.md').read_text()
    assert text.count(BEGIN) == 1 and '## G0 Data: PASS' in text and '**Thesis: PASS**' in text
    assert '50.5 ± 0.7' in (tmp_path / 'results_table.md').read_text()
    assert (tmp_path / 'pareto_D3.png').stat().st_size > 10_000 and collect(tmp_path)['a1_cot']['test_D3']['em'] == [80, 81]
