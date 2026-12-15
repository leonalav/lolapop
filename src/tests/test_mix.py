"""Math mix: a mixed manifest that keeps the base held-out splits, and continued training that
switches a trained stage onto it (data.start_fresh)."""
import json
from pathlib import Path

import pytest

from src.data.dataset import load_manifest
from src.data.mix import prepare_mix
from src.data.sources import FilteredTexts, cjk_fraction, ultradata_math
from src.tests.test_data import CORPUS, make_tokenizer
from src.tests.test_resume_robust import base, make_config, with_output  # noqa: F401  (module fixture)
from src.training.distill import run_stage

MATH = ['solve x + 2 = 5 so x equals 3', 'the derivative of x squared is 2 x', 'a prime number has two divisors',
        'the integral of 1 over x is log x', 'pythagoras: a squared plus b squared equals c squared']


def math_docs(n):
    return [f'problem {i}: ' + ' '.join(MATH[(i + j) % len(MATH)] for j in range(4)) for i in range(n)]


def general_docs(n):
    return [f'article {i}: ' + ' '.join(CORPUS[(i + j) % len(CORPUS)] for j in range(5)) for i in range(n)]


def build_mix(base_manifest, output, tokenizer, general_tokens=600, math_tokens=400, extra_general=()):
    components = [
        {'name': 'general', 'domain': 'general', 'records': list(extra_general) + general_docs(300),
         'tokens': general_tokens, 'source': 'test-general', 'revision': 'local'},
        {'name': 'math', 'domain': 'math', 'records': FilteredTexts(math_docs(300) + ['数学题 ' * 20]),
         'tokens': math_tokens, 'source': 'test-math', 'revision': 'local'},
    ]
    return prepare_mix(base_manifest, components, output, tokenizer, math_validation_documents=10)


def test_cjk_filter_and_local_ultradata_rows(tmp_path):
    assert cjk_fraction('x + y') == 0 and cjk_fraction('数学') == 1
    path = tmp_path / 'rows.jsonl'
    path.write_text('\n'.join(json.dumps({'content': t}) for t in ['area of a circle', '圆的面积是多少', '  ']))
    texts, source, revision = ultradata_math('L2', local_jsonl=path)
    assert list(texts) == ['area of a circle'] and (texts.kept, texts.dropped) == (1, 2)
    assert source == 'local-jsonl:rows.jsonl' and revision == 'local'
    with pytest.raises(ValueError, match='unknown UltraData-Math subset'):
        ultradata_math('L9')


def test_mix_keeps_base_heldout_splits_and_caps_each_component(base, tmp_path):  # noqa: F811
    root, config, _ = base
    tokenizer = make_tokenizer(root / 'tok', vocab_size=300)
    base_manifest = Path(config['data']['manifest'])
    base_data = load_manifest(base_manifest)
    held_out = json.loads((base_manifest.parent / 'validation.jsonl').read_text().splitlines()[0])['text']
    manifest_path = build_mix(base_manifest, tmp_path / 'mix', tokenizer, extra_general=[held_out])
    mix = load_manifest(manifest_path)                                    # every split checksum verified
    for name in ('validation', 'train_probe'):                            # byte-identical copies
        assert mix['splits'][name] == base_data['splits'][name]
        assert (manifest_path.parent / mix['splits'][name]['bin']).read_bytes() == \
            (base_manifest.parent / base_data['splits'][name]['bin']).read_bytes()
    general, maths = mix['components']
    assert general['duplicates_dropped'] == 1                             # the base held-out text
    assert general['tokens'] >= 600 and maths['tokens'] >= 400
    assert general['tokens'] + maths['tokens'] == mix['splits']['train']['tokens']
    assert maths['held_out_documents'] == 10 and mix['splits']['validation_math']['documents'] == 10
    assert maths['filtered_out_documents'] == 1                            # the CJK-heavy row
    math_held = [json.loads(l)['text'] for l in (manifest_path.parent / 'validation_math.jsonl').read_text().splitlines()]
    assert math_held == math_docs(10)
    assert mix['base_manifest']['data_hash'] == base_data['data_hash'] and mix['data_hash'] != base_data['data_hash']


def test_mix_rejects_a_component_that_runs_short(base, tmp_path):  # noqa: F811
    root, config, _ = base
    tokenizer = make_tokenizer(root / 'tok', vocab_size=300)
    with pytest.raises(ValueError, match='requested'):
        build_mix(Path(config['data']['manifest']), tmp_path / 'short', tokenizer, math_tokens=10**7)


def test_continued_training_switches_to_the_mix_with_start_fresh(base, tmp_path):  # noqa: F811
    root, config, teachers = base
    trained = with_output(config, tmp_path / 'trained')
    run_stage(trained, 2, teachers=teachers)
    final = Path(trained['run']['output_dir']) / 'stage2' / 'final.pt'
    tokenizer = make_tokenizer(root / 'tok', vocab_size=300)
    mix = build_mix(Path(config['data']['manifest']), tmp_path / 'mix', tokenizer)
    switched = dict(config, run={'output_dir': str(tmp_path / 'math')}, data={'manifest': str(mix)},
                    train=dict(config['train'], eval_interval_steps=2))
    with pytest.raises(ValueError, match='start_fresh'):
        run_stage(switched, 2, init=str(final), teachers=teachers)
    switched['data'] = {'manifest': str(mix), 'start_fresh': True}
    trainer, result = run_stage(switched, 2, init=str(final), teachers=teachers)
    assert result is not None and trainer.tokens == 640
    assert trainer.data.state()['data_hash'] == load_manifest(mix, verify_bins=False)['data_hash']
    log = [json.loads(l) for l in (tmp_path / 'math/logs/stage2.jsonl').read_text().splitlines()]
    switch = [r for r in log if r['event'] == 'data_switch']
    assert len(switch) == 1 and switch[0]['init'] == str(final)
    evals = [r for r in log if r['event'] == 'eval']
    assert evals and all('val_math_ce_iters1' in r and 'val_ce_iters1' in r for r in evals)
    assert run_stage(switched, 2, init=str(final), resume='auto', teachers=teachers) == (None, None)  # done


def test_restart_of_a_switched_run_resumes_on_the_mix_without_a_second_switch(base, tmp_path):  # noqa: F811
    root, config, teachers = base
    trained = with_output(config, tmp_path / 'trained')
    run_stage(trained, 2, teachers=teachers)
    final = Path(trained['run']['output_dir']) / 'stage2' / 'final.pt'
    mix = build_mix(Path(config['data']['manifest']), tmp_path / 'mix', make_tokenizer(root / 'tok', vocab_size=300))
    switched = dict(config, run={'output_dir': str(tmp_path / 'math')},
                    data={'manifest': str(mix), 'start_fresh': True}, train=dict(config['train'], checkpoint_steps=1))
    first, _ = run_stage(switched, 2, init=str(final), max_steps=2, teachers=teachers)      # "crashes" at step 2
    cursor = first.data.cursor
    resumed, result = run_stage(switched, 2, init=str(final), resume='auto', teachers=teachers)
    assert result is not None and resumed.tokens == 640
    log = [json.loads(l) for l in (tmp_path / 'math/logs/stage2.jsonl').read_text().splitlines()]
    assert sum(r['event'] == 'data_switch' for r in log) == 1
    assert [r['from_step'] for r in log if r['event'] == 'resume'] == [2] and cursor > 0
