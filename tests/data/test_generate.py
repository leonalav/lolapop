import random

import pytest

from jepa_interp.data.execute import execute
from jepa_interp.data.generate import LEVELS, generate_program, normalized_hash


def examples(level, count=200):
    rng, found = random.Random(7), []
    while len(found) < count:
        example = generate_program(rng, level)
        if example:
            found.append(example)
    return found


@pytest.mark.parametrize('level', LEVELS)
def test_level_bands(level):
    low, high = LEVELS[level]
    assert all(low <= e.steps <= high for e in examples(level))


def test_reexecution_agrees():
    for e in [e for level in LEVELS for e in examples(level, 50)]:
        result = execute(e.src)
        assert result.final_vars[e.query] == e.answer and result.steps == e.steps
        assert e.answer_str == repr(e.answer) and e.trace_str.endswith(f'\nAnswer: {e.answer_str}')


def test_query_changed_twice():
    for e in examples('D1') + examples('D3'):
        changed = [line for line in e.trace_str.splitlines()[:-1]
                   if f' {e.query}=' in line]
        assert len(changed) >= 2


def test_normalized_hash_rename_invariant():
    a = 'total = 3\nfor i in range(2):\n    total = total + i\n'
    b = 'x=3\nfor j in range( 2 ):\n  x = x  + j\n\n'
    assert normalized_hash(a) == normalized_hash(b)
    assert normalized_hash(a) != normalized_hash(a.replace('3', '4'))
    assert normalized_hash('a = 1\nb = 2\na = a + b\n') != normalized_hash('a = 1\nb = 2\na = b + a\n')
    assert normalized_hash('if a > 1:\n    a = 1\nb = 1\n') != normalized_hash('if a > 1:\n    a = 1\n    b = 1\n')
