import pytest

from jepa_interp.eval.metrics import exact_match, parse_answer


@pytest.mark.parametrize('text, gold, expected', [
    ('Answer: [1,2]', [1, 2], True), ('[1, 2]', [1, 2], True), ('Answer: -0', 0, True), ('Answer: 12abc', 12, False),
    ('', 3, False), ('Answer: True', 1, False), ('Answer: 1.0', 1, False), ('Answer: [1, [2]]', [1, 2], False),
    ('Answer: 3\nAnswer: 4', 4, True), ('Answer:', 0, False), ('Answer: 5', [5], False), ('Answer: ' + '[' * 500, 1, False),
    ('Answer: "\x00', 1, False), (' 17', 17, True)])
def test_em_value_equality_and_garbage(text, gold, expected):
    assert exact_match(text, gold) is expected


def test_cot_without_marker_parses_last_line():
    assert parse_answer('L1: a=3\n5') == 5
