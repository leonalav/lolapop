from jepa_interp.data.format import cot_target, direct_prompt, direct_target, query_text
from jepa_interp.data.generate import Example

EX = Example('D1-x', 'D1', 'a = 2\nb = a * 3\n', 'b', 6, '6', 'L1: a=2\nL2: b=6\nAnswer: 6', 2, 'h')


def test_prompt_template_exact():
    assert direct_prompt(EX) == ('### Program\na = 2\nb = a * 3\n\n### Question\nWhat is the final value of `b`?\n'
                                 '### Response\n')
    assert (direct_target(EX), cot_target(EX)) == ('Answer: 6', EX.trace_str)
    assert query_text(EX) == 'value of b'
