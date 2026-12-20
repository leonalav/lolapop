import time

import pytest

from jepa_interp.data.execute import execute, format_trace


def test_straight_line():
    r = execute("a = 2\nb = a * 3\n")
    assert r.ok and r.final_vars == {'a': 2, 'b': 6} and r.steps == 2
    assert r.trace[1].changes == {'b': 6}


def test_loop_counts_iterations():
    assert execute("total = 0\nfor i in range(3):\n    total = total + i\n").steps == 4
    r = execute("for i in range(3):\n    a = 1\n")
    assert r.steps == 3


def test_if_test_is_not_a_step():
    r = execute("a = 5\nif a > 3:\n    a = 1\nelse:\n    a = 2\n")
    assert r.steps == 2 and [s.line for s in r.trace] == [1, 3]


def test_list_mutation_recorded():
    r = execute("x = [1]\nx.append(2)\n")
    assert r.trace[0].changes == {'x': [1]} and r.trace[1].changes == {'x': [1, 2]}


@pytest.mark.parametrize('src', ["a = 999\na = a + 1\n", "x=[0]*7\n", "a = 1 // 0\n", "a = open('x')\n", "a = 1.5\n",
                                 "import os\n", "a = [[1]]\n", "a = (\n"])
def test_rejects_out_of_bounds_and_errors(src):
    r = execute(src)
    assert r.ok is False and r.error


def test_timeout():
    execute("a = 1\n")
    start = time.monotonic()
    r = execute("while True:\n    a = 1\n")
    assert r.ok is False and r.error
    r = execute("a = 9 ** 9 ** 9\n")                       # one C call: only killing the worker stops it
    assert r.ok is False and r.error and time.monotonic() - start < 4
    assert execute("a = 1\n").ok


def test_format_trace():
    r = execute("a = 2\nb = a * 3\n")
    assert format_trace(r.trace, r.final_vars['b']) == "L1: a=2\nL2: b=6\nAnswer: 6"


def test_prd_example():
    r = execute("total = 3\nitems = [4, 1]\nfor i in range(3):\n    total = total * 2 - i\n    items.append(total % 7)\n"
                "if total > 10:\n    total = total - items[1]\n")
    assert r.final_vars['total'] == 19 and r.steps == 9    # the PRD says 15; execution says 19
