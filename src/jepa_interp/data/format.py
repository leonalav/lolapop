"""Prompt and target text of every arm. The template is fixed (PLAN Task 4)."""
from .generate import Example

PROMPT = '### Program\n{src}\n### Question\nWhat is the final value of `{query}`?\n### Response\n'


def direct_prompt(ex: Example) -> str:
    return PROMPT.format(src=ex.src, query=ex.query)


def direct_target(ex: Example) -> str:
    return 'Answer: ' + ex.answer_str


def cot_target(ex: Example) -> str:
    return ex.trace_str


def query_text(ex: Example) -> str:
    return f'value of {ex.query}'
