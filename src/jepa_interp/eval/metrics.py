"""Exact match by value."""
from __future__ import annotations

import ast


def _literal(text: str):
    try:
        value = ast.literal_eval(text.strip())
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return None
    if type(value) is int or (type(value) is list and all(type(v) is int for v in value)):
        return value
    return None


def parse_answer(text: str) -> int | list[int] | None:
    """The value after the last ``Answer:``; without a marker, the whole text or else its last line."""
    if 'Answer:' in text:
        return _literal(text.rsplit('Answer:', 1)[1])
    value = _literal(text)
    lines = text.strip().splitlines()
    return _literal(lines[-1]) if value is None and lines else value


def exact_match(pred_text: str, gold: int | list[int]) -> bool:
    value = parse_answer(pred_text)
    return value is not None and type(value) is type(gold) and value == gold
