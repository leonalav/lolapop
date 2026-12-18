"""Training windows that need facts stated earlier: real text with facts spliced in and asked about later.

Only the answer tokens carry labels. The wording, the keys (invented words) and the value formats are kept apart from
``src.training.hybrid.recall_probes`` ("The access code for <name> is <5 digits>"), so recall scores on those probes
are not scores on a trained template.
"""
from __future__ import annotations

import torch

from .recall import PLACES, invent_word

TEMPLATES = [                                     # (statement, question up to the value)
    ('{k} keeps the spare key in locker {v}.', 'The spare key of {k} is in locker'),
    ('The train to {k} leaves from platform {v}.', 'Platform of the train to {k}:'),
    ('Please note that {k} ordered {v} boxes.', 'Boxes ordered by {k}:'),
    ("{k}'s favourite city is {v}.", 'The favourite city of {k} is'),
    ('The password chosen by {k} was {v}.', 'Password chosen by {k}:'),
    ('In the register, {k} is listed under {v}.', 'Register entry of {k}:'),
]
CITY, WORD = 3, 4


def make_lookup(rng):
    """-> (statement, question, answer with a leading space)."""
    kind, key = rng.randrange(len(TEMPLATES)), invent_word(rng).capitalize()
    if kind == CITY:
        value = rng.choice(PLACES)
    elif kind == WORD:
        value = invent_word(rng)
    else:
        value = str(rng.randrange(100, 10_000))
        if kind == len(TEMPLATES) - 1:
            value = f'{rng.choice("ABCDEFGH")}{value}'
    statement, question = TEMPLATES[kind]
    return statement.format(k=key, v=value), question.format(k=key), f' {value}'


def lookup_window(ids, tokenizer, rng, count: int):
    """Splice ``count`` facts and their questions into a window of real tokens (1-D). -> (ids, labels), same length.

    Each fact goes to a uniform position and its question to a uniform later one, so distances range from a
    few tokens to the whole window. Text is cut from the end to make room.
    """
    pieces = []
    for _ in range(count):
        statement, question, answer = make_lookup(rng)
        first, second = sorted((rng.random(), rng.random()))
        pieces.append((first, tokenizer.encode(f'\n\n{statement}\n\n').tolist(), []))
        pieces.append((second, tokenizer.encode(f'\n\n{question}').tolist(), tokenizer.encode(answer).tolist()))
    T = len(ids)
    room = T + 1 - sum(len(a) + len(b) + 2 for _, a, b in pieces)
    if room <= 0:
        raise ValueError('window too short for this many facts')
    end = tokenizer.encode('\n\n').tolist()[:2]
    text, tokens, wanted, used = ids.tolist(), [], [], 0
    for place, shown, answer in sorted(pieces, key=lambda p: p[0]):
        cut = int(place * room)
        for part, label in ((text[used:cut], False), (shown, False), (answer, True), (end if answer else [], False)):
            tokens += part
            wanted += [label] * len(part)
        used = max(used, cut)
    tail = T + 1 - len(tokens)
    tokens += text[used:used + tail]
    wanted += [False] * (len(tokens) - len(wanted))
    tokens, wanted = torch.tensor(tokens[:T + 1]), torch.tensor(wanted[:T + 1])
    return tokens[:T], torch.where(wanted[1:], tokens[1:], -100)
