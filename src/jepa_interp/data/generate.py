"""Random straight-line / if / for programs over small ints and short lists (PRD section 10).

A program is sampled towards a target number of executed steps, executed, and kept only if it runs within the
value bounds and its step count is in the level's band. The queried variable changed at least twice, so its
value is never just a literal copied from the code.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import io
import keyword
import random
import tokenize

from .execute import MAX_LIST, SAFE, execute, format_trace, run_traced

LEVELS = {'D1': (4, 8), 'D2': (9, 16), 'D3': (17, 32), 'D4': (33, 64)}
NAMES = ('total count acc x y z a b c n m k p q r s t u v w value result score level depth width height size left right '
         'low high start end step offset index rank cost price balance speed weight limit delta base rate temp').split()
LIST_NAMES = 'items values nums data stack queue buffer row scores parts marks cells'.split()
RESERVED = set(keyword.kwlist) | set(SAFE) | {'append'}


@dataclass
class Example:
    id: str
    level: str
    src: str
    query: str
    answer: int | list
    answer_str: str
    trace_str: str
    steps: int
    nhash: str


def normalized_hash(src: str) -> str:
    """Hash after renaming variables by order of first use and dropping whitespace, comments and blank lines."""
    names, parts = {}, []
    for token in tokenize.generate_tokens(io.StringIO(src.strip() + '\n').readline):
        if token.type in (tokenize.COMMENT, tokenize.NL):
            continue
        if token.type == tokenize.NAME and token.string not in RESERVED:
            parts.append(names.setdefault(token.string, f'v{len(names)}'))
        elif token.type in (tokenize.INDENT, tokenize.DEDENT, tokenize.NEWLINE, tokenize.ENDMARKER):
            parts.append(f'<{token.type}>')
        else:
            parts.append(token.string)
    return hashlib.sha256(' '.join(parts).encode()).hexdigest()[:24]


class _Writer:
    def __init__(self, rng: random.Random):
        self.rng = rng
        self.names = rng.sample(NAMES, len(NAMES))
        self.list_names = rng.sample(LIST_NAMES, len(LIST_NAMES))
        self.ints, self.lists, self.lines = [], {}, []      # lists: name -> (shortest, longest possible length)

    def emit(self, depth, text):
        self.lines.append('    ' * depth + text)

    def operand(self, loop_var):
        rng = self.rng
        kind = rng.random()
        if loop_var and kind < 0.3:
            return loop_var
        if self.lists and kind < 0.5:
            return self.read_list()
        return rng.choice(self.ints) if kind < 0.75 else str(rng.randint(1, 9))

    def read_list(self):
        rng = self.rng
        name = rng.choice(list(self.lists))
        shortest = self.lists[name][0]
        return rng.choice([f'{name}[{rng.randrange(shortest)}]', f'{name}[{rng.randrange(shortest)}]',
                           f'len({name})', f'sum({name})'])

    def expression(self, target, loop_var):
        rng = self.rng
        source = target if rng.random() < 0.7 else rng.choice(self.ints)
        op = rng.choices(['+', '-', '*', '//', '%'], [32, 28, 14, 10, 16])[0]
        if op == '*':
            text = f'{source} * {rng.choice([2, 2, 3, 3, 4, 5, -1, -2, -3])}'
        elif op in ('//', '%'):
            text = f'{source} {op} {rng.randint(2, 9)}'
        else:
            text = f'{source} {op} {self.operand(loop_var)}'
        if rng.random() < 0.35:
            text += f' {rng.choice("+-")} {self.operand(loop_var)}'
        return text

    def assign(self, depth, loop_var):
        rng = self.rng
        if depth == 0 and len(self.ints) < 5 and rng.random() < 0.25:
            target = self.names.pop()
            text = self.expression(rng.choice(self.ints), loop_var)
            self.ints.append(target)
        else:
            target = rng.choice(self.ints)
            text = self.expression(target, loop_var)
        self.emit(depth, f'{target} = {text}')

    def list_op(self, depth, loop_var, repeats, certain=True):
        rng = self.rng
        room = [n for n, (_, longest) in self.lists.items() if longest + repeats <= MAX_LIST]
        if depth == 0 and len(self.lists) < 2 and (not self.lists or rng.random() < 0.2):
            name, length = self.list_names.pop(), rng.randint(1, 3)
            self.emit(depth, f'{name} = {[rng.randint(-9, 9) for _ in range(length)]}')
            self.lists[name] = (length, length)
        elif room and rng.random() < 0.65:
            name = rng.choice(room)
            value = rng.choice(self.ints)
            self.emit(depth, f'{name}.append({rng.choice([value, f"{value} % {rng.randint(2, 9)}", self.operand(loop_var)])})')
            shortest, longest = self.lists[name]
            self.lists[name] = (shortest + (repeats if certain and not loop_var else 0), longest + repeats)
        elif self.lists:
            target = rng.choice(self.ints)
            self.emit(depth, f'{target} = {target} {rng.choice("+-")} {self.read_list()}')
        else:
            self.assign(depth, loop_var)

    def simple(self, depth, loop_var=None, repeats=1, certain=True):
        if self.rng.random() < 50 / 70:
            self.assign(depth, loop_var)
        else:
            self.list_op(depth, loop_var, repeats, certain)

    def condition(self, loop_var):
        rng = self.rng
        left = rng.choice(self.ints + ([loop_var] if loop_var else []))
        if rng.random() < 0.3:
            return f'{left} % {rng.randint(2, 4)} == {rng.randint(0, 1)}'
        return f'{left} {rng.choice(["<", ">", "<=", ">=", "=="])} {rng.randint(-9, 9)}'

    def branch(self, depth, loop_var=None, repeats=1):
        self.emit(depth, f'if {self.condition(loop_var)}:')
        self.simple(depth + 1, loop_var, repeats, certain=False)
        if self.rng.random() < 0.6:
            self.emit(depth, 'else:')
            self.simple(depth + 1, loop_var, repeats, certain=False)

    def loop(self, budget):
        """A for loop of about ``budget`` steps or fewer; returns its approximate step count."""
        rng = self.rng
        n = rng.randint(2, max(2, min(6, budget)))
        body = rng.randint(1, max(1, min(4, budget // n)))
        self.emit(0, f'for i in range({n}):')
        for j in range(body):
            if body > 1 and rng.random() < 0.2:
                self.branch(1, 'i', n)
            else:
                self.simple(1, 'i', n)
        return n * body


def generate_source(rng: random.Random, level: str) -> str:
    low, high = LEVELS[level]
    w = _Writer(rng)
    target, steps = rng.randint(low, high), 0
    for _ in range(rng.randint(1, 2 if level == 'D1' else 3)):
        name = w.names.pop()
        w.emit(0, f'{name} = {rng.randint(-9, 9)}')
        w.ints.append(name)
        steps += 1
    # Statement mix 50 / 20 / 15 / 15. The longer levels need more and longer loops to fit in a short program.
    loop_weight = {'D1': 15, 'D2': 20, 'D3': 35, 'D4': 60}[level]
    while steps < target:
        kind = rng.choices(['simple', 'if', 'for'], [70, 15, loop_weight if target - steps >= 2 else 0])[0]
        if kind == 'simple':
            w.simple(0)
            steps += 1
        elif kind == 'if':
            w.branch(0)
            steps += 1
        else:
            steps += w.loop(target - steps)
    return '\n'.join(w.lines) + '\n'


def generate_program(rng: random.Random, level: str, runner=run_traced) -> Example | None:
    """One attempt; None if the program was rejected. ``runner=execute`` runs it in a separate process."""
    src = generate_source(rng, level)
    result = runner(src)
    low, high = LEVELS[level]
    if not result.ok or not low <= result.steps <= high:
        return None
    changed = Counter(name for step in result.trace for name in step.changes if name != 'i')
    candidates = sorted(name for name, times in changed.items() if times >= 2)
    if not candidates:
        return None
    query = rng.choice(candidates)
    answer, digest = result.final_vars[query], normalized_hash(src)
    return Example(f'{level}-{digest[:16]}', level, src, query, answer, repr(answer),
                   format_trace(result.trace, answer), result.steps, digest)
