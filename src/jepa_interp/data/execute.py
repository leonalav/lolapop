"""Run a synthetic program and record what every executed statement changed.

One step = one executed simple statement; loop headers and ``if`` tests are not steps. A loop variable's
new value is reported with the first statement executed after the header set it.

``run_traced`` runs in the calling process and is meant for pool workers. ``execute`` sends the program to a
separate worker process, which is killed when it overruns.
"""
from __future__ import annotations

import ast
import atexit
from dataclasses import dataclass, field
import multiprocessing
import sys
import time

LIMIT = 999
MAX_LIST = 6
MAX_STEPS = 1000
SAFE = {'range': range, 'len': len, 'sum': sum}
NAME = '<program>'


@dataclass
class TraceStep:
    line: int
    changes: dict


@dataclass
class ExecResult:
    ok: bool
    final_vars: dict = field(default_factory=dict)
    trace: list = field(default_factory=list)
    steps: int = 0
    error: str | None = None


class Rejected(BaseException):
    """Not an Exception, so nothing in a program can swallow it."""


def _check_int(name, value):
    if type(value) is not int:
        raise Rejected(f'{name} has type {type(value).__name__}')
    if abs(value) > LIMIT:
        raise Rejected(f'{name} is out of bounds')


def _snapshot(namespace):
    values = {}
    for name, value in namespace.items():
        if name == '__builtins__':
            continue
        if type(value) is list:
            if len(value) > MAX_LIST:
                raise Rejected(f'{name} has {len(value)} elements')
            for item in value:
                _check_int(name, item)
            value = list(value)
        else:
            _check_int(name, value)
        values[name] = value
    return values


def run_traced(src: str, timeout_s: float = 1.0) -> ExecResult:
    try:
        tree = ast.parse(src)
        code = compile(tree, NAME, 'exec')
    except (SyntaxError, ValueError) as error:
        return ExecResult(False, error=f'{type(error).__name__}: {error}')
    simple = {node.lineno for node in ast.walk(tree) if isinstance(node, ast.stmt) and not hasattr(node, 'body')}
    namespace, trace = {'__builtins__': dict(SAFE)}, []
    previous, line, deadline = {}, None, time.monotonic() + timeout_s

    def finish():
        nonlocal previous
        current = _snapshot(namespace)
        if line in simple:
            trace.append(TraceStep(line, {k: v for k, v in current.items() if k not in previous or previous[k] != v}))
            previous = current
        if len(trace) > MAX_STEPS or time.monotonic() > deadline:
            raise Rejected('too many steps or too slow')

    def tracer(frame, event, _):
        nonlocal line
        if frame.f_code.co_filename != NAME:
            return None
        if event == 'line':
            if line is not None:
                finish()
            line = frame.f_lineno
        elif event == 'return' and line is not None:
            finish()
        return tracer

    outer = sys.gettrace()
    try:
        sys.settrace(tracer)
        exec(code, namespace)
    except (Exception, Rejected) as error:
        return ExecResult(False, trace=trace, steps=len(trace), error=f'{type(error).__name__}: {error}')
    finally:
        sys.settrace(outer)
    return ExecResult(True, _snapshot(namespace), trace, len(trace))


# ------------------------------------------------------------------ isolated execution

def _serve(connection):
    connection.send('ready')
    while True:
        connection.send(run_traced(*connection.recv()))


_worker = None


def _stop():
    global _worker
    if _worker is not None:
        _worker[0].kill()
        _worker[0].join()
        _worker = None


atexit.register(_stop)


def execute(src: str, timeout_s: float = 1.0) -> ExecResult:
    global _worker
    if _worker is None:
        context = multiprocessing.get_context('spawn')
        ours, theirs = context.Pipe()
        process = context.Process(target=_serve, args=(theirs,), daemon=True)
        process.start()
        theirs.close()
        _worker = (process, ours)
        ours.recv()
    _, connection = _worker
    try:
        connection.send((src, timeout_s))
        if connection.poll(timeout_s + 0.25):
            return connection.recv()
        error = 'timeout'
    except (EOFError, OSError) as failure:
        error = f'worker died: {failure!r}'
    _stop()
    return ExecResult(False, error=error)


def format_changes(changes: dict) -> str:
    return ', '.join(f'{name}={value}' for name, value in changes.items())


def format_trace(trace, answer) -> str:
    return '\n'.join([f'L{step.line}: {format_changes(step.changes)}'.rstrip() for step in trace] + [f'Answer: {answer}'])
