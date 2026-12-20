"""runs/GATES.md: every gate result is appended with its date, commit, config hash, seed and numbers."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import subprocess

from .config import Config, config_hash


def commit() -> str:
    run = lambda *a: subprocess.run(['git', *a], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    return run('rev-parse', '--short', 'HEAD') + ('-dirty' if run('status', '--porcelain', '-uno') else '')


def record(config: Config, gate: str, passed: bool | None, numbers: dict, note: str = '') -> None:
    path = Path(config.run_dir) / 'GATES.md'
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text('# Gate results\n\nThresholds: docs/PRD.md section 9.\n')
    verdict = {True: 'PASS', False: 'FAIL', None: 'REPORTED'}[passed]
    lines = [f'\n## {gate}: {verdict}\n',
             f'- {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC, commit {commit()}, config {config_hash(config)}, '
             f'seed {config.seed}']
    lines += [f'- {name}: {value}' for name, value in numbers.items()] + ([f'- {note}'] if note else [])
    with path.open('a') as file:
        file.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
