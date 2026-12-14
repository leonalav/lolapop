"""Re-embed repo sources into notebook.ipynb in place (the notebook is the training pipeline).

    python scripts/sync_notebook.py            # rewrite embedded cells + hashes from src/ etc.
    python scripts/sync_notebook.py --check    # exit 1 if the notebook is out of date

Unlike scripts/build_training_notebook.py, which regenerates every cell from its own
template, this keeps the notebook's hand-edited cells (configuration, auto-tune, ...) and
only refreshes embedded sources. It embeds the same file set as the builder (every
src/**/*.py except test_notebook_standalone.py, src/tests/fixtures/*.json, the two audit
scripts and requirements-gpu.txt) plus EXTRA. Every '# Embedded source: <path>' cell is
replaced by the file at <path>; missing files get a new 'standalone-bootstrap' cell after
the last embedded one. EMBEDDED_SHA256 and metadata.lolapop.embedded_files are regenerated.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'notebook.ipynb'
EXTRA = ['scripts/ab_test.py']
HEADER = re.compile(r"^# Embedded source: (\S+)\n")


def cell_source(path, text):
    if "'''" in text:
        raise ValueError(f"{path} contains triple single quotes; cannot embed as r'''...'''")
    return f"# Embedded source: {path}\nEMBEDDED_FILES['{path}'] = r'''{text}'''\n"


def wanted_files():
    sources = sorted(p for p in (ROOT / 'src').rglob('*.py')
                     if '__pycache__' not in p.parts and p.name != 'test_notebook_standalone.py')
    sources += sorted((ROOT / 'src/tests/fixtures').glob('*.json'))
    sources += [ROOT / 'scripts/compare_training_backends.py', ROOT / 'scripts/audit_training.py',
                ROOT / 'requirements-gpu.txt'] + [ROOT / p for p in EXTRA]
    return [p.relative_to(ROOT).as_posix() for p in sources]


def lines(text):
    return text.splitlines(keepends=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    cells = notebook['cells']
    seen, last_embedded, changed = {}, None, []
    for index, cell in enumerate(cells):
        source = ''.join(cell['source'])
        match = HEADER.match(source)
        if cell['cell_type'] != 'code' or not match:
            continue
        path = match.group(1)
        text = (ROOT / path).read_text(encoding='utf-8')
        new = cell_source(path, text)
        if new != source:
            changed.append(path)
            cell['source'] = lines(new)
        seen[path], last_embedded = text, index
    for offset, path in enumerate(p for p in wanted_files() if p not in seen):
        text = (ROOT / path).read_text(encoding='utf-8')
        cell_id = 'embedded-' + re.sub(r'[^A-Za-z0-9-]', '-', path)
        cells.insert(last_embedded + 1 + offset, {'cell_type': 'code', 'execution_count': None, 'id': cell_id,
                                                  'metadata': {'tags': ['standalone-bootstrap']},
                                                  'outputs': [], 'source': lines(cell_source(path, text))})
        seen[path] = text
        changed.append(path + ' (new cell)')
    hashes = {path: hashlib.sha256(text.encode()).hexdigest() for path, text in seen.items()}
    for cell in cells:
        source = ''.join(cell['source'])
        if source.startswith('# Materialize only the code embedded'):
            new = re.sub(r'EMBEDDED_SHA256 = \{.*?\}\n', lambda _: f'EMBEDDED_SHA256 = {hashes!r}\n', source, count=1, flags=re.S)
            if new != source:
                cell['source'] = lines(new)
                changed.append('EMBEDDED_SHA256')
            break
    else:
        raise SystemExit('materialize cell not found')
    meta = notebook.setdefault('metadata', {}).setdefault('lolapop', {})
    if meta.get('embedded_files') != len(seen):
        meta['embedded_files'] = len(seen)
        changed.append('metadata.lolapop.embedded_files')
    if args.check:
        print('out of date: ' + ', '.join(changed) if changed else 'notebook embeds match the repo')
        sys.exit(1 if changed else 0)
    NOTEBOOK.write_text(json.dumps(notebook, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('updated: ' + (', '.join(changed) if changed else 'nothing'))


if __name__ == '__main__':
    main()
