"""Make `src` resolve to legacy/src when legacy tests run from the repository root.

The legacy tree is a self-contained snapshot of the v0-gla-tinystories code
(tag `v0-gla-tinystories`). Its tests import `src.*`; without this, the root
`src` package (the EQ retrofit) would shadow it.
"""
import sys
from pathlib import Path

LEGACY = str(Path(__file__).resolve().parent)
if sys.path[:1] != [LEGACY]:
    sys.path.insert(0, LEGACY)
for name in [n for n in sys.modules if n == 'src' or n.startswith('src.')]:
    del sys.modules[name]
