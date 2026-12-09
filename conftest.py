"""Pytest bootstrap: make the src-layout package importable without PYTHONPATH.

The documented test command is ``PYTHONPATH=src python3 -m unittest ...``; this
conftest additionally lets plain ``pytest`` / ``python -m pytest`` collect the
suite from the repository root.  It has no effect on ``unittest`` discovery.
"""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
