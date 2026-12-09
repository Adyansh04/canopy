"""Unit tests for the semantic server, servers/semantic/: no GPU, no network, no model weights.

$CANOPY_HOME/.venv/bin/python -m unittest servers/test_semantic_server.py

Runs every test module in servers/tests/, one per part of the server.
"""

from __future__ import annotations

import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_tests(
    loader: unittest.TestLoader, tests: unittest.TestSuite, pattern: str | None
) -> unittest.TestSuite:
    """Every test in servers/tests/, so this one file runs them all wherever it is named."""
    return loader.discover(str(HERE / "tests"), pattern="test_*.py", top_level_dir=str(HERE))


if __name__ == "__main__":
    unittest.main()
