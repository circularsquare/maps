"""Locate code and checkout-level resources. Data under trainworld/ goes through twpaths or the run's root.

Standard library only, no side effects. Pipeline scripts import this with their folder on sys.path."""
from pathlib import Path

TW = Path(__file__).resolve().parents[1]
TOOLS = (TW / "tools").resolve()
MAPS = TOOLS.parents[1]
