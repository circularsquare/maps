"""Where this code's own folders are (T-6683). pipeline/ and checks/ also run from a queue job's frozen copy
(simbin.frozen_code: %TEMP%/tw-code-cache/<tree>/<key>/), whose other folders, tools/ among them, are junctions back
to the tree it was made from and whose parent is a cache, not the maps checkout. So code reaches its siblings from
TW, and the checkout root (cores.py, noritetsu/, riders/, artifacts/) through the tools/ junction, which leads back
to the real tree from a copy and is the tree's own folder anywhere else. Data under trainworld/ goes through twpaths
or the run's root, never MAPS.

Standard library only, no side effects: a pipeline file imports it with its own folder on sys.path."""
from pathlib import Path

TW = Path(__file__).resolve().parents[1]   # this code's trainworld folder: a checkout's, or a frozen copy's
TOOLS = (TW / "tools").resolve()           # never frozen, so the live tree's even from a copy
MAPS = TOOLS.parents[1]                    # the checkout root of the tree this code came from
