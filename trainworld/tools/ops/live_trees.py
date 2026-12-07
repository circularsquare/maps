"""Names of the .tw-trees folders that have a live agent on the board, as a JSON list.

    python trainworld/tools/ops/live_trees.py [--live <board-live.json>]

Liveness is the board's own: an agent whose runner state is not 'running' or whose pid is dead is dropped
(board/build.py filter_live_agents), then the agent's tree (or, with none, its name) is the folder in use.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

TW = Path(os.path.abspath(__file__)).parents[2]
sys.path.insert(0, str(TW / "board"))
sys.path.insert(0, str(TW / "tools"))
import build  # noqa: E402


def live_trees(live_path):
    try:
        live = json.loads(Path(live_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        live = {}
    agents = build.filter_live_agents(live.get("agents") or [], root=Path(live_path).resolve().parents[1])
    names = {re.split(r"[/\\]",str(a.get("tree") or a.get("name") or "").rstrip("/\\"))[-1].lower() for a in agents}
    return sorted(n for n in names if n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", default=str(TW / "notes" / "board-live.json"))
    print(json.dumps(live_trees(ap.parse_args().live)))


if __name__ == "__main__":
    main()
