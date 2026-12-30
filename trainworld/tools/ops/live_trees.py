"""Which .tw-trees folders have a worker, from the run folders, as a JSON object.

    python trainworld/tools/ops/live_trees.py [--since <epoch seconds>] [--processes]

Reads runner and builder state directly (run_history.busy_trees) and prints {lower-cased tree name: "<run> (<kind>, ...)"}.
"""
import argparse
import json
import os
import sys
from pathlib import Path

TW = Path(os.path.abspath(__file__)).parents[2]
sys.path.insert(0, str(TW / "tools"))
import run_history  # noqa: E402
import twpaths  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", type=float, default=None, help="also include trees whose worker showed life at/after this epoch (seconds)")
    ap.add_argument("--root", default=None, help="trainworld/ root (default: main repo's trainworld/)")
    ap.add_argument("--processes", action="store_true", help="include core claims and running processes")
    ap.add_argument("--exclude-pid", type=int, action="append", default=[])
    a = ap.parse_args(argv)
    print(json.dumps(run_history.busy_trees(a.root or str(twpaths.main()), since=a.since, processes=a.processes,
                                            exclude_processes=a.exclude_pid)))


if __name__ == "__main__":
    main()
