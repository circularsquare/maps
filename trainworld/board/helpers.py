"""Display-only helper list for twboard (T-6008).

Records Agent-tool helpers (stages 4 diagnosis, 7 planning, 8 helper) in
data/work/board-helpers.json (gitignored under data/work/). Only board/build.py
reads this file — never tasks.py, board/watch.py, checks/overlap.mjs, or
run_history.py.

    venv\\Scripts\\python.exe trainworld/board/helpers.py add <name> --stage diagnosis|planning|helper [--task T-1234] [--topic "..."] [--tree <tree>] [--doing "..."]
    venv\\Scripts\\python.exe trainworld/board/helpers.py end <name>
    venv\\Scripts\\python.exe trainworld/board/helpers.py list [--json]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TW = HERE.parent
TOOLS = TW / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from filelock import FileLock  # noqa: E402
import twpaths  # noqa: E402

HELPER_STAGES = ("diagnosis", "planning", "helper")


def helpers_path(root) -> Path:
    return Path(root) / "data" / "work" / "board-helpers.json"


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_raw(path: Path) -> list[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data.get("helpers") if isinstance(data, dict) else data
        return [r for r in rows if isinstance(r, dict) and r.get("name")] if isinstance(rows, list) else []
    except (OSError, ValueError):
        return []


def _write_raw(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    payload = {"updated": _now_iso(), "helpers": rows}
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _refresh_board(root) -> None:
    try:
        import tasks
        tasks.refresh_board(str(root))
    except Exception:
        pass


def load(root) -> list[dict]:
    """Return display-only helper rows."""
    return [r for r in _read_raw(helpers_path(root)) if r.get("stage") in HELPER_STAGES]


def add(root, name: str, stage: str, *, task: str = "", topic: str = "", tree: str = "",
        doing: str = "", started: str | None = None, refresh: bool = False) -> dict:
    if stage not in HELPER_STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {', '.join(HELPER_STAGES)}")
    path = helpers_path(root)
    row: dict = {
        "name": str(name).strip(),
        "stage": stage,
        "started": started or _now_iso(),
    }
    if task:
        row["task"] = str(task).strip()
    if topic:
        row["topic"] = str(topic).strip()
    if tree:
        row["tree"] = str(tree).strip()
    if doing:
        row["doing"] = str(doing).strip()
    with FileLock(str(path) + ".lock", timeout=2.0):
        rows = [r for r in _read_raw(path) if r.get("name") != row["name"]]
        rows.append(row)
        _write_raw(path, rows)
    if refresh:
        _refresh_board(root)
    return row


def end(root, name: str, *, refresh: bool = False) -> bool:
    path = helpers_path(root)
    if not path.exists():
        return False
    removed = False
    with FileLock(str(path) + ".lock", timeout=2.0):
        rows = _read_raw(path)
        kept = [r for r in rows if r.get("name") != name]
        removed = len(kept) != len(rows)
        if removed:
            _write_raw(path, kept)
    if removed and refresh:
        _refresh_board(root)
    return removed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("add", help="Add or update a display-only helper row")
    pa.add_argument("name", help="Unique helper name")
    pa.add_argument("--stage", required=True, choices=HELPER_STAGES)
    pa.add_argument("--task", default="", help="Task id, e.g. T-6008")
    pa.add_argument("--topic", default="", help="Topic for a helper not tied to a task")
    pa.add_argument("--tree", default="", help="Worktree name if any")
    pa.add_argument("--doing", default="", help="Short note on what the helper is doing")
    pa.add_argument("--root", default=None, help="trainworld/ root (default: main tree)")

    pe = sub.add_parser("end", help="Remove a helper row")
    pe.add_argument("name", help="Helper name to end")
    pe.add_argument("--root", default=None, help="trainworld/ root (default: main tree)")

    pl = sub.add_parser("list", help="List display-only helper rows")
    pl.add_argument("--json", action="store_true")
    pl.add_argument("--root", default=None, help="trainworld/ root (default: main tree)")

    a = ap.parse_args(argv)
    root = Path(a.root) if a.root else twpaths.main()
    if a.cmd == "add":
        topic = a.topic or (a.doing if a.stage == "helper" else "")
        row = add(root, a.name, a.stage, task=a.task, topic=topic, tree=a.tree, doing=a.doing, refresh=True)
        print(f"helper added: {row['name']} ({row['stage']})")
        return 0
    if a.cmd == "end":
        gone = end(root, a.name, refresh=True)
        print(f"helper ended: {a.name}" if gone else f"no helper named {a.name}")
        return 0
    rows = load(root)
    if a.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    elif not rows:
        print("no helpers")
    else:
        for r in rows:
            what = r.get("task") or r.get("topic") or r.get("doing") or ""
            print(f"{r['name']}\t{r['stage']}\t{what}\t{r.get('started', '')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
