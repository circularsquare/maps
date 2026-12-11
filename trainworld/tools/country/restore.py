"""Put back what `backup.py` saved, undoing a join (or a run's registrations).

    restore.py <task> <stage> [--go] [--tw <trainworld folder>]

    restore.py T1990 prejoin          list what would be restored
    restore.py T1990 prejoin --go     restore it

Copies every file of data/work/pre-<task>/<stage>/ back to trainworld/ (each through a .part file and
an atomic replace), and removes every pair file in data/built/pairs/ (joint commutes, reports, dumps,
cross-everyday, etc.) written after the backup that it does not hold. Without --go it only lists.
Run it only while no other run or join writes data/packs, which are the files it overwrites. --tw points at another tree of the same layout (a scratch tree).
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

TW = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(TW, "pipeline"))
import built_dirs  # noqa: E402
import shared_lock  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task")
    ap.add_argument("stage")
    ap.add_argument("--go", action="store_true", help="do it (without, list only)")
    ap.add_argument("--tw", default=TW, help="trainworld folder (default: this tree's)")
    a = ap.parse_args()
    tw = os.path.abspath(a.tw)
    src = os.path.join(tw, "data", "work", f"pre-{a.task}", a.stage)
    marker = os.path.join(src, "app", "src", "game", "registry.json")
    if not os.path.exists(marker):
        sys.exit(f"{src} holds no backup (no app/src/game/registry.json in it)")
    t0 = os.path.getmtime(marker)
    n = 0
    for root, _, files in os.walk(src):
        for f in files:
            p = os.path.join(root, f)
            n += 1
            if a.go:
                dst = os.path.join(tw, os.path.relpath(p, src))
                with shared_lock.staged(dst) as part:
                    shutil.copy2(p, part)
    print(n, "files", "restored" if a.go else "to restore")
    pairs_dir = built_dirs.pairs(tw)
    held_dir = Path(src) / built_dirs.PAIRS
    held = {p.name for p in held_dir.iterdir() if p.is_file()} if held_dir.is_dir() else set()
    if pairs_dir.is_dir():
        if "pair_files.index.json" in held:
            candidates = [p for p in sorted(pairs_dir.iterdir()) if p.is_file()]
        else:
            # Backup predates T-5933 (held only joint commutes): remove only the three joint kinds, as before.
            candidates = sorted({p for pat in ("*.joint_commutes.json", "*.joint_report.json", "*.joint_dump.json")
                                 for p in pairs_dir.glob(pat) if p.is_file()})
        for p in candidates:
            if p.name not in held and p.stat().st_mtime > t0 - 60:
                print("remove" if a.go else "would remove", p.name)
                if a.go:
                    p.unlink()


if __name__ == "__main__":
    main()
