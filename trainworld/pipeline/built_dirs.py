"""Locations of the costly built outputs kept under data/built/ (outside data/work/, which a wipe can clear).

Every reader and writer of the res-9 pack copies and the joint / cross-everyday pair files gets the folder from here
(T-5933). `run_redirect.Redirect` maps RES9 and PAIRS into a stage or scratch tree while leaving other data/built/
subfolders (solve/, worldplan/, market_drives/) real.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES9 = "data/built/res9"
PAIRS = "data/built/pairs"
# Attractions inputs that cost hours to fetch: views/ (Wikipedia page views, sitelinks, World Bank tables) and
# osm/ (the places read from every Geofabrik extract).
ATTRACTIONS = "data/built/attractions"
# Every pair file kind stored in PAIRS (backup.py, move.py).
PAIR_GLOBS = (
    "*.joint_commutes.json",
    "*.joint_report.json",
    "*.joint_report.unsettled.json",
    "*.joint_report.dry.json",
    "*.joint_dump.json",
    "*.joint_commutes.json.held",
    "*.cross_everyday.json",
    "*.cross_everyday.dry.json",
    "pair_files.index.json",
)
BACKUP_PAIR_GLOBS = tuple(g for g in PAIR_GLOBS if ".dry." not in g and "_dump." not in g)

# Temporary guard until rebuildq t5933-move has moved the live files out of data/work/ (removed at T-5933 closure).
_GUARD_GLOBS = ("*.joint_commutes.json", "*.joint_report.json", "*.cross_everyday.json")
_checked = set()


def _guard(root):
    key = str(Path(root).resolve())
    if key in _checked:
        return
    work = Path(root) / "data/work"
    if ((work / "res9").exists() or (work / "pair_files.index.json").exists()
            or (work.is_dir() and any(next(work.glob(p), None) is not None for p in _GUARD_GLOBS))):
        raise SystemExit(
            "data/work still holds the res-9 copies and pair files: the T-5933 move job "
            "(rebuildq t5933-move) has not run; nothing was written"
        )
    _checked.add(key)


def res9(root=ROOT):
    _guard(root)
    return Path(root) / RES9


def pairs(root=ROOT):
    _guard(root)
    return Path(root) / PAIRS
