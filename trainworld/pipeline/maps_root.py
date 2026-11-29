"""T-4681: the maps root of the main checkout, for the files a pipeline reads from outside trainworld/ (the
citybrowser UCDB, the flights file, the artifacts folder).

An agent tree is a sparse checkout (trainworld/ and .claude/ only, T-4672), so `ROOT.parent / "citybrowser/..."` is
missing there. `MAPS` is the folder that holds the real `.git` directory: the maps root in the main checkout, and the
same folder from inside any worktree.
"""
from pathlib import Path


def _find():
    here = Path(__file__).resolve().parents[2]
    git = here / ".git"
    if git.is_file():  # a worktree: "gitdir: <maps>/.git/worktrees/<name>"
        try:
            line = next(l for l in git.read_text(encoding="utf-8").splitlines() if l.startswith("gitdir:"))
            return Path(line[7:].strip()).resolve().parents[1].parent
        except (OSError, StopIteration, IndexError):
            pass
    return here


MAPS = _find()
