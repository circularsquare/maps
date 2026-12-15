"""A joint solve unit's stage (world_run.py `solve`, T-5933): the solve, its merge and its re-gate run in a copy of the
tree, and the live tree changes only when the re-gate passes, by one swap of the files the solve wrote.

The stage of unit `name` is `data/built/solve/<name>/` (outside data/work, which a wipe reaches): `tree/` holds a hard
link to every file of STAGED, so it costs no space and a step run there (TW_RUN_ROOT) reads the live bytes; every
writer replaces a file and none writes in place, so a step's write breaks the link and leaves the live file as it was.
`manifest.json` holds each linked file's file id (os.stat st_ino) as linked. At the swap, a file whose id in the tree
is not its manifest id was replaced, added or removed by the solve, and only those go live (a live file another
writer replaced since is a conflict: nothing goes live). A swap cut short is finished by the next one: a file already
swapped has the tree's id.

`stage.json` holds the unit (members, fixed), the sha256 of their packs (gate_record.pack_sha) when staged, and how far
it got: "staged" (linked, snapshot and pre-solve rates taken), "solved" (merge_cells --undo, intercity and the merge
ran), "passed" (the re-gate passed, swap under way) and "swapped" (the tree gone, `packs` the packs it left). A
"solved" stage whose live inputs are unchanged and a "passed" one whose fixed packs are (its members may be half
swapped) are taken up by the next solve of the same unit, so a fault or a kill after a solve costs its re-gate, not the
solve; one whose swap meets a conflict is dropped and solved afresh. A "swapped" one lets a join's rerun skip the unit
while its packs are the ones it left (T-5890). A solve starting drops every stage naming one of its members, and a
join or reseam drops its members' stages when it ends. `root`: the trainworld tree (or a scratch root)."""
import json
import os
import shutil
from pathlib import Path

import built_dirs
import shared_lock
from gate_record import pack_sha

# the folders whose files a stage links, as {folder: glob}: the ones a solve writes, and the files it reads beside them
STAGED = {"data/packs": "*", "data/work": "*", built_dirs.RES9: "*", built_dirs.PAIRS: "*",
          "app/src/game": "*.json", "pipeline": "*.json"}


class Conflict(OSError):
    """A live file the solve changed was changed by another writer since the stage was made (the stage is dropped)."""


def path(root, name):
    return Path(root) / "data/built/solve" / name


def tree(root, name):
    return path(root, name) / "tree"


def snapshot(root, name):
    return path(root, name) / "snapshot.json"


def rates_before(root, name):
    return path(root, name) / "rates-before.json"


def _read(p):
    try:
        doc = shared_lock.read_json(p)
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def record(root, name):
    """The stage's record, or None (missing or not a record)."""
    return _read(path(root, name) / "stage.json")


def _save(root, name, rec):
    shared_lock.write_atomic(path(root, name) / "stage.json", json.dumps(rec, indent=1, sort_keys=True) + "\n")


def _shas(packs, u):
    return {i: pack_sha(packs, i) for i in sorted(u["members"]) + sorted(u.get("fixed", []))}


def _same_unit(rec, u):
    return rec is not None and rec.get("job") == u.get("job") and rec.get("members") == sorted(u["members"]) and rec.get("fixed") == sorted(u.get("fixed", []))


def _seams_hold(root, packs, u):
    import seam_record
    return not seam_record.check(packs, Path(root) / "pipeline/borders.json", ids=u["members"])["stale"]


def done(root, u):
    """Whether `u` was swapped in since and its packs are still the ones it left, at borders.json's seamless factors
    now; a check that cannot read something says no, so the unit is solved."""
    try:
        rec = record(root, u["name"])
        return (_same_unit(rec, u) and rec.get("state") == "swapped" and rec.get("packs") == _shas(Path(root) / "data/packs", u)
                and _seams_hold(root, Path(root) / "data/packs", u))
    except (OSError, ValueError, KeyError):
        return False


def kept(root, u):
    """The state ("solved" or "passed") of a stage of `u` that a solve takes up, else None: while the live packs it read
    are unchanged (for a "passed" one, whose swap may have begun, the fixed packs only) and its packs' seamless factors
    are borders.json's now."""
    try:
        rec, name = record(root, u["name"]), u["name"]
        if not _same_unit(rec, u) or not (tree(root, name) / "manifest.json").exists():
            return None
        before, now = rec.get("before") or {}, _shas(Path(root) / "data/packs", u)
        passed = rec.get("state") == "passed"
        read = u.get("fixed", []) if passed else now
        if ((passed or rec.get("state") == "solved" and snapshot(root, name).exists()) and all(before.get(i) == now[i] for i in read)
                and len(before) == len(now) and _seams_hold(root, tree(root, name) / "data/packs", u)):
            return rec["state"]
    except (OSError, ValueError, KeyError):
        pass
    return None


def _ids(top):
    """{folder-relative path: file id} of the STAGED files under `top`."""
    out = {}
    for d, pat in STAGED.items():
        for p in (Path(top) / d).glob(pat):
            if p.is_file():
                out[f"{d}/{p.name}"] = os.stat(p).st_ino
    return out


def make(root, u):
    """A fresh stage of `u` (every stage naming one of its members dropped first), recorded "staged"; its tree."""
    root, name = Path(root), u["name"]
    drop(root, u["members"], name=name)
    t = tree(root, name)
    try:
        for d, pat in STAGED.items():
            (t / d).mkdir(parents=True, exist_ok=True)
            for p in (root / d).glob(pat):
                try:
                    if p.is_file():
                        os.link(p, t / d / p.name)
                except FileNotFoundError:  # another run's file gone since the listing
                    pass
        shared_lock.write_atomic(t / "manifest.json", json.dumps(_ids(t), separators=(",", ":")))
        _save(root, name, {"name": name, "job": u.get("job"), "members": sorted(u["members"]), "fixed": sorted(u.get("fixed", [])),
                           "before": _shas(root / "data/packs", u), "state": "staged"})
    except BaseException:
        drop(root, [], name=name)
        raise
    return t


def mark(root, name, state):
    rec = record(root, name)
    rec["state"] = state
    _save(root, name, rec)


def changes(root, name):
    """[(path, tree file id or None)] of every file the solve replaced, added or removed, not yet live. Drops the stage
    and raises Conflict naming the live files another writer changed since the stage was made."""
    root, t = Path(root), tree(root, name)
    was = json.loads((t / "manifest.json").read_text(encoding="utf-8"))
    now = _ids(t)
    out, clash = [], []
    for rel in sorted(set(was) | set(now)):
        a, b = was.get(rel), now.get(rel)
        if a == b:
            continue
        live = root / rel
        li = os.stat(live).st_ino if live.exists() else None
        if li not in (a, b):
            clash.append(rel)
        elif li != b:
            out.append((rel, b))
    if clash:
        drop(root, [], name=name)
        raise Conflict(f"changed live since the stage was made, so it is dropped: {' '.join(clash[:20])}{' ...' if len(clash) > 20 else ''}")
    return out


def swap(root, u):
    """The solve's files live (changes), the tree dropped and the stage recorded "swapped" with the packs it left.
    Returns the number of files swapped."""
    root, name = Path(root), u["name"]
    todo = changes(root, name)
    t = tree(root, name)
    # a pack's .bin before its .json, as packio.write: sorted puts them so
    for rel, b in todo:
        live = root / rel
        if b is None:
            live.unlink(missing_ok=True)
            continue
        live.parent.mkdir(parents=True, exist_ok=True)
        with shared_lock.staged(live) as part:
            os.link(t / rel, part)
    rec = record(root, name)
    rec.update(state="swapped", packs=_shas(root / "data/packs", u))
    rec.pop("before", None)
    _save(root, name, rec)
    _drop_dir(t)
    return len(todo)


def _drop_dir(d):
    # every file in a tree is a hard link or a solve's own output, and it holds no folder link, so a plain delete
    shutil.rmtree(d, ignore_errors=True)


def drop(root, ids, name=None, job=None):
    """Every stage with a member among `ids` (and the one called `name`) gone: a solve of them starting, or their join
    ending. By member, not name, so a unit renamed since (its first pack parked) goes too."""
    base = Path(root) / "data/built/solve"
    if not base.is_dir():
        return
    ids = set(ids)
    for d in base.iterdir():
        rec = record(root, d.name)
        if job is not None and (rec or {}).get("job") != job:
            continue
        if d.name == name or rec is None or set(rec.get("members", [])) & ids:
            _drop_dir(d)
