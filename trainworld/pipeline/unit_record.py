"""A joint solve unit's files (world_run.py `solve`): the backup taken before its solve, the restore after one that
fails, and (T-5890) the record of one that passed, kept through a fault so the rerun solves only the rest.

A unit's solve that passes its re-gate records the unit in `data/work/world_run/solved_units.json` (by name: its
members, its fixed packs and the sha256 of every one of their packs, gate_record.pack_sha). A later join skips a unit
whose record has the same members and fixed packs, whose packs all still have those bytes, and none of whose members
seam_record finds solved at another seamless factor than borders.json's now: solving it again would read what that
solve read. A solve starting drops every record naming one of its members, so a solve that fails and is restored
leaves none; only a join's solve records (`join --reseam` never skips, so never records), and a join drops its
members' records when it ends, so a record only bridges a fault and the rerun after it.
Written under the packs lock only (every join and reseam holds it). `root`: the trainworld tree (or a scratch root)."""
import json
import os
import shutil
from pathlib import Path

import pair_files
import shared_lock
from gate_record import pack_sha


def _path(root):
    return Path(root) / "data/work/world_run/solved_units.json"


def _load(root):
    """The records; none from a file that is missing or not a record (a corrupt one is rewritten by the next save)."""
    try:
        doc = shared_lock.read_json(_path(root))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def _save(root, doc):
    p = _path(root)
    if not doc:
        p.unlink(missing_ok=True)
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    shared_lock.write_atomic(p, json.dumps(doc, indent=1, sort_keys=True) + "\n")


def stamp(root, u):
    """What a unit's record holds, for `u` (name, members, fixed) and its packs now."""
    fixed = sorted(u.get("fixed", []))
    packs = Path(root) / "data/packs"
    return {"members": sorted(u["members"]), "fixed": fixed, "packs": {i: pack_sha(packs, i) for i in sorted(u["members"]) + fixed}}


def record(root, u):
    """`u` passed its solve and re-gate: its record, from its packs now."""
    doc = _load(root)
    doc[u["name"]] = stamp(root, u)
    _save(root, doc)


def done(root, u):
    """Whether `u` was solved since with these packs and seamless factors (the module's rule); a check that cannot
    read something says no, so the unit is solved."""
    try:
        rec = _load(root).get(u["name"])
        if rec is None or rec != stamp(root, u):
            return False
        import seam_record
        return not seam_record.check(Path(root) / "data/packs", Path(root) / "pipeline/borders.json", ids=u["members"])["stale"]
    except (OSError, ValueError, KeyError):
        return False


def drop(root, ids):
    """Every record with a member among `ids` gone: a solve of them starting (it changes or restores their packs), or
    their join ending. By member, not name, so a unit renamed since (its first pack parked) goes too."""
    doc = _load(root)
    keep = {k: v for k, v in doc.items() if not set(v.get("members", [])) & set(ids)}
    if len(keep) < len(doc):
        _save(root, keep)


def files(root, g):
    """Every file a solve of members `g` may write: their packs, res-9 copies and merge stamps, and the joint files
    naming any of them."""
    root = Path(root)
    out = []
    for i in g:
        out += [root / f"data/packs/{i}.json", root / f"data/packs/{i}.bin", root / f"data/work/res9/{i}.json",
                root / f"data/work/res9/{i}.bin", root / f"data/work/res9/{i}.merged.json"]
    return out + [p for p, e in pair_files.files(root / "data/work", "joint").items() if set(e["packs"]) & set(g)]


def backup(root, g, bak):
    bak.mkdir(parents=True, exist_ok=True)
    manifest = []
    for p in files(root, g):
        if p.exists():
            rel = p.relative_to(root)
            (bak / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, bak / rel)
            manifest.append(str(rel))
    (bak / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")


def restore(root, g, bak):
    manifest = json.loads((bak / "manifest.json").read_text(encoding="utf-8"))
    for p in files(root, g):  # a joint file the solve wrote
        if str(p.relative_to(root)) not in manifest and p.name.endswith(".joint_commutes.json"):
            p.unlink()
    for rel in manifest:
        part = root / (rel + ".part")
        shutil.copy2(bak / rel, part)
        os.replace(part, root / rel)
    print(f"  joint group {g[0]}: restored from {bak}", flush=True)
