"""T-4692: which packs were solved at a seamless factor that borders.json has since changed.

joint_gravity writes the seamless factors it read into each solved pack's header (`gravity.joint.seamless`: the other
pack's id and the factor, for each listed pair whose two packs the solve loaded; `gravity.joint.packs` lists what it
loaded). This compares them with `borders.json` now:

    python pipeline/seam_record.py [--ids a,b] [--root DIR]     read-only; one line a pack

- STALE: the pack's last solve loaded its partner and read another factor (a pair absent then or now reads as the
  line's ordinary one). A join (world_run.py) names these; `join --reseam --ids ...` solves them again.
- unrecorded: a pack in a listed pair whose last solve was before the factors were written, so its factor is unknown.
- unjoined: its last solve did not load the partner (a pair of two packs solved apart); no solve to compare.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _joint(packs, pid):
    """(packs loaded, {other: factor} or None before T-4692) of the pack's last solve; None for no pack or no joint solve."""
    try:
        g = json.loads((packs / f"{pid}.json").read_text(encoding="utf-8")).get("gravity") or {}
    except (OSError, ValueError):
        return None
    j = g.get("joint")
    if not j:
        return None
    return set(j.get("packs", ())), j.get("seamless")


def check(packs, borders, ids=None):
    """{"stale": {pack: [(other, was, now)]}, "unrecorded": [pack], "unjoined": [(pack, other)]} over the packs of
    `ids` (default every pack file in `packs`). A factor of None is the line's ordinary one."""
    packs = Path(packs)
    now = {}
    for p in json.loads(Path(borders).read_text(encoding="utf-8")).get("seamless", []):
        now[(p["a"], p["b"])] = now[(p["b"], p["a"])] = p["factor"]
    have = {p.stem for p in packs.glob("*.json") if "." not in p.stem}
    mine = sorted(have if ids is None else set(ids) & have)
    out = {"stale": {}, "unrecorded": [], "unjoined": []}
    for x in mine:
        j = _joint(packs, x)
        partners = {b for a, b in now if a == x}
        if j is None:
            out["unrecorded"] += [x] if partners else []
            continue
        loaded, rec = j
        if rec is None:
            if partners:
                out["unrecorded"].append(x)
            continue
        for y in sorted(partners | set(rec)):
            if y not in have:
                continue  # a partner that is gone (a replan's old id) leaves nothing to solve against
            if y not in loaded:
                if y in partners:
                    out["unjoined"].append((x, y))
                continue
            was, f = rec.get(y), now.get((x, y))
            if (was is None) != (f is None) or (f is not None and abs(was - f) > 1e-9):
                out["stale"].setdefault(x, []).append((y, was, f))
    return out


def stale_ids(res):
    """The packs of a `check` result to solve again, sorted."""
    return sorted(res["stale"])


def lines(res):
    fmt = lambda v: "ordinary" if v is None else f"{v:g}"  # noqa: E731
    out = [f"STALE {x}: " + ", ".join(f"{x}-{y} solved at {fmt(w)}, now {fmt(f)}" for y, w, f in rows) for x, rows in res["stale"].items()]
    if res["unrecorded"]:
        out.append(f"unrecorded ({len(res['unrecorded'])} packs solved before the factors were written): {' '.join(res['unrecorded'])}")
    if res["unjoined"]:
        out.append(f"unjoined ({len(res['unjoined'])}): " + " ".join(f"{x}-{y}" for x, y in res["unjoined"]))
    return out


def main(argv):
    root = Path(argv[argv.index("--root") + 1]) if "--root" in argv else ROOT
    ids = argv[argv.index("--ids") + 1].split(",") if "--ids" in argv else None
    res = check(root / "data/packs", root / "pipeline/borders.json", ids)
    for ln in lines(res):
        print(ln)
    print(f"{len(res['stale'])} packs stale" + (f": --ids {','.join(stale_ids(res))}" if res["stale"] else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
