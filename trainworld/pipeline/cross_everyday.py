"""T-1163 (T-1175): everyday outings across zone lines, per joint solve unit (`bin/cross_everyday.rs`).

    python pipeline/cross_everyday.py --group auto [ids]   every solve unit (intercity.solve_units), or
                                                            those holding the ids
    python pipeline/cross_everyday.py --solve a,b [--fixed c,d] --name n
    ... --root DIR    a copy's registry and packs (and outputs in its data/built/pairs)
    ... --dry         the unit files only (<name>.cross_everyday.dry.json), no pack written

intercity.py runs it after each unit's joint gravity, so a join makes both. Each unit's members are
drawn from (their zones' kept shares and the pairs their draws make), its fixed packs only drawn on.
Writes data/built/pairs/<name>.cross_everyday.json (market_zones.py takes each pack's pairs from the newest
file that drew from it) and each member's kept shares into its pack and its res-9 copy as per-zone
arrays `everyday_kept_<purpose>` (f32; the everyday layer multiplies a zone's budget by them).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import built_dirs
import packio
import shared_lock
import simbin

ROOT = Path(__file__).resolve().parents[1]
KEPT = "everyday_kept_"


def run_unit(members, fixed, name, root=ROOT, pairs=None, dry=False):
    """One solve unit's draw, then its members' kept shares into their packs (not with `dry`). A
    file whose drawn packs a newer one draws from too is removed."""
    pairs = Path(pairs) if pairs is not None else built_dirs.pairs(root)
    pairs.mkdir(parents=True, exist_ok=True)
    # a dry run's file is not one market_zones.py reads
    out = pairs / f"{name}.cross_everyday{'.dry' if dry else ''}.json"
    # the binary writes in place, and the file may be a hard link (a solve stage, a freeze)
    with shared_lock.staged(out) as part:
        simbin.run(ROOT, "cross_everyday", ["--root", str(root), "--packs-dir", str(root / "data/packs"),
                   "--threads", os.environ.get("OMP_NUM_THREADS", "2"), "--packs", ",".join(members),
                   "--fixed", ",".join(fixed), "--out", str(part)])
    if dry:
        return out
    write_kept(out, root)
    files = unit_files(pairs)
    for p, f in files.items():
        if any(q != p and g["t"] > f["t"] and f["solved"] <= g["solved"] for q, g in files.items()):
            print(f"removed {p.name}: a newer draw covers every pack it drew from")
            p.unlink()
    return out


def unit_files(pairs=None):
    """Every unit file as {path: {solved, order, t, homes}}, oldest first: `order` its solved packs in
    the file's order, `homes` the packs its pairs start from (pair_files.py, T-1976)."""
    import pair_files
    pairs = built_dirs.pairs() if pairs is None else pairs
    return {p: {"solved": set(e["solved"]), "order": e["solved"], "t": e["t"], "homes": set(e["homes"])}
            for p, e in pair_files.files(pairs, "everyday").items()}


def kept_arrays(k, kinds):
    """A pack's kept shares from a unit file's entry: {array name: one value per zone}."""
    nz = int(k["zones"])
    out = {KEPT + kind: np.ones(nz, np.float32) for kind in kinds}
    zone = np.asarray(k["zone"], np.int64)
    if len(zone):
        v = np.asarray(k["kept"], np.float32)
        for i, kind in enumerate(kinds):
            out[KEPT + kind][zone] = v[:, i]
    return out


def write_kept(path, root=ROOT):
    """Every drawn pack's kept shares from unit file `path` into the pack, and its res-9 copy where
    there is one (as everyday_rates.py writes its block), keeping merge_cells' stamp in step."""
    g = json.loads(Path(path).read_text(encoding="utf-8"))
    packs, res9 = root / "data/packs", built_dirs.res9(root)
    import merge_cells as mc
    for cid, k in g["kept"].items():
        arrays = kept_arrays(k, g["kinds"])
        stamped = root == ROOT and mc.written(cid) == mc.stamp(str(packs), cid)
        for d in (packs, res9):
            stem = str(d / cid)
            if not os.path.exists(stem + ".json"):
                continue
            with open(stem + ".json", encoding="utf-8") as f:
                h = json.load(f)
            if h.get("zones") != k["zones"]:
                print(f"{cid}: {d.name} holds {h.get('zones')} zones, the draw {k['zones']}: not written")
                continue
            with open(stem + ".bin", "rb") as f:
                buf = f.read()
            # a pack keeping everything carries none (the everyday layer's default)
            keep = {n: v for n, v in arrays.items() if (v < 1).any()}
            gone = [a["name"] for a in h["arrays"] if a["name"].startswith(KEPT) and a["name"] not in keep]
            if not keep and not gone:
                continue
            h["arrays"] = [a for a in h["arrays"] if a["name"] not in gone]
            out = packio.replace_cell_arrays(h, buf, keep, per="zone")
            packio.write(stem, h, bytes(out))
        if stamped:
            mc.write_stamp(cid, packs=packs, res9=res9)
        print(f"{cid}: kept shares for {len(k['zone'])} of {k['zones']} zones", flush=True)


def main(argv):
    root = Path(argv[argv.index("--root") + 1]).resolve() if "--root" in argv else ROOT
    dry = "--dry" in argv
    arg = lambda k: argv[argv.index(k) + 1] if k in argv else ""  # noqa: E731
    if "--solve" in argv:
        run_unit([i for i in arg("--solve").split(",") if i], [i for i in arg("--fixed").split(",") if i],
                 arg("--name"), root, dry=dry)
        return
    if "--group" in argv:
        import intercity
        rest = argv[argv.index("--group") + 2:]
        only = [a for k, a in enumerate(rest) if not a.startswith("--") and (k == 0 or rest[k - 1] != "--root")]
        reg = json.loads((root / "app/src/game/registry.json").read_text(encoding="utf-8"))
        for u in intercity.solve_units(reg, root, only):
            run_unit(u["members"], u["fixed"], u["name"], root, dry=dry)
        return
    sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
