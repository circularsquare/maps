"""T-1053: the successor of every zone id the registry has dropped, in app/src/game/zone-successors.json.

A save names zones by id (its cities, start and opened zones, region ledgers, stars); a save naming
an id a replan removed loads with the id taken as its successor (workers/saveFile.ts `zoneNow`), or
dropped where the table says null. The successor is the zone whose outline (data/packs/outlines.json,
so run this after the outlines are rebuilt) holds the removed zone's old centre, else the zone with an
outline point nearest it within 30 km, else null. Entries are only added (a chosen one, `--set` or
`--spec`, replaces one, and a call with any writes only those: a lost id still being rebuilt must not get
a guess); an id that comes back is the registry's again, since the app looks there first.

A chosen successor is registered or a plan row: a retirement decides its successors before their rows
gate, and records them as it unregisters the old ids (plan_edit.py's retire), since an id out
of the registry with no entry stops every commit and freeze (freeze.classify). Until the successor
gates, a save naming the old id loads without it, as with no entry.

    python pipeline/zone_successors.py                 ids once shipped (freeze.baseline) the working registry lacks,
                                                       but not plan rows being rebuilt
    python pipeline/zone_successors.py --history       every id any commit's registry had
    python pipeline/zone_successors.py --set wnd=nlc   a chosen one (`wnd=` for none)
    python pipeline/zone_successors.py --spec s.json   a plan edit's chosen ones, its {"retire": {old: new}}
    python pipeline/zone_successors.py --dry           print, write nothing

Smoke's removed-zone-ids check fails while a removed id has no entry.
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import checkout  # noqa: E402
import freeze  # noqa: E402

ROOT =Path(__file__).resolve().parent.parent
MAPS = checkout.MAPS
REG_REL = "trainworld/app/src/game/registry.json"
REGISTRY = ROOT / "app/src/game/registry.json"
OUT = ROOT / "app/src/game/zone-successors.json"
PLAN = ROOT / "pipeline/world_plan.json"
NEAR_KM = 30.0


def git_registry(rev):
    out = subprocess.run(["git", "-C", str(MAPS), "show", f"{rev}:{REG_REL}"], capture_output=True)
    if out.returncode:
        return None
    return json.loads(out.stdout.decode("utf-8"))


def old_rows(history):
    """id -> {name, center} of every zone ever shipped (freeze.baseline) and, with history, of every commit that changed
    the registry."""
    rows = freeze.baseline(ROOT)
    if rows is None:
        sys.exit(f"{freeze.SHIPPED} or HEAD's registry cannot be read")
    if history:
        log = subprocess.run(["git", "-C", str(MAPS), "log", "--format=%H", "--", REG_REL], capture_output=True, text=True, check=True)
        revs = log.stdout.split()
        for i, rev in enumerate(revs):
            if i % 25 == 0:
                print(f"  {i}/{len(revs)} commits", file=sys.stderr)
            reg = git_registry(rev)
            for c in (reg or {}).get("cities", []):
                rows.setdefault(c["id"], freeze.shipped_row(c))
    return rows


def decode(flat, q):
    x, y = flat[0], flat[1]
    pts = [(x / q, y / q)]
    for i in range(2, len(flat) - 1, 2):
        x += flat[i]
        y += flat[i + 1]
        pts.append((x / q, y / q))
    return pts


def load_outlines(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for zid, rings in doc["zones"].items():
        rs = [decode(r, doc["q"]) for r in rings]
        xs = [p[0] for r in rs for p in r]
        ys = [p[1] for r in rs for p in r]
        if xs:
            out[zid] = (rs, (min(xs), min(ys), max(xs), max(ys)))
    return out


def inside(rings, x, y):
    hit = False
    for r in rings:
        j = len(r) - 1
        for i in range(len(r)):
            (xi, yi), (xj, yj) = r[i], r[j]
            if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
                hit = not hit
            j = i
    return hit


def km(a, b):
    kx = 111.32 * math.cos(math.radians((a[1] + b[1]) / 2))
    return math.hypot((a[0] - b[0]) * kx, (a[1] - b[1]) * 110.57)


def successor(centre, outlines, have):
    x, y = centre
    for zid, (rings, (x0, y0, x1, y1)) in outlines.items():
        if zid in have and x0 <= x <= x1 and y0 <= y <= y1 and inside(rings, x, y):
            return zid
    pad = NEAR_KM / 80.0
    best, best_km = None, NEAR_KM
    for zid, (rings, (x0, y0, x1, y1)) in outlines.items():
        if zid not in have or x < x0 - pad * 2 or x > x1 + pad * 2 or y < y0 - pad or y > y1 + pad:
            continue
        d = min(km(centre, p) for r in rings for p in r)
        if d < best_km:
            best, best_km = zid, d
    return best


def registered(registry=REGISTRY):
    return {c["id"] for c in json.loads(Path(registry).read_text(encoding="utf-8"))["cities"]}


def plan_rows(plan=PLAN):
    """Ids a successor may name though not registered: plan rows, registered when they gate."""
    return {r["id"] for r in json.loads(Path(plan).read_text(encoding="utf-8"))["metros"] if r.get("units")}


def dead(keys, table, live):
    """The keys whose chain through the table, followed as saveFile's zoneNow does, ends in no live zone (`live`:
    registered or planned ids): a loop, or an id with neither a zone nor an entry. An entry of none ends it on
    purpose. checks/removed-zone-ids.mjs holds the table to the same rule."""
    bad = []
    for start in keys:
        z, seen = start, set()
        while z is not None and z not in live:
            if z in seen or z not in table:
                bad.append(start)
                break
            seen.add(z)
            z = table[z]
    return sorted(bad)


def chosen(pairs, have, plan=PLAN, out=OUT):
    """{old: new or None}, refused unless each old id's chain, with these entries in and their ids gone, ends at a
    registered zone or a plan row (registered when it gates)."""
    out_path = Path(out)
    picks = {k: v or None for k, v in pairs.items()}
    table = {**(json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}), **picks}
    bad = dead(picks, table, (have | plan_rows(plan)) - set(picks))
    if bad:
        sys.exit("successors whose chain ends at no registered or planned zone: " + " ".join(f"{k}={picks[k]}" for k in bad))
    return picks


def merged(added, out=OUT, names=None):
    """The table with `added` in (an entry it names replaced), each printed."""
    out_path = Path(out)
    table = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    for zid, to in sorted(added.items()):
        was = f" (was {table[zid]})" if zid in table and table[zid] != to else ""
        print(f"{zid} ({(names or {}).get(zid, '?')}) -> {to}{was}")
    print(f"RESULT {len(added)} added, {len(table) + len([z for z in added if z not in table])} in the table")
    return {**table, **added}


def save(table, out=OUT):
    tmp = Path(out).with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(sorted(table.items())), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--history", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="ID=SUCCESSOR")
    ap.add_argument("--spec", action="append", default=[], metavar="SPEC.json")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--registry", default=str(REGISTRY))
    ap.add_argument("--outlines", default=str(ROOT / "data/packs/outlines.json"))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    have = registered(a.registry)
    out_path = Path(a.out)
    table = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    pairs = {}
    for f in a.spec:
        pairs.update(json.loads(Path(f).read_text(encoding="utf-8"))["retire"])
    for s in a.set:
        zid, _, to = s.partition("=")
        pairs[zid] = to
    added = chosen(pairs, have)
    rows = old_rows(a.history)
    rebuilt = freeze.rebuilding(ROOT)  # its gate puts it back: no guess for it
    gone = sorted(z for z in rows if z not in have and z not in table and z not in added and z not in rebuilt)
    if gone and not added:
        outlines = load_outlines(a.outlines)
        for zid in gone:
            added[zid] = successor(rows[zid]["center"], outlines, have)
    table = merged(added, a.out, {z: r.get("name", "?") for z, r in rows.items()})
    if added and not a.dry:
        save(table, a.out)


if __name__ == "__main__":
    main()
