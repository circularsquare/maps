"""T-1192 (notes/T-1178.md): zone lines that run through one continuous city, and the commute factor
across each, written to `borders.json`'s `seamless` list for the joint gravity.

    python pipeline/seams.py          the list, written into pipeline/borders.json (left alone when it is unchanged)
    python pipeline/seams.py --dry    printed only

Every join runs it first (world_run.py, T-2112). It prints the pairs whose factor moved, and a last RESULT line
naming them.
A pair of registered packs of one country is seamless when more than `KM_FLOOR` km of the line
between them runs through city: pairs of edge-neighbouring (or 1-pixel river-gap bridged) GHS-POP
2025 1 km pixels (scaled to census totals where configured), one in each pack, both of `URBAN` people or more and in one urban centre (pixels
of `URBAN`+ joined edge to edge or across 1-pixel non-urban gaps, clusters of `CENTRE_MIN`+); each
pixel pair is about 1 km of line. The factor eases from the country's ordinary line factor
up to 1 by the product of two linear ramps: line length
from `KM_FLOOR` to `KM_FULL` km, and the smaller side's people of the shared centre from
`SIDE_FLOOR` to `SIDE_FULL`. National lines and countries in `domestic_taper_off` (US always off)
are left out. Only the pixels inside each boundary are kept between joins.
"""
import collections
import hashlib
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
# `python -I` (how runs call it) leaves the script's own folder off the path, where world_plan lives
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import shapely  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402

from borders import line_factor  # noqa: E402
from geom import unite  # noqa: E402
import kept  # noqa: E402
import shared_lock  # noqa: E402
import world_plan as wp  # noqa: E402

BORDERS = wp.ROOT / "pipeline/borders.json"
PIXELS = wp.ROOT / "data/work/shape_cache/seam_pixels.pkl"
URBAN = 1500.0          # people a km2 (GHSL's urban centre)
CENTRE_MIN = 50000.0    # people of an urban centre
KM_FLOOR = 5.0          # km of line through one urban centre where the lift starts
KM_FULL = 10.0          # ... and where the length ramp reaches 1 (keeps 10+ km pairs at full lift)
SIDE_FLOOR = 50000.0    # the smaller side's people of that centre where the lift starts
SIDE_FULL = 200000.0    # ... and where the population ramp reaches 1


def boundary(data):
    gj = json.loads(data)
    feats = gj["features"] if gj.get("type") == "FeatureCollection" else [gj]
    parts = [shapely.make_valid(shapely.geometry.shape(f.get("geometry", f))) for f in feats]
    parts = [q for g in parts for q in shapely.get_parts(g) if q.geom_type in ("Polygon", "MultiPolygon")]
    return wp.to_moll(unite(parts) if len(parts) > 1 else parts[0])


def zone_pixels(data, pop):
    g = boundary(data)
    x, y, p = pop.pixels(g.bounds)
    m = p >= URBAN
    x, y, p = x[m], y[m], p[m]
    shapely.prepare(g)
    m = shapely.contains_xy(g, x, y)
    col = np.round((x[m] - pop.X0) / pop.PIX - 0.5).astype(np.int64)
    row = np.round((pop.Y0 - y[m]) / pop.PIX - 0.5).astype(np.int64)
    return row * pop.W + col, p[m]


def urban_pixels(reg, pop, dry=False):
    """(pixel key, people, pack index) of every URBAN+ pixel inside a pack, the first pack winning."""
    stamp = (kept.code_version(__file__), pop.people_stamp())
    old = kept.load_stamped(PIXELS, stamp, "zones")
    if old is None:
        wp.log("seam pixel cache missing, unreadable or stale")
        old = {}
    zones = {}
    made = 0
    keys, ppl, pk, meta = [], [], [], []
    for c in reg:
        pid = c["id"]
        path = wp.PACKS / f"{pid}.boundary.geojson"
        if not path.exists():
            continue
        h = shared_lock.read_json(wp.PACKS / f"{pid}.json")
        data = shared_lock.read_bytes(path)
        digest = hashlib.sha256(data).digest()
        if pid in old and old[pid][0] == digest:
            zones[pid] = old[pid]
        else:
            zones[pid] = (digest, *zone_pixels(data, pop))
            made += 1
        _, k, p = zones[pid]
        keys.append(k)
        ppl.append(p)
        pk.append(np.full(len(k), len(meta), np.int32))
        meta.append({"id": pid, "country": h.get("country") or c.get("country"), "regions": (h.get("regions") or {}).get("ids", [])})
    if old and made and made == len(meta):
        wp.log("all registered boundaries are new or changed")
    wp.log(f"seam pixels: {made} zones worked out, {len(meta) - made} kept")
    if not dry and (made or zones.keys() != old.keys()):
        kept.dump(PIXELS, {"stamp": stamp, "zones": zones})
    if not any(map(len, keys)):
        return np.empty(0, np.int64), np.empty(0, np.float32), np.empty(0, np.int32), meta
    key, ppl, pk = np.concatenate(keys), np.concatenate(ppl), np.concatenate(pk)
    o = np.argsort(key, kind="stable")
    key, ppl, pk = key[o], ppl[o], pk[o]
    keep = np.r_[True, key[1:] != key[:-1]]
    return key[keep], ppl[keep], pk[keep], meta


def seams(key, ppl, pk, W):
    """Per pack pair: km of line through one urban centre, and that centre's people on each side.
    Bridges 1-pixel non-urban gaps (e.g. rivers) along cardinal axes before finding connected centres."""
    n = len(key)
    if n == 0:
        return collections.defaultdict(lambda: {"km": 0, "side": 0.0})
    ea, eb = [], []
    col = key % W
    for off in (1, W):
        j1 = np.minimum(np.searchsorted(key, key + off), n - 1)
        ok1 = key[j1] == key + off
        if off == 1:
            ok1 &= col < W - 1
        ea.append(np.nonzero(ok1)[0])
        eb.append(j1[ok1])
        # Close 1-pixel non-urban gaps (e.g. rivers) when the middle pixel is absent
        j2 = np.minimum(np.searchsorted(key, key + 2 * off), n - 1)
        ok2 = (~ok1) & (key[j2] == key + 2 * off)
        if off == 1:
            ok2 &= col < W - 2
        ea.append(np.nonzero(ok2)[0])
        eb.append(j2[ok2])
    ea, eb = np.concatenate(ea), np.concatenate(eb)
    _, lab = connected_components(coo_matrix((np.ones(len(ea)), (ea, eb)), shape=(n, n)), directed=False)
    cpop = np.bincount(lab, weights=ppl)
    side = collections.defaultdict(float)
    for l_, k, v in zip(lab.tolist(), pk.tolist(), ppl.tolist()):
        side[(l_, k)] += v
    out = collections.defaultdict(lambda: {"km": 0, "side": 0.0})
    x = (pk[ea] != pk[eb]) & (cpop[lab[ea]] >= CENTRE_MIN)
    for a, b, l_ in zip(pk[ea][x].tolist(), pk[eb][x].tolist(), lab[ea][x].tolist()):
        s = out[(min(a, b), max(a, b))]
        s["km"] += 1
        s["side"] = max(s["side"], min(side[(l_, a)], side[(l_, b)]))
    return out


def _pack_keys(m, shared):
    """Region keys owned solely by pack `m`: its pack id for tier-0 single-region packs,
    else `CC:region` for each region not shared with another pack of the same country."""
    if m["regions"] == ["00"]:
        return [m["id"]]
    cc = (m["country"] or "").upper()
    return [f"{cc}:{r}" for r in sorted(set(m["regions"])) if (cc, r) not in shared]


def pairs_from_seams(seam_map, meta, borders):
    counts = collections.Counter()
    for m in meta:
        if m["regions"] != ["00"]:
            cc = (m["country"] or "").upper()
            for r in set(m["regions"]):
                counts[(cc, r)] += 1
    shared = {k for k, n in counts.items() if n > 1}
    off = {c.upper() for c in borders.get("domestic_taper_off", ["US"])} | {"US"}
    pairs = []
    for (a, b), s in seam_map.items():
        A, B = meta[a], meta[b]
        cc = (A["country"] or "").upper()
        if A["country"] != B["country"] or cc in off or s["km"] <= KM_FLOOR or s["side"] <= SIDE_FLOOR:
            continue
        base = line_factor(cc, borders)
        t_km = min(1.0, (s["km"] - KM_FLOOR) / (KM_FULL - KM_FLOOR))
        t_side = min(1.0, (s["side"] - SIDE_FLOOR) / (SIDE_FULL - SIDE_FLOOR))
        t = t_km * t_side
        factor = round(base + t * (1 - base), 3)
        side = int(round(s["side"], -3))
        for ka in _pack_keys(A, shared):
            for kb in _pack_keys(B, shared):
                ids = sorted((ka, kb))
                pairs.append({"a": ids[0], "b": ids[1], "factor": factor, "km": s["km"], "side": side})
    pairs.sort(key=lambda p: (-p["factor"], -p["km"], p["a"], p["b"]))
    return pairs


def find_pairs(reg, pop, dry=False):
    key, ppl, pk, meta = urban_pixels(reg, pop, dry)
    wp.log(f"{len(key):,} urban pixels in {len(meta):,} packs")
    seam_map = seams(key, ppl, pk, pop.W)
    borders = shared_lock.read_json(BORDERS)
    return pairs_from_seams(seam_map, meta, borders), borders


def factor_changes(old, new):
    """The pairs whose factor differs between two lists (a pair in one list only counts as the line's
    ordinary factor in the other): what a solve can see. km and side moving alone changes no solve."""
    f_old, f_new = {(p["a"], p["b"]): p["factor"] for p in old}, {(p["a"], p["b"]): p["factor"] for p in new}
    return sorted(k for k in f_old.keys() | f_new.keys() if f_old.get(k) != f_new.get(k))


def main():
    dry = "--dry" in sys.argv
    reg = json.loads(wp.REGISTRY.read_text(encoding="utf-8"))["cities"]
    pairs, borders = find_pairs(reg, wp.Pop(), dry)
    for p in pairs:
        wp.log(f"  {p['a']}-{p['b']}: {p['km']} km of line through city, {p['side'] / 1e6:.2f}M on the smaller side, factor {p['factor']}")
    wp.log(f"{len(pairs)} seamless pairs, {sum(p['factor'] == 1 for p in pairs)} at 1")
    old = borders.get("seamless", [])
    old_f, new_f = {(p["a"], p["b"]): p["factor"] for p in old}, {(p["a"], p["b"]): p["factor"] for p in pairs}
    moved = factor_changes(old, pairs)
    for k in moved:
        wp.log(f"  factor of {k[0]}-{k[1]}: {old_f.get(k, 'ordinary')} -> {new_f.get(k, 'ordinary')}")
    wp.log(f"{len(moved)} pairs with a new factor; a solve holding either pack is stale until it runs again" if moved else "no pair has a new factor")
    # the step's result for the join (world_run.py): the pairs, so it can tell which solves are stale
    print("RESULT " + json.dumps({"changed": [list(k) for k in moved]}), flush=True)
    if dry or pairs == old:
        return
    borders["seamless"] = pairs
    # one key a line, one pair a line, as the file was written by hand
    lines = []
    for k, v in borders.items():
        if k == "seamless":
            body = ",\n".join("    " + json.dumps(p, ensure_ascii=False) for p in v)
            lines.append(f'  "seamless": [\n{body}\n  ]')
        else:
            lines.append(f"  {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}")
    tmp = BORDERS.with_suffix(".json.tmp")
    tmp.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")
    os.replace(tmp, BORDERS)
    wp.log(f"wrote {BORDERS}")


if __name__ == "__main__":
    main()
