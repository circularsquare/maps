"""T-1762: every zone row (any status) whose plan origin lies outside the unit it leads with (source.unit_names[0]),
with the distance; all countries whose units are geoBoundaries, NUTS3, ITL3 or Census counties.
Grouped zones (source.groups: Korea, Malaysia, Iran, Bangladesh, Ukraine, New Zealand ...) lead with their
first unit, a ward or mukim that need not be where the zone's town is (T-4688: Wellington "194 km" and Christchurch
"428 km" off an "Area Outside Ward"); their origin is measured from the union of the row's own units instead.
T-2251: then every registered zone whose centre (where a jump lands, and so the zone the view focuses) lies outside its
own shown outline (data/packs/outlines.json), with the zone whose outline holds it. Units say nothing of this: India's
Ujiarpur led with its own unit while its centre sat in Hajipur's outline.
python checks/zone_origins.py [plan.json] > list"""
import json
import sys
from pathlib import Path

import shapely
from shapely.geometry import Point, shape
from shapely.ops import transform
import pyproj

sys.stdout.reconfigure(encoding="utf-8")
TW = Path(__file__).resolve().parents[1]
planp = Path(sys.argv[1]) if len(sys.argv) > 1 else TW / "pipeline/world_plan.json"
plan = json.loads(planp.read_text(encoding="utf-8"))
real = json.loads((TW / "pipeline/world_plan.json").read_text(encoding="utf-8"))
tr = pyproj.Transformer.from_crs(4326, "ESRI:54009", always_xy=True).transform
cache = {}


def units_of(iso):
    if iso in cache:
        return cache[iso]
    src = real["unit_sources"][iso]
    out = {}
    if src["kind"] == "geoBoundaries":  # as the preflight reads them: every level, Malaysia's far parts split
        sys.path.insert(0, str(TW / "checks"))
        import country_preflight
        out = country_preflight.units_of(iso, src)
    elif src["kind"] == "NUTS3":
        for f in json.loads((TW / src["file"]).read_text(encoding="utf-8"))["features"]:
            pr = f["properties"]
            out[pr.get("NUTS_ID") or pr.get("id")] = (pr.get("NAME_LATN") or pr.get("NUTS_NAME"), shape(f["geometry"]))
    elif src["kind"] == "ITL3":
        for f in json.loads((TW / src["file"]).read_text(encoding="utf-8"))["features"]:
            pr = f["properties"]
            out[pr.get("ITL325CD")] = (pr.get("ITL325NM"), shape(f["geometry"]))
    cache[iso] = out
    return out


rows = 0
bad = {}
for r in plan["metros"]:
    if r.get("kind") != "zone" or not r.get("units"):
        continue
    iso = list(r["units"])[0]
    gs = units_of(iso)
    if not gs:
        bad[iso] = bad.get(iso, 0) + 1
        continue
    names = (r.get("source") or {}).get("unit_names") or [r["name"]]
    if (r.get("source") or {}).get("groups"):
        held = [gs[i][1] for i in r["units"][iso] if i in gs]
        if not held:
            bad[iso] = bad.get(iso, 0) + 1
            continue
        rows += 1
        o = Point(*r["origin"])
        g = shapely.union_all(held)
        if not g.buffer(1e-9).contains(o):
            d = transform(tr, g).distance(transform(tr, o)) / 1000
            print(f"{d:6.0f} km {iso} {r['id']} {r['name']} ({r['people'] / 1e6:.2f}M) {r.get('status')} outside its own units")
        continue
    lead = next((i for i in r["units"][iso] if i in gs and gs[i][0] == names[0]), None)
    if lead is None:
        lead = next((i for i in r["units"][iso] if i in gs), None)
    if lead is None:
        bad[iso] = bad.get(iso, 0) + 1
        continue
    rows += 1
    g = gs[lead][1]
    o = Point(*r["origin"])
    if not g.buffer(1e-9).contains(o):
        d = transform(tr, g).distance(transform(tr, o)) / 1000
        print(f"{d:6.0f} km {iso} {r['id']} {r['name']} ({r['people'] / 1e6:.2f}M) {r.get('status')} lead {names[0]}")
print("checked", rows, "zone rows; units not found:", bad)


def shown_centres():
    from shapely import STRtree
    from shapely.geometry import Polygon
    reg = json.loads((TW / "app/src/game/registry.json").read_text(encoding="utf-8"))
    doc = json.loads((TW / "data/packs/outlines.json").read_text(encoding="utf-8"))
    q = doc["q"]
    ids, polys = [], []
    for cid, rings in doc["zones"].items():
        for flat in rings:
            xy, x, y = [], 0, 0
            for i in range(0, len(flat), 2):
                x += flat[i]
                y += flat[i + 1]
                xy.append((x / q, y / q))
            ids.append(cid)
            polys.append(Polygon(xy).buffer(0))
    tree = STRtree(polys)
    n = 0
    for c in reg["cities"]:
        if c["id"] not in doc["zones"]:
            continue
        n += 1
        p = Point(*c["center"])
        held = {}
        for k in tree.query(p, predicate="intersects"):  # a ring inside a ring is a hole: odd counts hold the point
            held[ids[k]] = held.get(ids[k], 0) + 1
        holders = sorted(z for z, k in held.items() if k % 2)
        if c["id"] not in holders:
            print(f"centre outside its outline: {c['id']} {c['name']} {c.get('country')} at {c['center']}, "
                  f"in {', '.join(holders) or 'no zone'}")
    print("checked", n, "registered zones' centres against their shown outlines")


shown_centres()
