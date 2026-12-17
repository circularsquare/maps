"""T-6732: each market place's resort factor excess, the `places` table of pipeline/market_pull.json.

    python pipeline/market_pull.py           the table worked out again and written into market_pull.json
    python pipeline/market_pull.py --dry     printed, not written

Beach and resort towns (`resorts`, pipeline/market_resorts.json from Wikidata) give their place an excess of
`resorts.excess` times the share of its people living in them over `resorts.share` (at most 1). The rule reads
the excess as a far-part attraction factor `exp(gamma x excess)` (market_zones.py, intercity.rs, marketRule.ts),
unfaded, with `gamma` within a country, `gamma_x` across a border, and none for residents of `off`.

Reads pipeline/market_resorts.json, data/packs/<id>.boundary.geojson and the market rows (people). Rerun before
a world rebuild when the zones or resort towns change; the rebuild reads the table.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import market_rows

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path(__file__).parent / "market_pull.json"
RESORTS = Path(__file__).parent / "market_resorts.json"
PACKS = ROOT / "data/packs"


def load():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def outlines(ids):
    """Each zone's outline (shapely), those with a boundary file, and a tree over them."""
    from shapely.geometry import shape
    from shapely.strtree import STRtree
    geoms, of = [], []
    for z in ids:
        p = PACKS / f"{z}.boundary.geojson"
        if not p.exists():
            continue
        g = json.loads(p.read_text(encoding="utf-8"))
        for f in (g["features"] if g.get("type") == "FeatureCollection" else [g]):
            geoms.append(shape(f.get("geometry", f)).buffer(0))
            of.append(z)
    return geoms, of, STRtree(geoms)


def locate(points, geoms, of, tree):
    """The zone holding each (lon, lat), or None."""
    from shapely.geometry import Point
    out = []
    for lon, lat in points:
        pt, hit = Point(lon, lat), None
        for k in tree.query(pt):
            if geoms[k].contains(pt):
                hit = of[k]
                break
        out.append(hit)
    return out


def table(cfg, rows):
    """The places table {zone: [excess, why]} from beach and resort towns (pipeline/market_resorts.json)."""
    ids = list(rows)
    geoms, of, tree = outlines(ids)
    resort_people = {}
    if RESORTS.exists():
        res = json.loads(RESORTS.read_text(encoding="utf-8"))["towns"]
        for z, r in zip(locate([(r["lon"], r["lat"]) for r in res], geoms, of, tree), res):
            if z is not None:
                resort_people[z] = resort_people.get(z, 0.0) + (r.get("pop") or cfg["resorts"]["pop_unknown"])
    out = {}
    for z in ids:
        if z not in resort_people:
            continue
        pop = max(rows[z]["pop"], 1.0)
        ex = cfg["resorts"]["excess"] * min(1.0, resort_people[z] / pop / cfg["resorts"]["share"])
        if ex >= 0.01:
            out[z] = [round(ex, 3), f"resorts {resort_people[z] / pop:.0%} of its people"]
    return out


def main():
    cfg = load()
    rows = market_rows.load(ROOT)
    places = table(cfg, rows)
    cfg["places"] = dict(sorted(places.items()))
    pulls = sorted(places.items(), key=lambda kv: -kv[1][0])
    print(f"{len(places)} places with a resort excess")
    for z, (e, why) in pulls[:15]:
        print(f"  {z} {e:.2f} {why}")
    if "--dry" not in sys.argv:
        part = CONFIG.with_suffix(".json.part")
        part.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        part.replace(CONFIG)
        print("wrote", CONFIG)


if __name__ == "__main__":
    main()
