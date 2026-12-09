"""T-3280: resort towns' visitors for the long-trip destination weight, pipeline/market_tourism.json.

    python pipeline/market_tourism.py           the towns from market_tourism.csv into market_tourism.json
    python pipeline/market_tourism.py --dry     printed, not written

`market_tourism.csv` is the hand table: one row per municipality (its JIS code), its visitors a year from its
prefecture's tourism report (or the town's own where the prefecture has no municipal table), with the year, what
the count is, the URL and the page or table, and (T-5959) its `spots`: where a merged municipality's resort lies
away from where its jobs are, the resort's own places as `name lon lat` separated by `;` (Kinosaki Onsen in
Toyooka). This script adds each town's outline (KSJ N03 2025, as cached by pipeline/japan.py under
data/raw/tier0/japan/, simplified to about 200 m) and its point (its first spot, else a point inside the
outline), and keeps the config keys of market_tourism.json (`on`, `beta`, `spot_km`, the notes) as they are.
market_zones.py reads the file: each town's visits a day times `beta` join the long-trip attraction of the
pack's sites inside its outline (within `spot_km` of a spot, where it has spots), by their jobs
(docs/regional.md 5.1 "Resort towns").
"""
import csv
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))  # a script run as `python -I` has no script folder on sys.path
TABLE = Path(__file__).parent / "market_tourism.csv"
OUT = Path(__file__).parent / "market_tourism.json"
MUNI = ROOT / "data/raw/tier0/japan"
SIMPLIFY_DEG = 0.002


def outlines():
    """{JIS code: shapely geometry} over every cached prefecture file."""
    from shapely.geometry import shape
    from geom import unite
    parts = {}
    for p in glob.glob(str(MUNI / "municipalities_*.geojson")):
        for f in json.loads(Path(p).read_text(encoding="utf-8"))["features"]:
            parts.setdefault(f["properties"]["code"], {}).setdefault(p, []).append(shape(f["geometry"]))
    # the same municipality sits in several cached sets; one set's features of each
    return {c: unite(next(iter(v.values()))).buffer(0) for c, v in parts.items()}


def rings(g):
    """A (multi)polygon as [[[lon, lat], ...] outer rings with their holes], rounded to 4 places."""
    polys = list(g.geoms) if g.geom_type == "MultiPolygon" else [g]
    r = lambda cs: [[round(x, 4), round(y, 4)] for x, y in cs]
    return [[r(p.exterior.coords)] + [r(h.coords) for h in p.interiors] for p in polys]


def spots(cell):
    """A row's `spots` cell as [[lon, lat], ...] (empty for none)."""
    out = []
    for s in filter(None, (p.strip() for p in cell.split(";"))):
        _, lon, lat = s.rsplit(" ", 2)
        out.append([float(lon), float(lat)])
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    from shapely.geometry import Point
    cfg = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"task": "T-3280", "on": False, "beta": 0.0}
    shapes = outlines()
    towns, total = [], 0.0
    with open(TABLE, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            g = shapes.get(r["code"])
            if g is None:
                raise SystemExit(f"{r['code']} {r['name']}: no N03 outline cached")
            s = g.simplify(SIMPLIFY_DEG, preserve_topology=True)
            sp = spots(r["spots"])
            for lon, lat in sp:
                if not s.contains(Point(lon, lat)):
                    raise SystemExit(f"{r['code']} {r['name']}: spot {lon} {lat} outside the town's outline")
            pt = Point(*sp[0]) if sp else s.representative_point()
            town = {"code": r["code"], "name": r["name_en"], "visitors": int(r["visitors"]), "year": r["year"],
                    "lon": round(pt.x, 4), "lat": round(pt.y, 4), "shape": rings(s)}
            if sp:
                town["spots"] = sp
            towns.append(town)
            total += int(r["visitors"])
    cfg["towns"] = towns
    print(f"{len(towns)} towns ({sum('spots' in t for t in towns)} with spots), {total / 1e6:.1f}M visitors a year, "
          f"beta {cfg.get('beta')}, spot_km {cfg.get('spot_km')}, on {cfg.get('on')}")
    if "--dry" not in sys.argv:
        part = OUT.with_suffix(".json.part")
        part.write_text(json.dumps(cfg, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
        part.replace(OUT)
        print("wrote", OUT, f"{OUT.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
