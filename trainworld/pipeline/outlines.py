"""Pack boundaries shared by the education pipeline."""
import json

from market_rows import ROOT

PACKS = ROOT / "data/packs"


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
