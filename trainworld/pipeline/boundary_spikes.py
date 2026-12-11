"""T-4722: pack outlines without spikes. A zone's outline came out with a hairline spike (Karbala's ran 59 km across the
zone and drew as a stray line; 85 of 4,920 outlines had one): the ring walks out along a line and back on it. A spike
has no area, so taking its tip off changes no figure.

    python -I pipeline/boundary_spikes.py scan [ids]   the packs whose boundary has a spike tip
    python -I pipeline/boundary_spikes.py fix [ids]    their boundary files written again without them (area change
                                                       over AREA_TOL, or an invalid result: that file is left as it is)

tier0.build_boundary calls `without_spikes`, so a boundary written from now on has none. Coordinates are lon/lat.
"""
import glob
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import shapely
from shapely import make_valid
from shapely.geometry import mapping, shape

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shared_lock  # noqa: E402

PACKS =Path(__file__).resolve().parents[1] / "data" / "packs"
TIP_DEG = 1.0  # a vertex where the ring turns back by all but this many degrees is a tip
TIP_KM = 2.0  # of the edges either side of it, the shorter is at least this long (shorter ones are no stray line)
AREA_TOL = 1e-3  # the share of its area a boundary may change by


def _tips(xy):
    """Indices of the ring's tip vertices (xy: closed ring as an array, last row repeats the first)."""
    pts = xy[:-1]
    if len(pts) < 4:
        return np.zeros(0, dtype=int)
    k = math.cos(math.radians(float(pts[:, 1].mean())))
    a, b, c = np.roll(pts, 1, axis=0), pts, np.roll(pts, -1, axis=0)
    v1, v2 = (a - b) * [k, 1.0], (c - b) * [k, 1.0]
    n1, n2 = np.hypot(*v1.T), np.hypot(*v2.T)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = (v1 * v2).sum(axis=1) / (n1 * n2)
    return np.flatnonzero((cos > math.cos(math.radians(TIP_DEG))) & (np.minimum(n1, n2) * 111.0 >= TIP_KM))


def _ring(coords):
    xy = np.asarray(coords, dtype=float)
    while len(xy) > 4:
        tips = _tips(xy)
        if not len(tips):
            break
        pts = np.delete(xy[:-1], tips[0], axis=0)  # one at a time: taking a tip off can leave the next one
        xy = np.vstack([pts, pts[:1]])
    return xy


def has_spike(geom):
    return any(len(_tips(np.asarray(r.coords))) for p in shapely.get_parts(geom) if p.geom_type == "Polygon"
               for r in [p.exterior, *p.interiors])


def without_spikes(geom):
    """geom (Polygon or MultiPolygon, lon/lat) with every spike tip taken off its rings; geom itself when it has none
    or when the result would be invalid or change the area by AREA_TOL or more."""
    if not has_spike(geom):
        return geom
    out = []
    for p in shapely.get_parts(geom):
        if p.geom_type != "Polygon":
            continue
        shell = _ring(p.exterior.coords)
        holes = [h for h in (_ring(i.coords) for i in p.interiors) if len(h) >= 4]
        if len(shell) >= 4:
            out.append(shapely.Polygon(shell, holes))
    new = shapely.MultiPolygon(out) if len(out) != 1 else out[0]
    if new.is_empty or abs(new.area - geom.area) > AREA_TOL * geom.area:
        return geom
    return new if new.is_valid else (make_valid(new) if abs(make_valid(new).area - geom.area) <= AREA_TOL * geom.area else geom)


def _paths(ids):
    return [str(PACKS / f"{i}.boundary.geojson") for i in ids] if ids else sorted(glob.glob(str(PACKS / "*.boundary.geojson")))


def main(argv):
    cmd, ids = (argv[0] if argv else ""), argv[1:]
    if cmd not in ("scan", "fix"):
        raise SystemExit(__doc__)
    found = fixed = 0
    for path in _paths(ids):
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        feats = doc["features"] if "features" in doc else [doc]
        changed = False
        for ft in feats:
            g = shape(ft["geometry"])
            if not has_spike(g):
                continue
            found += 1
            new = without_spikes(g)
            print(f"{os.path.basename(path).split('.')[0]}: spike" + ("" if new is not g else " (left: the result changed the area or was invalid)"), flush=True)
            if cmd == "fix" and new is not g:
                ft["geometry"] = mapping(new)
                changed = True
                fixed += 1
        if changed:
            with open(path + ".part", "w", encoding="utf-8") as f:
                json.dump(doc, f, separators=(",", ":"))
            shared_lock.replace_atomic(path + ".part", path)
    print(f"{found} boundaries with a spike" + (f", {fixed} written again" if cmd == "fix" else ""), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
