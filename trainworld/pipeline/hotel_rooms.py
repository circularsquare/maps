"""After the OSM sweep, run python pipeline/hotel_rooms.py [--dry] with current market rows.

data/built/hotels/rooms.json.gz holds [lon, lat, rooms] per occupied H3 r9 cell (about 0.1 km2, finer
than the zone files' 600 m squares), including hotels outside today's places. The country rates stay fixed between sweeps so that building
a place doesn't change all its neighbours. No trip weights or list strengths enter this file.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

import h3.api.basic_int as h3
import numpy as np
from scipy.spatial import cKDTree
import shapely

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "tools")]
import attractions_osm as osm
import market_rows
import progress
import shared_lock
import world_field

OUT = HERE.parent / "data/built/hotels/rooms.json.gz"


def read():
    """The table `build` makes: {"countries": {code: {"usual", "home"}}, "cells": [[lon, lat, rooms]]}."""
    if not OUT.exists():
        raise SystemExit(f"no {OUT}: run pipeline/hotel_rooms.py")
    return json.loads(gzip.decompress(shared_lock.read_bytes(OUT)))


def hotels(files):
    seen, points, sources = set(), [], []
    for source, records in osm.read_hotels(files):
        for oid, lon, lat, kind, rooms in records:
            if oid not in seen:
                seen.add(oid)
                points.append((lon, lat, kind, rooms))
                sources.append(source)
    if not points:
        raise SystemExit("No hotels found. Run attractions_osm.py run first.")
    return np.array(points, float), sources


def coverage(files):
    # A neighbouring extract can include hotels across a border. Require one
    # complete place in the country before treating its room count as a sample.
    return {m["iso2"] for m in osm.shipped() if all(osm.hotels_path(e) in files for e in m["extracts"])}


def locate(ids, lon, lat):
    """First containing place in row order, or -1. Index points so each outline is read just once."""
    tree = shapely.STRtree(shapely.points(lon, lat))
    place = np.full(len(lon), -1)
    for i, key in enumerate(ids):
        path = osm.PACKS / f"{key}.boundary.geojson"
        if not path.exists():
            continue
        obj = json.loads(shared_lock.read_bytes(path))
        for feature in obj.get("features", [obj]):
            shape = shapely.geometry.shape(feature.get("geometry", feature))
            hit = tree.query(shape, predicate="contains")
            place[hit[place[hit] < 0]] = i
    return place


def countries(codes, place, sources):
    # Outside the mapped places, use the extract's most frequent mapped country.
    counts = defaultdict(Counter)
    for i, src in zip(place, sources):
        if i >= 0:
            counts[src][codes[i]] += 1
    default = {src: min(c, key=lambda k: (-c[k], k)) for src, c in counts.items()}
    return np.array([codes[i] if i >= 0 else default.get(src, "") for i, src in zip(place, sources)])


def fill(points, country):
    """Geometric mean by kind, with 20 worldwide observations in each country and
    eight neutral observations in the local correction to that country's estimate."""
    lon, lat, kind, raw = points.T
    # Impossible sizes and two known bad counts in Houston and Sao Sebastiao.
    bad = (raw > 7500) | ((kind == osm.STAY.index("guest_house")) & (raw > 300)) | np.isin(raw, (3003, 2500))
    rooms = np.where(bad, 0., raw)
    xyz = world_field._unit(lon, lat) * 6371
    _, group = np.unique(country, return_inverse=True)
    for k, name in enumerate(osm.STAY):
        tagged = (kind == k) & (rooms > 0)
        missing = (kind == k) & (rooms == 0)
        if not missing.any():
            continue
        if not tagged.any():
            raise ValueError(f"No usable {name} room counts in the sweep")
        logs = np.log(rooms[tagged])
        g = group[tagged]
        n = np.bincount(g, minlength=group.max() + 1)
        base = (np.bincount(g, logs, minlength=len(n)) + 20 * logs.mean()) / (n + 20)
        residual = logs - base[g]
        tree = cKDTree(xyz[tagged])
        # Bound the number of neighbour lists in memory in dense tourist areas.
        indices = np.flatnonzero(missing)
        for start in range(0, len(indices), 10000):
            batch = indices[start:start + 10000]
            near = tree.query_ball_point(xyz[batch], 25)
            local = [residual[ix].sum() / (len(ix) + 8) if ix else 0 for ix in near]
            rooms[batch] = np.exp(base[group[batch]] + local)
    return rooms


def cells(lon, lat, rooms):
    # Use the hotels' mean point, since coastal cells often have their centre at sea.
    keys = [h3.latlng_to_cell(y, x, 9) for x, y in zip(lon, lat)]
    _, group, count = np.unique(keys, return_inverse=True, return_counts=True)
    x = np.bincount(group, lon) / count
    y = np.bincount(group, lat) / count
    return np.column_stack((x.round(6), y.round(6), np.bincount(group, rooms).round(6))).tolist()


def rates(rows, mapped_rooms, targets, covered):
    people, rooms, visitors = Counter(), Counter(), Counter()
    for row, amount in zip(rows.values(), mapped_rooms):
        c = row["country"]
        people[c] += row["pop"]
        rooms[c] += amount
    for pair, legs in targets.items():
        origin, dest = pair.split(">")
        # Daily legs per million residents of the origin's places, to the destination's places only, so visitors
        # and `people` are of the same built part. Two legs per visit.
        visitors[dest] += legs * people[origin] / 1e6 * 365 / 2
    return {c: {"usual": rooms[c] / p, "home": 1.9 * p / (1.9 * p + visitors[c])}
            for c, p in sorted(people.items()) if c in covered and p and rooms[c]}


def build():
    with progress.Progress("hotels") as pr:
        files = set(osm.HOTELS.glob("*.json.gz"))
        points, sources = hotels(files)
        pr.note(f"placing {len(points):,} hotels")
        rows = market_rows.load()
        codes = [r["country"] for r in rows.values()]
        lon, lat = points[:, :2].T
        place = locate(rows, lon, lat)
        pr.note("filling missing counts")
        rooms = fill(points, countries(codes, place, sources))
        mapped = place >= 0
        totals = np.bincount(place[mapped], rooms[mapped], minlength=len(rows))
        targets = json.loads((HERE / "border_factors.json").read_bytes())["targets"]
        by_country = rates(rows, totals, targets, coverage(files))
        over = sum(n > r["pop"] * by_country[c]["usual"] for r, c, n in zip(rows.values(), codes, totals)
                   if c in by_country)
        pr.note(f"{rooms.sum():,.0f} rooms, {totals.sum():,.0f} mapped, {over:,} places above usual")
        print("No rate:", sorted(set(codes) - by_country.keys()))
        packed = cells(lon, lat, rooms)
        pr.note(f"{len(packed):,} cells")
        return {"countries": by_country, "cells": packed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
    data = build()
    if not args.dry:
        raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
        shared_lock.write_atomic(OUT, gzip.compress(raw, mtime=0))


if __name__ == "__main__":
    main()
