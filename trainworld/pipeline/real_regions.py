"""Write which region each station of a finished country network is in, beside its save (docs/architecture.md "Real networks").

python pipeline/real_regions.py [city ...]  (all shipped networks with regions by default)

`realnet.py ship` and `resave` write it too. After a build, cut the network to every region and pair of regions and read
what it says: `realcut <save> <regions.json>`, the save unpacked first (`gzip -dc`).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import outlines
import readsave
import real_names
import realconfig
import realnet
import shared_lock


def mercator(lon, lat):
    """The save's world Mercator, which keeps shapes, so the nearest outline is the nearest on the ground."""
    return realnet.R_EARTH * np.radians(lon), realnet.R_EARTH * np.arcsinh(np.tan(np.radians(lat)))


def build(nodes, regions):
    """{region: [[x, y], ...]} in whole millimetres: each station in the first of `regions` it is inside, else the nearest."""
    from shapely.geometry import Point
    from shapely.ops import transform
    geoms, of, _ = outlines.outlines(regions)
    if missing := set(regions) - set(of):
        raise ValueError(f"no outline for {', '.join(sorted(missing))}")
    shapes = [(transform(mercator, g), region) for g, region in zip(geoms, of)]
    out, seen = {r: [] for r in regions}, {}
    for node in nodes:
        if not node.get("name"):
            continue
        name, x, y = real_names.station_key(node)
        if (x, y) in seen:
            raise ValueError(f"{name} and {seen[x, y]} are at one place")
        seen[x, y] = name
        at = Point(node["x"], node["y"])
        out[min(shapes, key=lambda s: s[0].distance(at))[1]].append([x, y])
    return out


def write(city, save, path):
    """Whether the network has regions; nothing is written for one without."""
    regions = realconfig.entry(city).get("regions")
    if not regions:
        return False
    data = build(readsave.read(save)["nodes"], regions)
    shared_lock.write_atomic(path, json.dumps(data, separators=(",", ":")).encode())
    print(f"{city}: {', '.join(f'{r} {len(rows)}' for r, rows in data.items())} stations", flush=True)
    return True


if __name__ == "__main__":
    folder = Path(realnet.PACKS, "real")
    for city in sys.argv[1:] or realnet.SHIPPED:
        if city not in realnet.SHIPPED:
            sys.exit(f"{city} is not a shipped real network")
        write(city, folder / (city + ".save"), folder / (city + ".regions.json"))
