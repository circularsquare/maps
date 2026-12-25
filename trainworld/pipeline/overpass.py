"""OSM element caches, polygon geometry and realnet's rate-limited queries.
Data (c) OpenStreetMap contributors, ODbL."""
import gzip
import json
import os
import re
import time

import requests

import shared_lock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
# Overpass answers a bare client with 406 or a false 429; a descriptive agent, no personal details.
UA = {"User-Agent": "trainworld-pipeline/0.1 (rail game data build; python-requests)"}
OVERPASS = "https://overpass-api.de/api/interpreter"
STATUS = "https://overpass-api.de/api/status"


def cache_path(name):
    """The cache file for `name` on disk (gzipped first, T-2554), or None."""
    for ext in (".json.gz", ".json"):
        path = os.path.join(RAW, name + ext)
        if os.path.exists(path):
            return path
    return None


def cache_bytes(name):
    """The cache's JSON text as bytes, the same for a gzipped file as for the plain one it came from
    (packs record a hash of it)."""
    path = cache_path(name)
    if path is None:
        raise FileNotFoundError(os.path.join(RAW, name + ".json.gz"))
    with (gzip.open if path.endswith(".gz") else open)(path, "rb") as f:
        return f.read()


def read_cache(name):
    return json.loads(cache_bytes(name))


def write_cache(name, data):
    path = os.path.join(RAW, name + ".json.gz")
    os.makedirs(os.path.dirname(path), exist_ok=True)  # a sub-folder (t196/) deleted after use
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(data, f)
    os.replace(tmp, path)
    plain = os.path.join(RAW, name + ".json")
    if os.path.exists(plain):
        os.remove(plain)


def query(name, q):
    """Wait up to ten minutes across all attempts for the server to offer a slot."""
    with shared_lock.held("overpass", name):
        remaining = 600
        last = "no status"
        for attempt in range(6):
            deadline = time.monotonic() + remaining
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise SystemExit(f"{name}: Overpass failed waiting for a slot: {last}")
                try:
                    r = requests.get(STATUS, headers=UA, timeout=min(30, left))
                    last = f"HTTP {r.status_code} {r.text.strip()}"
                    if r.status_code == 200 and re.search(r"(?m)^[1-9]\d* slots? available now\.?\s*$", r.text):
                        remaining = deadline - time.monotonic()
                        break
                except requests.RequestException as ex:
                    last = str(ex)
                print(f"  {name}: waiting for Overpass: {last}", flush=True)
                time.sleep(max(0, min(10, deadline - time.monotonic())))
            try:
                r = requests.post(OVERPASS, data={"data": q}, headers=UA, timeout=600)
                last = f"HTTP {r.status_code}"
                if r.status_code == 200:
                    data = r.json()
                    if isinstance(data, dict) and str(data.get("remark", "")).lower().startswith("runtime error"):
                        last = data["remark"]
                    elif isinstance(data, dict) and isinstance(data.get("elements"), list):
                        return data
                    else:
                        last = "unreadable answer"
            except requests.RequestException as ex:
                last = str(ex)
            print(f"  {name}: Overpass: {last}", flush=True)
            if attempt < 5:
                time.sleep(10)
        raise SystemExit(f"{name}: Overpass failed after 6 tries: {last}")


def polygon(el):
    """A closed way's or a multipolygon relation's lon/lat polygon from `out geom`, else None.
    A relation needs `out geom` with body verbosity: `out geom tags` leaves out its members."""
    from shapely.geometry import Polygon
    from shapely.ops import polygonize
    from geom import overlay, unite
    from shapely.geometry import LineString
    from shapely import make_valid
    if el["type"] == "way":
        g = el.get("geometry") or []
        if len(g) >= 4 and g[0] == g[-1]:
            p = make_valid(Polygon([(v["lon"], v["lat"]) for v in g]))
            return p if p.area > 0 else None
        return None
    if el["type"] == "relation":
        # an empty role is an outer ring in older multipolygons
        outer = [LineString([(v["lon"], v["lat"]) for v in m["geometry"]])
                 for m in el.get("members", []) if m.get("role") in ("outer", "") and len(m.get("geometry") or []) >= 2]
        inner = [LineString([(v["lon"], v["lat"]) for v in m["geometry"]])
                 for m in el.get("members", []) if m.get("role") == "inner" and len(m.get("geometry") or []) >= 2]
        polys = list(polygonize(unite(outer))) if outer else []
        if not polys:
            return None
        p = unite(polys)
        holes = list(polygonize(unite(inner))) if inner else []
        if holes:
            p = overlay(p, "difference", unite(holes))
        p = make_valid(p)
        return p if p.area > 0 else None
    return None


def area_m2(geom):
    """Area of a lon/lat polygon in square metres (local equirectangular; fine at city scale)."""
    import numpy as np
    from shapely.ops import transform
    lat0 = geom.centroid.y
    k = np.cos(np.radians(lat0))
    r = 6371008.8
    return transform(lambda x, y: (np.radians(x) * r * k, np.radians(y) * r), geom).area
