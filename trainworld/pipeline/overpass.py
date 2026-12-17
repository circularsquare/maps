"""One cached Overpass request (T-142: airport terminals, medical facilities). The answer is kept
in `data/raw/<name>.json.gz` (older caches: `.json`, read as they are); delete it to refetch. Data
(c) OpenStreetMap contributors, ODbL."""
import gzip
import json
import os
import time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
# Overpass answers a bare client with 406 or a false 429; a descriptive agent, no personal details.
UA = {"User-Agent": "trainworld-pipeline/0.1 (rail game data build; python-requests)"}
# tried in turn; 2026-10-12 the main instance answered 504 to every park tile while private.coffee
# answered in seconds (T-196), so it goes first
OVERPASS = ["https://overpass.private.coffee/api/interpreter", "https://overpass-api.de/api/interpreter",
            "https://overpass.kumi.systems/api/interpreter", "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]
STATUS = "https://overpass-api.de/api/status"


def bbox_of(geom, pad=0.0):
    """Overpass's (south, west, north, east) for a lon/lat geometry."""
    w, s, e, n = geom.bounds
    return (round(s - pad, 4), round(w - pad, 4), round(n + pad, 4), round(e + pad, 4))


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


def post_query(url, q, timeout):
    # Requests raises RequestException for invalid JSON too, so decoding belongs inside the attempt.
    r = requests.post(url, data={"data": q}, headers=UA, timeout=timeout)
    return r, r.json() if r.status_code == 200 else None


def query(name, q):
    """The answer to one Overpass query, from the first server in OVERPASS that gives one (up to 6 tries, each
    server in turn); `name` labels the messages."""
    for attempt in range(6):
        url = OVERPASS[attempt % len(OVERPASS)]
        try:
            r, data = post_query(url, q, timeout=600)
        except requests.RequestException as ex:
            print(f"  {name}: {url} failed ({ex}); retrying", flush=True)
            time.sleep(10)
            continue
        if r.status_code == 200:
            if data.get("remark", "").lower().startswith("runtime error"):
                print(f"  {name}: {data['remark']}", flush=True)
                time.sleep(30)
                continue
            return data
        print(f"  {name}: {url} said {r.status_code}", flush=True)
        if r.status_code == 429:
            try:
                print("  status: " + requests.get(STATUS, headers=UA, timeout=30).text.replace("\n", " | "), flush=True)
            except requests.RequestException:
                pass
        # a 504 is the server's gateway giving up, not a rate limit: try the next server soon
        time.sleep(30 if r.status_code == 429 else 10)
    raise SystemExit(f"{name}: Overpass failed")


def fetch(name, q):
    if cache_path(name):
        return read_cache(name)
    data = query(name, q)
    write_cache(name, data)
    return data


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
