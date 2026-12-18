"""OSM places for the attractions list where Wikidata has none (T-2667, notes/T-2667.md,
docs/demand-sources.md 4.1). Used by attractions_json.py.

The public Overpass servers answer a 1 degree tile in 40 s or not at all (2026-11-29), 9,500 tiles for
the built world, so the places come from the Geofabrik extracts the packs were built from: each is
downloaded, read once for its tourism and historic places (pyosmium: 40 MB a second with node
locations), the places kept in data/built/attractions/osm/<extract>.json.gz, and the download deleted.

    venv/Scripts/python.exe -I trainworld/pipeline/attractions_osm.py list           extracts, done and to go
    venv/Scripts/python.exe -I trainworld/pipeline/attractions_osm.py run [--jobs 2] [--only a,b] [--first a,b]

The pack cells (position and people of every registered pack's cells) are read once into
data/work/t2667/cells.npz. pyosmium is not in the venv's requirements yet: OSMIUM_PATH names a folder
of it (pip install --target) until it is.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")

import gzip
import json
import math
import pathlib
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shared_lock  # noqa: E402

import built_dirs  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
WORK = ROOT / "data" / "work" / "t2667"
PLACES = ROOT / built_dirs.ATTRACTIONS / "osm"
DL = WORK / "dl"
CELLS = WORK / "cells.npz"
REGISTRY = ROOT / "app" / "src" / "game" / "registry.json"
PLAN = ROOT / "pipeline" / "world_plan.json"
PACKS = ROOT / "data" / "packs"
UA = {"User-Agent": "trainworld-pipeline/0.1 (rail game data build; python-requests)"}

# tourism=* kinds that are places people go to see (a gallery or viewpoint is mostly a shopfront or a bench),
# and the historic=* kinds that are sights. A monument is mostly a war memorial or a wayside cross.
TOURISM = ("attraction", "museum", "theme_park", "zoo", "aquarium")
HISTORIC = ("castle", "fort", "archaeological_site")
# the tags kept for each place, so the rules below can change without reading an extract again
KEEP = ("tourism", "historic", "name", "name:en", "wikidata", "wikipedia", "place", "highway", "railway", "public_transport",
        "aeroway", "leisure", "natural", "boundary", "building", "man_made", "amenity", "landuse", "shop", "office", "ruins")


EARTH_R = 6371008.8


def pack_cells():
    """Every registered pack's cells: lon, lat, people, the pack's index, and the packs' ids and countries.
    Packs without an everyday layer are left out (they take no attractions)."""
    if CELLS.exists():
        z = np.load(CELLS, allow_pickle=False)
        return {k: z[k] for k in z.files}
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))["cities"]

    def one(i):
        c = reg[i]
        h = shared_lock.read_json(PACKS / f"{c['id']}.json")
        arr = {a["name"]: a for a in h["arrays"]}
        if "errand_jobs" not in arr:
            return i, None
        n = h["cells"]
        buf = shared_lock.read_bytes(PACKS / f"{c['id']}.bin")
        out = [np.frombuffer(buf, dtype="<f4", count=n, offset=arr[name]["offset"]).astype(np.float64)
               for name in ("x_m", "y_m", "pop")]
        lon0, lat0 = c["origin"]["lon"], c["origin"]["lat"]
        k = EARTH_R * math.pi / 180
        return i, (lon0 + out[0] / (k * math.cos(math.radians(lat0))), lat0 + out[1] / k, out[2])

    with ThreadPoolExecutor(8) as ex:
        got = [r for r in ex.map(one, range(len(reg))) if r[1] is not None]
    ids = [reg[i]["id"] for i, _ in got]
    out = {
        "lon": np.concatenate([g[1][0] for g in got]), "lat": np.concatenate([g[1][1] for g in got]),
        "pop": np.concatenate([g[1][2] for g in got]),
        "pack": np.concatenate([np.full(len(g[1][0]), j, np.int32) for j, g in enumerate(got)]),
        "ids": np.array(ids), "country": np.array([reg[i].get("country") or "" for i, _ in got]),
    }
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez(str(CELLS) + ".part.npz", **out)
    os.replace(str(CELLS) + ".part.npz", CELLS)
    return out



def extracts():
    """The Geofabrik extracts of the shipped packs, as the world plan names them."""
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    out = {}
    for m in plan["metros"]:
        if m.get("status") == "shipped":
            for e in m.get("extracts") or []:
                out[e] = out.get(e, 0) + (m.get("people") or 0)
    return out


def places_path(extract):
    return PLACES / (extract.replace("/", "_") + ".json.gz")


def _osmium():
    try:
        import osmium
    except ImportError:
        sys.path.insert(0, os.environ.get("OSMIUM_PATH", ""))
        import osmium
    return osmium


def scan(pbf):
    """[{t: n or w, id, lon, lat, tags}] of the tourism and historic places of a .pbf that have a name. Relations
    (a few big sites) are not read: they would need the areas assembled."""
    osmium = _osmium()
    fp = osmium.FileProcessor(str(pbf), osmium.osm.NODE | osmium.osm.WAY).with_locations().with_filter(osmium.filter.KeyFilter("tourism", "historic"))
    out = []
    for o in fp:
        tg = o.tags
        if not (tg.get("tourism") in TOURISM or tg.get("historic") in HISTORIC):
            continue
        if not (tg.get("name") or tg.get("name:en")):
            continue
        if o.is_node():
            lon, lat = o.location.lon, o.location.lat
        else:
            try:
                pts = [(n.lon, n.lat) for n in o.nodes]
            except osmium.InvalidLocationError:
                continue
            if not pts:
                continue
            lon = (min(p[0] for p in pts) + max(p[0] for p in pts)) / 2
            lat = (min(p[1] for p in pts) + max(p[1] for p in pts)) / 2
        t = {k: tg[k] for k in KEEP if k in tg}
        t["langs"] = sum(1 for x in tg if x.k.startswith("name:"))
        out.append({"t": "n" if o.is_node() else "w", "id": o.id, "lon": round(lon, 6), "lat": round(lat, 6), "tags": t})
    return out


def download(extract):
    import geofabrik
    DL.mkdir(parents=True, exist_ok=True)
    path = DL / (extract.replace("/", "_") + ".osm.pbf")
    if path.exists():
        return path
    url = geofabrik.url(extract)
    with requests.get(url, headers=UA, timeout=600, stream=True) as r:
        r.raise_for_status()
        with open(str(path) + ".part", "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    os.replace(str(path) + ".part", path)
    return path


SCANS = threading.Semaphore(int(os.environ.get("TW_SCANS", "2")))


def harvest(extract):
    """Reads one extract into its places file (a download that is deleted after); returns the places read."""
    p = places_path(extract)
    if p.exists():
        return 0
    DL.mkdir(parents=True, exist_ok=True)
    lock = DL / (extract.replace("/", "_") + ".lock")
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL))  # another run of this script has it
    except FileExistsError:
        return 0
    try:
        return _harvest(extract, p)
    finally:
        os.remove(lock)


def _harvest(extract, p):
    t0 = time.time()
    pbf = None
    for attempt in range(4):
        try:
            pbf = download(extract)
            break
        except (requests.RequestException, OSError) as ex:
            print(f"  {extract}: download failed ({type(ex).__name__}); retrying", flush=True)
            time.sleep(30)
    if pbf is None:
        print(f"  {extract}: gave up", flush=True)
        return -1
    mb = os.path.getsize(pbf) / 1e6
    with SCANS:  # downloads wait on the network; reads each take a core
        t1 = time.time()
        rows = scan(pbf)
    PLACES.mkdir(parents=True, exist_ok=True)
    with gzip.open(str(p) + ".tmp", "wt", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False)
    os.replace(str(p) + ".tmp", p)
    os.remove(pbf)
    print(f"  {extract}: {mb:.0f} MB, download {t1 - t0:.0f} s, read {time.time() - t1:.0f} s, {len(rows)} places", flush=True)
    return len(rows)


def read_places(extract):
    with gzip.open(places_path(extract), "rt", encoding="utf-8") as f:
        return json.load(f)



# ---------------------------------------------------------------- what counts

# Tags that make a place not an attraction whatever else it is, as attractions_json.NOT does for Wikidata classes:
# settlements, squares and streets, stations and airports, parks and nature, stadiums, hotels and offices.
NOT_TAG = {
    "place": None, "highway": None, "railway": None, "public_transport": None, "aeroway": None, "office": None, "shop": None,
    "boundary": {"national_park", "protected_area", "administrative"},
    "leisure": {"park", "stadium", "pitch", "sports_centre", "playground", "golf_course", "nature_reserve", "common", "garden",
                "track", "marina", "swimming_pool", "water_park_unused"},
    "natural": {"beach", "water", "wood", "scrub", "grassland", "wetland", "bay", "coastline"},
    "building": {"hotel", "office", "commercial", "retail", "apartments", "residential", "house", "dormitory", "hospital", "school",
                 "university", "train_station", "stadium", "supermarket"},
    "man_made": {"bridge", "pier", "tower_unused"},
    "amenity": {"university", "college", "school", "hospital", "library", "townhall", "courthouse", "bus_station", "ferry_terminal",
                "restaurant", "cafe", "bar", "pub", "fast_food", "marketplace", "parking"},
    "landuse": {"cemetery", "residential", "commercial", "retail", "industrial"},
}
# A ruined or reconstructed castle is a sight; a "ruins=yes" hotel is not (kept: nothing to do).
CELL_BUCKET = 0.01  # degrees; a place is near a pack when a bucket within BUCKET_REACH of its own holds a cell
BUCKET_REACH = 2  # 2 buckets, 2.2 km: the demand layer's own reach (trip.rs ATTRACTION_REACH_M) is 2 km
REACH_M = 2000.0  # as sim/src/demand/trip.rs ATTRACTION_REACH_M
SAME_WIKIDATA_M = 300.0  # an OSM place this close to a Wikidata one (kept or not) is that place or part of it
SAME_OSM_M = 100.0


def counts(p):
    """Whether a place's tags allow it: none of NOT_TAG."""
    t = p["tags"]
    for k, bad in NOT_TAG.items():
        v = t.get(k)
        if v is not None and (bad is None or v in bad):
            return False
    return True


def metres(lon1, lat1, lon2, lat2):
    kx = 111_320 * math.cos(math.radians((lat1 + lat2) / 2))
    return math.hypot((lon1 - lon2) * kx, (lat1 - lat2) * 110_540)


def near_cells(cells, points):
    """For each (lon, lat) in points, the index of the pack whose cell is nearest within about 2 km, else -1."""
    bx = np.floor(cells["lon"] / CELL_BUCKET).astype(np.int64)
    by = np.floor(cells["lat"] / CELL_BUCKET).astype(np.int64)
    key = (bx + 20000) * 100000 + (by + 10000)
    order = np.argsort(key, kind="stable")
    skey, spack = key[order], cells["pack"][order]
    px = np.floor(points[:, 0] / CELL_BUCKET).astype(np.int64)
    py = np.floor(points[:, 1] / CELL_BUCKET).astype(np.int64)
    best = np.full(len(points), -1, np.int64)
    bestd = np.full(len(points), 1e9)
    for dx in range(-BUCKET_REACH, BUCKET_REACH + 1):
        for dy in range(-BUCKET_REACH, BUCKET_REACH + 1):
            if dx * dx + dy * dy > BUCKET_REACH * BUCKET_REACH + 1:
                continue
            k = (px + dx + 20000) * 100000 + (py + dy + 10000)
            at = np.searchsorted(skey, k)
            ok = (at < len(skey)) & (skey[np.minimum(at, len(skey) - 1)] == k)
            d = dx * dx + dy * dy
            take = ok & (d < bestd)
            best[take] = spack[at[take]]
            bestd[take] = d
    return best



_index = {}


def _cell_index(cells):
    if "k" not in _index:
        key = (np.floor(cells["lon"] / CELL_BUCKET).astype(np.int64) + 20000) * 100000 + np.floor(cells["lat"] / CELL_BUCKET).astype(np.int64) + 10000
        order = np.argsort(key, kind="stable")
        _index.update(k=key[order], lon=cells["lon"][order], lat=cells["lat"][order], pack=cells["pack"][order])
    return _index


def nearest(cells, lon, lat):
    """(pack index, metres) of the cell nearest a point within about 2.2 km (the buckets round it), else (-1, inf)."""
    ix = _cell_index(cells)
    bx, by = int(math.floor(lon / CELL_BUCKET)), int(math.floor(lat / CELL_BUCKET))
    kx = 111_320 * math.cos(math.radians(lat))
    best, bestd = -1, math.inf
    for dx in range(-BUCKET_REACH, BUCKET_REACH + 1):
        for dy in range(-BUCKET_REACH, BUCKET_REACH + 1):
            k = (bx + dx + 20000) * 100000 + by + dy + 10000
            lo, hi = np.searchsorted(ix["k"], k, "left"), np.searchsorted(ix["k"], k, "right")
            if hi > lo:
                d = np.hypot((ix["lon"][lo:hi] - lon) * kx, (ix["lat"][lo:hi] - lat) * 110_540)
                j = int(np.argmin(d))
                if d[j] < bestd:
                    best, bestd = int(ix["pack"][lo + j]), float(d[j])
    return best, bestd



def coverage(points):
    """Per pack: how many of the points [(lon, lat, visits)] lie within REACH_M of one of its cells, and their visits.
    Returns (people by pack, count by pack, visits by pack, the packs' ids and countries)."""
    cells = pack_cells()
    n = len(cells["ids"])
    people = np.bincount(cells["pack"], weights=cells["pop"].astype(np.float64), minlength=n)
    count, visits = np.zeros(n), np.zeros(n)
    for lon, lat, v in points:
        pk, d = nearest(cells, lon, lat)
        if pk >= 0 and d <= REACH_M:
            count[pk] += 1
            visits[pk] += v
    return people, count, visits, cells["ids"], cells["country"]


def osm_places(wikidata_ids, wikidata_points):
    """The OSM places that count, are near a pack and are not a Wikidata one: [{key, name, lon, lat, cc, pack, kind,
    langs, wd}]. wikidata_ids are the Q-ids of every Wikidata candidate (kept or not); wikidata_points their (lon, lat)."""
    missing = [e for e in extracts() if not places_path(e).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} extracts have no places file (first: {missing[0]}): run "
                         "`venv/Scripts/python.exe -I trainworld/pipeline/attractions_osm.py run`; nothing was written")
    cells = pack_cells()
    seen, rows, dropped = set(), [], {"tags": 0, "wikidata": 0, "far": 0, "wd_near": 0, "twin": 0}
    for e in sorted(extracts()):
        for p in read_places(e):
            k = (p["t"], p["id"])
            if k in seen:
                continue
            seen.add(k)
            if not counts(p):
                dropped["tags"] += 1
                continue
            wd = p["tags"].get("wikidata")
            if wd in wikidata_ids:
                dropped["wikidata"] += 1
                continue
            rows.append(p)
    pts = np.array([[p["lon"], p["lat"]] for p in rows]) if rows else np.zeros((0, 2))
    pack = near_cells(cells, pts) if len(rows) else np.zeros(0, np.int64)
    kept = []
    for p, pk in zip(rows, pack):
        if pk >= 0:
            pk, d = nearest(cells, p["lon"], p["lat"])
        if pk < 0 or d > REACH_M:
            dropped["far"] += 1
            continue
        p["pack"] = int(pk)
        kept.append(p)
    # Wikidata's places, kept or not, and the parts of them
    grid = {}
    cell = SAME_WIKIDATA_M
    gk = lambda lon, lat: (int(lon * 111_320 * math.cos(math.radians(lat)) // cell), int(lat * 110_540 // cell))
    for lon, lat in wikidata_points:
        grid.setdefault(gk(lon, lat), []).append((lon, lat))
    out = []
    for p in kept:
        gx, gy = gk(p["lon"], p["lat"])
        if any(metres(p["lon"], p["lat"], lo, la) < SAME_WIKIDATA_M for dx in (-1, 0, 1) for dy in (-1, 0, 1) for lo, la in grid.get((gx + dx, gy + dy), [])):
            dropped["wd_near"] += 1
            continue
        t = p["tags"]
        p["name"] = t.get("name:en") or t.get("name")
        p["kind"] = t.get("tourism") or t.get("historic")
        p["cc"] = str(cells["country"][p["pack"]])
        out.append(p)
    return out, dropped


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    arg = lambda k: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else None
    ex = extracts()
    names = sorted(ex, key=lambda e: -ex[e])
    if arg("--only"):
        names = [e for e in arg("--only").split(",")]
    elif arg("--first"):
        first = arg("--first").split(",")
        names = first + [e for e in names if e not in first]
    if "--reverse" in sys.argv:
        names = names[::-1]
    left = [e for e in names if not places_path(e).exists()]
    print(f"{len(names)} extracts, {len(left)} to go", flush=True)
    if cmd != "run":
        return
    jobs = int(arg("--jobs") or 2)
    done, t0 = 0, time.time()
    with ThreadPoolExecutor(jobs) as pool:
        for e, n in zip(left, pool.map(harvest, left)):
            done += 1
            print(f"{done}/{len(left)} {time.time() - t0:.0f} s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
