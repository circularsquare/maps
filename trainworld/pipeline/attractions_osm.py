"""OSM places for the attractions list where Wikidata has none (T-2667, notes/T-2667.md,
docs/data-register.md "Destinations"). Used by attractions_json.py.

The public Overpass servers answer a 1 degree tile in 40 s or not at all (2026-11-29), 9,500 tiles for
the built world, so the places come from the Geofabrik extracts the packs were built from: each is
downloaded, read once for its tourism and historic places (pyosmium: 40 MB a second with node
locations), the places kept in data/built/attractions/osm/<extract>.json.gz, and the download deleted.
The same read keeps hotels and guest houses in data/work/osm_hotels for hotel_rooms.py.

    venv/Scripts/python.exe -I trainworld/pipeline/attractions_osm.py list           extracts, done and to go
    venv/Scripts/python.exe -I trainworld/pipeline/attractions_osm.py run [--jobs 2] [--only a,b] [--first a,b]

pyosmium is not in the venv's requirements yet: OSMIUM_PATH names a folder of it (pip install --target) until it is.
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
from functools import lru_cache

import numpy as np
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shared_lock  # noqa: E402
from netget import UA  # noqa: E402
import world_field  # noqa: E402

import built_dirs  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
WORK = ROOT / "data" / "work" / "t2667"
PLACES = ROOT / built_dirs.ATTRACTIONS / "osm"
HOTELS = ROOT / "data" / "work" / "osm_hotels"
DL = WORK / "dl"
REGISTRY = ROOT / "app" / "src" / "game" / "registry.json"
PLAN = ROOT / "pipeline" / "world_plan.json"
PACKS = ROOT / "data" / "packs"

# tourism=* kinds that are places people go to see (a gallery or viewpoint is mostly a shopfront or a bench),
# and the historic=* kinds that are sights. A monument is mostly a war memorial or a wayside cross.
TOURISM_KINDS = ("museum", "theme_park", "zoo", "aquarium")
TOURISM = ("attraction", *TOURISM_KINDS)
HISTORIC = ("castle", "fort", "archaeological_site")
STAY = ("hotel", "guest_house")
# the tags kept for each place, so the rules below can change without reading an extract again
KEEP = ("tourism", "historic", "name", "name:en", "wikidata", "wikipedia", "place", "highway", "railway", "public_transport",
        "aeroway", "leisure", "natural", "boundary", "building", "man_made", "amenity", "landuse", "shop", "office", "ruins")


EARTH_R = 6371008.8


@lru_cache(maxsize=None)
def pack_cells():
    """Every registered pack's cells: lon, lat, people, jobs, the pack's index, and the packs' ids and countries.
    Packs without an everyday layer are left out (they take no attractions). Read once a run (10 s) and never saved: the
    packs are shared by every worktree and the registry is not, so a saved copy could be another tree's."""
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
               for name in ("x_m", "y_m", "pop", "jobs")]
        lon0, lat0 = c["origin"]["lon"], c["origin"]["lat"]
        k = EARTH_R * math.pi / 180
        return i, (lon0 + out[0] / (k * math.cos(math.radians(lat0))), lat0 + out[1] / k, out[2], out[3])

    with ThreadPoolExecutor(8) as ex:
        got = [r for r in ex.map(one, range(len(reg))) if r[1] is not None]
    ids = [reg[i]["id"] for i, _ in got]
    return {
        "lon": np.concatenate([g[1][0] for g in got]), "lat": np.concatenate([g[1][1] for g in got]),
        "pop": np.concatenate([g[1][2] for g in got]), "jobs": np.concatenate([g[1][3] for g in got]),
        "pack": np.concatenate([np.full(len(g[1][0]), j, np.int32) for j, g in enumerate(got)]),
        "ids": np.array(ids), "country": np.array([reg[i].get("country") or "" for i, _ in got]),
    }


def shipped():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    return [m for m in plan["metros"] if m.get("status") == "shipped" and m.get("extracts")]


def extracts():
    """The Geofabrik extracts of the shipped packs, as the world plan names them."""
    out = {}
    for m in shipped():
        for e in m["extracts"]:
            out[e] = out.get(e, 0) + (m.get("people") or 0)
    return out


def places_path(extract):
    return PLACES / (extract.replace("/", "_") + ".json.gz")


def hotels_path(extract):
    return HOTELS / (extract.replace("/", "_") + ".json.gz")


def done(extract):
    return places_path(extract).exists() and hotels_path(extract).exists()


def _osmium():
    try:
        import osmium
    except ImportError:
        sys.path.insert(0, os.environ.get("OSMIUM_PATH", ""))
        import osmium
    return osmium


def scan(pbf):
    """(places, hotels) of a .pbf. Places: [{t: n or w, id, lon, lat, tags}] of the tourism and historic places that
    have a name. Hotels (T-6846): [[id, lon, lat, kind, rooms]] of every tourism=hotel and guest_house, the id negative
    for a way, kind its index in STAY, rooms the `rooms` tag where it is a number, else 0. Relations (a few big sites)
    are not read: they would need the areas assembled."""
    osmium = _osmium()
    fp = osmium.FileProcessor(str(pbf), osmium.osm.NODE | osmium.osm.WAY).with_locations().with_filter(osmium.filter.KeyFilter("tourism", "historic"))
    out, hotels = [], []
    for o in fp:
        tg = o.tags
        tour = tg.get("tourism")
        place = (tour in TOURISM or tg.get("historic") in HISTORIC) and bool(tg.get("name") or tg.get("name:en"))
        if not (place or tour in STAY):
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
        if tour in STAY:
            rooms = (tg.get("rooms") or "").strip()
            hotels.append([o.id if o.is_node() else -o.id, round(lon, 6), round(lat, 6), STAY.index(tour),
                           int(rooms) if rooms.isdecimal() else 0])
        if place:
            t = {k: tg[k] for k in KEEP if k in tg}
            t["langs"] = sum(1 for x in tg if x.k.startswith("name:"))
            out.append({"t": "n" if o.is_node() else "w", "id": o.id, "lon": round(lon, 6), "lat": round(lat, 6), "tags": t})
    return out, hotels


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
    """Reads one extract into its places and hotels files (a download that is deleted after); returns the places read."""
    if done(extract):
        return 0
    DL.mkdir(parents=True, exist_ok=True)
    lock = DL / (extract.replace("/", "_") + ".lock")
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL))  # another run of this script has it
    except FileExistsError:
        return 0
    try:
        return _harvest(extract)
    finally:
        os.remove(lock)


def _harvest(extract):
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
        rows, hotels = scan(pbf)
    # a places file already read stays as it is: attractions.json was made from it
    for path, got in ((places_path(extract), rows), (hotels_path(extract), hotels)):
        if not path.exists():
            with shared_lock.staged(path) as part, gzip.open(part, "wt", encoding="utf-8") as f:
                json.dump(got, f, ensure_ascii=False)
    os.remove(pbf)
    print(f"  {extract}: {mb:.0f} MB, download {t1 - t0:.0f} s, read {time.time() - t1:.0f} s, {len(rows)} places, "
          f"{len(hotels)} hotels", flush=True)
    return len(rows)


def read_hotels(files):
    for path in sorted(files):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            yield path.name, json.load(f)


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
# Of those, a park tag drops no place of a counted kind (a zoo or museum in a park, a fort in a national park), as
# attractions_json.NOT_UNLESS_KIND does for Wikidata (T-6922). tourism=attraction is not a kind: on a park it is the park.
PARK_TAG = {("leisure", "park"), ("leisure", "garden"), ("leisure", "nature_reserve"), ("leisure", "common"),
            ("boundary", "national_park"), ("boundary", "protected_area")}
# A ruined or reconstructed castle is a sight; a "ruins=yes" hotel is not (kept: nothing to do).
CELL_BUCKET = 0.01  # degrees; a place is near a pack when a bucket within BUCKET_REACH of its own holds a cell
BUCKET_REACH = 2  # 2 buckets, 2.2 km: the demand layer's own reach (trip.rs ATTRACTION_REACH_M) is 2 km
REACH_M = 2000.0  # as sim/src/demand/trip.rs ATTRACTION_REACH_M
SAME_WIKIDATA_M = 300.0  # an OSM place this close to a Wikidata one (kept or not) is that place or part of it
SAME_OSM_M = 100.0


def counts(p):
    """Whether a place's tags allow it: none of NOT_TAG, but for PARK_TAG on a counted kind."""
    t = p["tags"]
    kind = t.get("tourism") in TOURISM_KINDS or t.get("historic") in HISTORIC
    for k, bad in NOT_TAG.items():
        v = t.get(k)
        if v is not None and (bad is None or v in bad) and not (kind and (k, v) in PARK_TAG):
            return False
    return True


M_LON, M_LAT = 111_320, 110_540  # metres a degree of longitude at the equator, and of latitude


def metres(lon1, lat1, lon2, lat2):
    kx = M_LON * math.cos(math.radians((lat1 + lat2) / 2))
    return math.hypot(((lon1 - lon2 + 180) % 360 - 180) * kx, (lat1 - lat2) * M_LAT)


# The neighbour grid of every attractions pass: rows `cell` metres tall, columns about as many degrees of longitude
# wide (a whole number of them around the world, so column numbers wrap at 180 degrees), so a column is one band of
# longitude at every latitude. (Columns of lon x cos(lat) metres used each point's own latitude, so the cells
# sheared: at large |lon| two places under `cell` apart landed two columns apart and a 3 x 3 scan missed them.) A
# column narrows in metres away from the equator, so a scan reaches `reach` columns.
def columns(cell):
    """How many columns go around the world."""
    return max(1, round(360 * M_LAT / cell))


def column_m(lat, cell):
    """A column's width in metres at a latitude."""
    return 360 / columns(cell) * M_LON * np.cos(np.radians(lat))


def cell_of(lon, lat, cell):
    """The (column, row) of a point; numpy arrays give arrays."""
    n = columns(cell)
    gx = np.floor((np.asarray(lon) + 180) * n / 360).astype(np.int64) % n
    return gx, np.floor(np.asarray(lat) * M_LAT / cell).astype(np.int64)


def reach(lat, cell, dist):
    """Columns either side of a point's own that hold every place within dist metres of it (at most half the
    columns, so no column is scanned twice)."""
    far = np.minimum(np.abs(lat) + dist / M_LAT, 89.0)
    return np.minimum(np.ceil(dist / column_m(far, cell)), (columns(cell) - 1) // 2).astype(np.int64)


class Grid:
    """Items filed by their point's cell, to find those within a distance of at most `cell` of a point."""

    def __init__(self, cell):
        self.cell, self.n, self.cells = cell, columns(cell), {}

    def add(self, lon, lat, item):
        gx, gy = cell_of(lon, lat, self.cell)
        self.cells.setdefault((int(gx), int(gy)), []).append((lon, lat, item))

    def near(self, lon, lat, dist):
        assert dist <= self.cell, "a scan of one row either side"
        gx, gy = (int(v) for v in cell_of(lon, lat, self.cell))
        rx = int(reach(lat, self.cell, dist))
        for dy in (-1, 0, 1):
            for dx in range(-rx, rx + 1):
                for x, y, item in self.cells.get(((gx + dx) % self.n, gy + dy), ()):
                    if metres(lon, lat, x, y) < dist:
                        yield item


BUCKET_M = CELL_BUCKET * M_LAT
BUCKETS = columns(BUCKET_M)
bucket = lambda lon, lat: cell_of(lon, lat, BUCKET_M)


def near_cells(cells, points):
    """For each (lon, lat) in points, the index of the pack whose cell is nearest within about 2 km, else -1."""
    bx, by = bucket(cells["lon"], cells["lat"])
    key = (bx + 20000) * 100000 + (by + 10000)
    order = np.argsort(key, kind="stable")
    skey, spack = key[order], cells["pack"][order]
    px, py = bucket(points[:, 0], points[:, 1])
    best = np.full(len(points), -1, np.int64)
    bestd = np.full(len(points), 1e9)
    for dx in range(-BUCKET_REACH, BUCKET_REACH + 1):
        for dy in range(-BUCKET_REACH, BUCKET_REACH + 1):
            if dx * dx + dy * dy > BUCKET_REACH * BUCKET_REACH + 1:
                continue
            k = ((px + dx) % BUCKETS + 20000) * 100000 + (py + dy + 10000)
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
        bx, by = bucket(cells["lon"], cells["lat"])
        key = (bx + 20000) * 100000 + by + 10000
        order = np.argsort(key, kind="stable")
        _index.update(k=key[order], lon=cells["lon"][order], lat=cells["lat"][order], pack=cells["pack"][order])
    return _index


def nearest(cells, lon, lat):
    """(pack index, metres) of the cell nearest a point within about 2.2 km (the buckets round it), else (-1, inf)."""
    ix = _cell_index(cells)
    bx, by = (int(v) for v in bucket(lon, lat))
    kx = M_LON * math.cos(math.radians(lat))
    best, bestd = -1, math.inf
    for dx in range(-BUCKET_REACH, BUCKET_REACH + 1):
        for dy in range(-BUCKET_REACH, BUCKET_REACH + 1):
            k = ((bx + dx) % BUCKETS + 20000) * 100000 + by + dy + 10000
            lo, hi = np.searchsorted(ix["k"], k, "left"), np.searchsorted(ix["k"], k, "right")
            if hi > lo:
                d = np.hypot(((ix["lon"][lo:hi] - lon + 180) % 360 - 180) * kx, (ix["lat"][lo:hi] - lat) * M_LAT)
                j = int(np.argmin(d))
                if d[j] < bestd:
                    best, bestd = int(ix["pack"][lo + j]), float(d[j])
    return best, bestd


def metres_xyz(lon, lat):
    """Points in metres from the earth's centre: a distance is the straight line, and holds across 180 degrees."""
    return world_field._unit(np.asarray(lon, float), np.asarray(lat, float)) * EARTH_R


def tree_of(xyz):
    from scipy.spatial import cKDTree

    # unbalanced: there are 26 million cells to file
    return cKDTree(xyz, balanced_tree=False, compact_nodes=False)


def people_near(cells, lon, lat):
    """People and jobs within REACH_M of each point."""
    tree = tree_of(metres_xyz(cells["lon"], cells["lat"]))
    weight = cells["pop"] + cells["jobs"]
    xyz = metres_xyz(lon, lat)
    out = np.zeros(len(xyz))
    for at in range(0, len(xyz), 10_000):  # a city's points hold long neighbour lists
        out[at:at + 10_000] = [weight[near].sum() for near in tree.query_ball_point(xyz[at:at + 10_000], REACH_M)]
    return out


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
    langs, wd}], how many were dropped and why, and the Q-ids of the places tagged as a government office. wikidata_ids
    are the Q-ids of every Wikidata candidate (kept or not); wikidata_points their (lon, lat)."""
    missing = [e for e in extracts() if not places_path(e).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} extracts have no places file (first: {missing[0]}): run "
                         "`venv/Scripts/python.exe -I trainworld/pipeline/attractions_osm.py run`; nothing was written")
    cells = pack_cells()
    seen, rows, offices, dropped = set(), [], set(), {"tags": 0, "wikidata": 0, "far": 0, "wd_near": 0, "twin": 0}
    for e in sorted(extracts()):
        for p in read_places(e):
            k = (p["t"], p["id"])
            if k in seen:
                continue
            seen.add(k)
            wd = p["tags"].get("wikidata")
            if wd and p["tags"].get("office") == "government":
                offices.add(wd)
            if not counts(p):
                dropped["tags"] += 1
                continue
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
    grid = Grid(SAME_WIKIDATA_M)
    for lon, lat in wikidata_points:
        grid.add(lon, lat, None)
    out = []
    for p in kept:
        if any(True for _ in grid.near(p["lon"], p["lat"], SAME_WIKIDATA_M)):
            dropped["wd_near"] += 1
            continue
        t = p["tags"]
        p["name"] = t.get("name:en") or t.get("name")
        p["kind"] = t.get("tourism") or t.get("historic")
        p["cc"] = str(cells["country"][p["pack"]])
        out.append(p)
    return out, dropped, offices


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
    left = [e for e in names if not done(e)]
    print(f"{len(names)} extracts, {len(left)} to go", flush=True)
    if cmd != "run":
        return
    jobs = int(arg("--jobs") or 2)
    count, t0 = 0, time.time()
    with ThreadPoolExecutor(jobs) as pool:
        for e, n in zip(left, pool.map(harvest, left)):
            count += 1
            print(f"{count}/{len(left)} {time.time() - t0:.0f} s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
