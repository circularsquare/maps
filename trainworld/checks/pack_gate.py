"""The pack gate (T-538, stage 6 of notes/T-535.md): run on a finished pack, it decides ship or park
by numeric thresholds, so a city is built with no agent judgement.

    python checks/pack_gate.py <id> [<id> ...] [--all] [--browser] [--sample <seed>] [--no-rust] [--log <id>=<build log>]
                               [--since <snapshot.json>] [--out <dir>] [--pairs <dir of joint reports>]
    python checks/pack_gate.py <id> ... --joint --since <snapshot.json>   the re-gate after a joint solve:
                               only the checks of what the solve writes, each pack held to the snapshot (T-930)
    python checks/pack_gate.py rates <id>,<id> --to <file>   the rates of these packs as JSON (TW_TRIP_BANDS_EXE), the
                               baseline before a joint solve; `--joint` then takes `--rates-before <file>` (T-3682)
    python checks/pack_gate.py <id> --browser-only        the browser check alone (BASE: the Vite); exit 1 on a fail
    python checks/pack_gate.py snapshot <snapshot.json>   every pack's arrays hashed, before a build
    python checks/pack_gate.py fleet                      checks/pack_gate_fleet.json from the results in --out
    python checks/pack_gate.py stations <id> --extracts a,b   the pack's station file, from the extracts' caches

From the maps root, with ..\\venv's Python. Each check prints PASS, WARN, FAIL or SKIP and its figure; a
pack ships when nothing FAILs and parks otherwise. One summary line a pack, and the result as JSON
in <out>/<id>.json (default ../artifacts/trainworld/pack_gate/), which the runner (T-540) reads. It exits 1
when a pack asked for parks or is not in the registry (T-5736).
`--browser` runs checks/city-browser.mjs on a row made here (BASE: the Vite to use, default
http://localhost:6125) for a sample of the ids (browser_sample: about a tenth, special rows first, the rest picked
by `--sample`'s seed, the world run's batch; the others SKIP "not sampled", T-5884); the packs' rows split over BROWSER_SESSIONS (3) browser
sessions at once (T-928, T-965), after all the figures; a zone over 20M people alone, a stuck session
stopped after BROWSER_STALL_S (T-2040). Thresholds are THRESHOLDS below; how they were set, notes/T-538.md.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import contextlib
import csv
import datetime
import functools
import glob
import hashlib
import io
import json
import math
import re
import subprocess
import sys
import time
import urllib.parse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "pipeline"))
import checkout  # noqa: E402
import shared_lock  # noqa: E402
import simbin  # noqa: E402
from packio import UNIVERSITY_RATE_MAX  # noqa: E402
PACKS = os.path.join(ROOT, "data", "packs")
WORK = os.path.join(ROOT, "data", "work")
REGISTRY = os.path.join(ROOT, "app", "src", "game", "registry.json")
PLAN = os.path.join(ROOT, "pipeline", "world_plan.json")
FUA = os.path.join(ROOT, "data", "raw", "worldplan", "GHS_FUA_UCDB2015_GLOBE_R2019A_54009_1K_V1_0.gpkg")
FLEET = os.path.join(HERE, "pack_gate_fleet.json")
OUT = os.path.join(checkout.MAPS, "artifacts", "trainworld", "pack_gate")
R_EARTH = 6371008.8

# Every threshold the gate uses. `fail`/`warn`: (low, high), None for an open side; a figure outside
# `fail` FAILs, outside `warn` WARNs. Set on the 67 packs of 2026-10-16 (notes/T-538.md). A check
# that compares a pack with another source than its own only WARNs (the `_other` variants): a
# census pack against GHSL, Toronto's StatCan mask against OSM water, jobs from a table against the 1% rule.
THRESHOLDS = {
    # structural
    "water_points_in_water": {"fail": (0.95, None)},       # OSM water by polylabel, in an OSM mask
    "water_points_in_water_other": {"warn": (0.95, None)},  # ... in Toronto's StatCan mask
    "stations_on_land": {"fail": (0.95, None)},            # OSM railway=station|halt, outside the mask
    "school_rate": {"fail": (0.06, 0.35)},                 # weekday outings a resident
    "university_rate": {"fail": (0.001, UNIVERSITY_RATE_MAX)},
    # plausibility
    "pop_vs_plan": {"fail": (0.7, 1.5), "warn": (0.85, 1.2)},    # pack people / the plan row's GHSL people
    "pop_vs_fua": {"fail": (0.7, 1.5), "warn": (0.8, 1.3)},          # pack people / its FUAs' GHSL 2015 people
    "pop_vs_fua_units": {"fail": (0.7, None), "warn": (0.8, None)},  # whole-unit row: lower limits only
    "pop_vs_fua_other": {"warn": (0.8, 1.3)},                        # census-built pack / the same
    "pop_vs_fua_other_units": {"warn": (0.8, None)},                 # census-built whole-unit row: lower limit only
    "pop_vs_ghsl": {"fail": (0.7, 1.4), "warn": (0.85, 1.2)},    # GHSL-built pack / GHSL 2025 in its outline
    "pop_vs_ghsl_other": {"warn": (0.7, 1.4)},                   # census-built pack / the same
    # the worst plan unit's GHSL people inside the outline: 0.004 where the unit was left out (Mettmann), 0.25-0.67 where
    # the next pack or the border holds a town on the unit's edge
    "plan_unit_people_in_pack": {"fail": (0.2, None), "warn": (0.5, None)},
    "near_main_piece_pop_share": {"fail": (0.95, None)},         # a city's people within NEAR_KM of its main piece
    "area_km2": {"warn": (None, 40000)},                         # big zones are fine (Anita, T-903); flags a runaway outline
    "jobs_per_resident": {"fail": (0.25, 0.7)},
    # real business districts reach 50,000-76,500 (Connaught Place 59,000, Makati 56,000, Jakarta's Sudirman 53,600,
    # Chicago's Loop 68,400, LA's Civic Center 76,500; New York's densest 48,900); all nine relaxed at 50,000 were real (her 12-15)
    "top_cell_jobs": {"fail": (None, 80000)},
    # tier 0 proxy jobs: the densest cell's jobs over the square root of the pack's jobs in thousands.
    # Real packs of 38 thousand to 18 million jobs run 100-575 (Birmingham 575, Liverpool 514, Belfast and
    # Cardiff 283 and 290); a proxy with thin OSM and GHSL signals reached 850-2,600 (T-583, T-611). 48 rows
    # were relaxed at 600, mostly small one-town zones (Tahuna 616), so 800 (her 12-15: "these are just kinda hard to catch").
    "top_cell_jobs_vs_size": {"fail": (None, 800)},
    "top_cell_jobs_share_other": {"warn": (None, 0.03)},         # jobs from a table: one employer can be 5%
    # one town's centre holding a fifth to a third of its zone's jobs is ordinary (178 relaxed at 0.2, none a fault);
    # the fail is for a jobs table joined to one place (her 12-10)
    "top_zone_jobs_share": {"fail": (None, 0.35), "warn": (None, 0.25)},
    # a lone or tiny town's commutes are short (Whyalla 2.7 km, Macau's 21 km2); the floor is for a broken solve (her 12-10)
    "mean_commute_km": {"fail": (2, 25)},
    "top_school_cell_pupils": {"fail": (None, 20000), "warn": (None, 5000)},
    "largest_hospital_beds": {"fail": (None, 5000)},
    "drive_factor_median": {"fail": (1.1, 2.0)},
    # a zone of hills, deltas or fjords: over 230 relaxed by hand, none kept parked; above 3.0 only Yuanyang, 3.13 (T-1985)
    "drive_factor_median_zone": {"fail": (1.1, 3.0), "warn": (None, 2.0)},
    "road_snap_median_m": {"warn": (None, 300)},
    "osm_land_share": {"warn": (None, 0.8)},
    "osm_top_place_jobs_share": {"fail": (None, 0.01)},          # tier 0 proxy jobs only
}
UNIT_PEOPLE_MIN = 5000        # a plan unit under this many GHSL people is a handful of 1 km pixels: not judged
NEAR_KM = 20.0               # pieces of a city's outline this near its main one count with it
FLEET_WIDEN = 1.5             # a figure outside the fleet's [min / 1.5, max x 1.5] WARNs
WATER_MIN_RADIUS_M = 40.0     # a water test point is the polylabel of a polygon at least 80 m across there
WATER_MAX_POINTS = 40         # the largest water polygons in the outline, one point each
WATER_CANDIDATES = 2000       # of an extract's water in the outline's box, the largest looked at (T-1239)
STATION_KM = 15.0             # the test line takes stations this near the centre
LINE_GAP_M = 600.0            # ... each the next station on, this far
LINE_STEP_M = 4000.0          # ... to this far
LINE_TURN_DEG = 40.0          # ... turning no more than this
LINE_MAX = 14
LINE_KM = 24.0                # ... and the line no longer than this (a new game's money)
LINE_MIN = 5                 # fewer: a made-up line of 9 stops 1.2 km apart on the most populous heading
REACH_M = 1500.0              # a purpose is required of the test line when the pack has sites this near a station (T-615)
REACH_ARRAYS = {"errands": "errand_jobs", "school": "school_enrollment", "medical": "medical_visits"}
SECONDS = {}  # T-5883: {pack: {check: seconds}}, in each result json and totalled at a gate's end


@contextlib.contextmanager
def timed(city, name):
    t = time.perf_counter()
    try:
        yield
    finally:
        s = SECONDS.setdefault(city, {})
        s[name] = s.get(name, 0.0) + time.perf_counter() - t


def seconds_summary(cities):
    """Each check's total seconds over these packs, slowest first."""
    tot = {}
    for c in cities:
        for k, v in SECONDS.get(c, {}).items():
            tot[k] = tot.get(k, 0.0) + v
    return "seconds by check: " + ", ".join(f"{k} {v:.0f}" for k, v in sorted(tot.items(), key=lambda x: -x[1]))


GRAVITY_ONLY = {"zone_row","zone_col", "zone_home", "zone_work"} | {f"everyday_kept_{p}" for p in ("errands", "medical", "school", "social", "university")}  # what a group re-solve may change (T-1175's cross_everyday writes the kept shares)


# ---------------------------------------------------------------- reading a pack

def registry():
    return {c["id"]: c for c in read_json(REGISTRY)["cities"]}


def load(city):
    import read_pack
    return read_pack.load_pack(city, PACKS)


def lonlat(header, x, y):
    lon0, lat0 = header["origin"]["lon"], header["origin"]["lat"]
    k = math.cos(math.radians(lat0))
    return lon0 + np.degrees(np.asarray(x, float) / (R_EARTH * k)), lat0 + np.degrees(np.asarray(y, float) / R_EARTH)


def to_xy(header, lon, lat):
    lon0, lat0 = header["origin"]["lon"], header["origin"]["lat"]
    k = math.cos(math.radians(lat0))
    return R_EARTH * np.radians(np.asarray(lon, float) - lon0) * k, R_EARTH * np.radians(np.asarray(lat, float) - lat0)


def boundary(city):
    import shapely
    from shapely.geometry import shape
    gj = shared_lock.read_json(os.path.join(PACKS, f"{city}.boundary.geojson"))
    feats = gj["features"] if gj.get("type") == "FeatureCollection" else [gj]
    return shapely.make_valid(shapely.union_all([shapely.make_valid(shape(f["geometry"])) for f in feats]))


class Mask:
    """The pack's water mask (row runs, notes/T-004.md; row 0 south, outside the grid is land)."""
    def __init__(self, header, a):
        w = header["water"]
        self.W, self.H = w["size"]
        self.x0, self.y0 = w["origin_m"]
        self.cell = w["cell_m"]
        self.off, self.xs = a["water_row"].astype(np.int64), a["water_x"].astype(np.int64)

    def runs(self, r):
        """Row r's water runs as (start, end) pixel pairs, end exclusive."""
        seg = self.xs[self.off[r]:self.off[r + 1]]
        return list(zip(seg[0::2].tolist(), seg[1::2].tolist()))

    def at(self, x, y):
        c = np.floor((np.atleast_1d(np.asarray(x, float)) - self.x0) / self.cell).astype(np.int64)
        r = np.floor((np.atleast_1d(np.asarray(y, float)) - self.y0) / self.cell).astype(np.int64)
        out = np.zeros(c.shape, bool)
        for i in np.flatnonzero((c >= 0) & (c < self.W) & (r >= 0) & (r < self.H)):
            seg = self.xs[self.off[r[i]]:self.off[r[i] + 1]]
            out[i] = int(np.searchsorted(seg, c[i], side="right")) % 2 == 1
        return out


def to_moll(g):
    import shapely
    from pyproj import Transformer
    t = Transformer.from_crs("EPSG:4326", "ESRI:54009", always_xy=True)
    return shapely.transform(g, lambda p: np.column_stack(t.transform(p[:, 0], p[:, 1])))


# ---------------------------------------------------------------- figures

def fig_read_pack(city, reg):
    import read_pack
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            mean_km = read_pack.check(city, PACKS)
        result = {"ok": True, "detail": buf.getvalue().strip().splitlines()[0]}
    except Exception as e:  # AssertionError, a missing array: the pack is broken either way
        mean_km = None
        result = {"ok": False, "detail": f"{type(e).__name__}: {e}"}
    return {"read_pack": result, "kind": reg.get("kind", "city"), "mean_commute_km": mean_km}


def water_points_path(city):
    return os.path.join(WORK, f"{city}.water_points.json")


def _water_polygons_from(exs, outline):
    """OSM inland water polygons inside `outline` from `exs`' water caches, or (None, exs) when none is on disk."""
    import pyogrio
    import shapely
    import osm_water
    have = [e for e in exs if os.path.exists(osm_water.water_path(e))]
    if not have:
        return None, exs
    shapely.prepare(outline)
    geoms = []
    for e in have:
        df = pyogrio.read_dataframe(osm_water.water_path(e), bbox=tuple(outline.bounds), columns=[])
        gs = df.geometry.to_numpy()
        gs = gs[~shapely.is_missing(gs)]
        # T-1239: only the biggest can give one of the WATER_MAX_POINTS largest polygons, and each is cut
        # to the outline's box before make_valid (Canada's tens of thousands of lakes and its Great Lakes
        # polygons kept a region's gate in make_valid for over an hour)
        gs = gs[np.argsort(-shapely.area(gs))[:WATER_CANDIDATES]]
        for g in gs:
            try:
                g = shapely.clip_by_rect(g, *outline.bounds)
            except shapely.errors.GEOSException:
                pass
            g = shapely.make_valid(g)  # an invalid water polygon fails even `intersects` (T-897: Donghai)
            if not outline.intersects(g):
                continue
            g = g.intersection(outline)
            geoms.extend(p for p in shapely.get_parts(g) if p.geom_type == "Polygon")
    return geoms, have


def water_polygons(header, outline):
    """OSM inland water polygons inside the outline, from the extracts' water caches, or None
    when no cache is on disk (deleted after a batch, docs/adding-a-city-by-hand.md 11)."""
    exs = (header.get("water") or {}).get("extracts") or (header.get("routes") or {}).get("extracts") or []
    return _water_polygons_from(exs, outline)


def _sample_water_points(polys, lon0, lat0):
    """Polylabel sample points (local x_m, y_m, radius_m) for the largest water polygons around (lon0, lat0)."""
    import shapely
    from shapely.ops import polylabel
    k = math.cos(math.radians(lat0))

    def local(p):
        return shapely.transform(p, lambda c: np.column_stack([R_EARTH * np.radians(c[:, 0] - lon0) * k,
                                                               R_EARTH * np.radians(c[:, 1] - lat0)]))
    loc = sorted((local(p) for p in polys), key=lambda p: -p.area)
    pts = []
    for p in loc:
        if len(pts) >= WATER_MAX_POINTS or p.area < (2 * WATER_MIN_RADIUS_M) ** 2:
            break
        q = polylabel(p, tolerance=5.0)
        r = p.exterior.distance(q) if not p.interiors else p.boundary.distance(q)
        if r >= WATER_MIN_RADIUS_M:
            pts.append((q.x, q.y, r))
    return pts


def write_water_points(city, extracts, outline=None):
    """T-5931: sample OSM water polylabels [lon, lat, r_m] to data/work/<city>.water_points.json at build time while
    .water.fgb is on disk, so re-gating a parked row after the sweep never skips water_points_in_water."""
    outline = outline if outline is not None else boundary(city)
    polys, exs = _water_polygons_from(extracts, outline)
    if polys is None:
        return None
    c = outline.centroid
    lon0, lat0 = c.x, c.y
    k = math.cos(math.radians(lat0))
    rows = [[round(lon0 + math.degrees(x / (R_EARTH * k)), 6), round(lat0 + math.degrees(y / R_EARTH), 6), round(r, 1)]
            for x, y, r in _sample_water_points(polys, lon0, lat0)]
    doc = {"city": city, "extracts": list(exs), "points": rows}
    tmp = water_points_path(city) + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False)
    shared_lock.replace_atomic(tmp, water_points_path(city))
    print(f"{city}: {len(rows)} water points in the outline -> {water_points_path(city)}", flush=True)
    return rows


def water_points(header, mask, outline, city=None, row=None):
    """T-424, T-5931: one point a polygon, its polylabel in pack metres, where the polygon is at least
    2 x WATER_MIN_RADIUS_M across and as wide as the mask keeps (`min_width_m`: narrower water was dropped from it on
    purpose); the share of them the mask calls water. Reads data/work/<city>.water_points.json
    when present so re-gating after extract sweep still checks water; a parked row missing both file and cache FAILs."""
    if city and os.path.exists(water_points_path(city)):
        with open(water_points_path(city), encoding="utf-8") as f:
            doc = json.load(f)
        rows, exs = doc["points"], doc.get("extracts", [])
        sx, sy = to_xy(header, [p[0] for p in rows], [p[1] for p in rows])
        xy = np.column_stack([sx, sy, [p[2] for p in rows]])
    else:
        polys, exs = water_polygons(header, outline)
        if polys is None:
            msg = f"no OSM water cache for {', '.join(exs) or 'its extracts'}"
            return {"fail": f"no water_points file or {msg}"} if (row or {}).get("status") == "parked" else {"skip": msg}
        xy = np.array(_sample_water_points(polys, header["origin"]["lon"], header["origin"]["lat"])).reshape(-1, 3)
    width = max((header.get("water") or {}).get("min_width_m") or 0.0, 2 * WATER_MIN_RADIUS_M)
    xy = xy[2 * xy[:, 2] >= width]
    if len(xy) < 3:
        return {"skip": f"{len(xy)} water polygons {width:.0f} m across in the outline"}
    wet = mask.at(xy[:, 0], xy[:, 1])
    lo, la = lonlat(header, xy[~wet, 0], xy[~wet, 1])
    return {"value": float(wet.mean()), "n": len(xy), "extracts": exs, "points": xy,
            "dry": [[round(float(a), 5), round(float(b), 5), round(float(r))] for a, b, r in zip(lo, la, xy[~wet, 2])]}


def stations_path(city):
    return os.path.join(WORK, f"{city}.stations.json")


def write_stations(city, extracts, outline=None):
    """The pack's OSM railway=station|halt nodes in its outline, (name, lon, lat), from its extracts'
    station caches (osm_features), to data/work/<city>.stations.json: written by the runner's build
    step while the caches are on disk, since they are deleted after the region and a joint re-gate
    comes later (T-770). Raises when an extract's cache is missing."""
    import pyogrio
    import shapely
    import osm_features
    import routes
    outline = outline if outline is not None else boundary(city)
    missing = [e for e in extracts if not os.path.exists(osm_features.stations_path(e))]
    if missing:
        raise SystemExit(f"{city}: no station cache for {', '.join(missing)} (osm_features.build)")
    seen, rows = set(), []
    for e in extracts:
        df = pyogrio.read_dataframe(osm_features.stations_path(e), bbox=tuple(outline.bounds), columns=["osm_id", "name", "other_tags"])
        for oid, name, other, g in zip(df.osm_id, df.name, df.other_tags, df.geometry.to_numpy()):
            if oid in seen:  # Geofabrik regions overlap along their borders
                continue
            seen.add(oid)
            rows.append([routes.tag(other, "name:en") or name or "", round(g.x, 7), round(g.y, 7)])
    if rows:
        shapely.prepare(outline)
        inside = shapely.contains_xy(outline, [r[1] for r in rows], [r[2] for r in rows])
        rows = [r for r, i in zip(rows, inside) if i]
    doc = {"city": city, "extracts": list(extracts), "source": "OpenStreetMap contributors, ODbL (Geofabrik " +
           osm_features.label(list(extracts)) + ")", "stations": rows}
    tmp = stations_path(city) + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False)
    shared_lock.replace_atomic(tmp, stations_path(city))
    print(f"{city}: {len(rows)} stations in the outline -> {stations_path(city)}", flush=True)
    return [tuple(r) for r in rows]


def stations(city, outline, header):
    """OSM railway=station|halt nodes in the outline: (name, lon, lat). From the pack's station file;
    else made from its extracts' caches if on disk; else the Overpass answer cached for packs gated
    before T-770 (data/raw/stations/). Never the network: SystemExit when none is on disk."""
    import shapely
    import osm_features
    p = stations_path(city)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return [tuple(r) for r in json.load(f)["stations"]]
    exs = (header.get("routes") or {}).get("extracts") or (header.get("water") or {}).get("extracts") or []
    if exs and all(os.path.exists(osm_features.stations_path(e)) for e in exs):
        return write_stations(city, exs, outline)
    old = os.path.join(ROOT, "data", "raw", "stations", f"osm_stations_{city}.json")
    if not os.path.exists(old):
        raise SystemExit(f"no station file ({os.path.basename(p)}) and no station cache for {', '.join(exs) or 'its extracts'}")
    with open(old, encoding="utf-8") as f:
        data = json.load(f)
    rows = []
    for el in data.get("elements", []):
        t = el.get("tags", {})
        rows.append((t.get("name:en") or t.get("name") or "", el["lon"], el["lat"]))
    if not rows:
        return rows
    shapely.prepare(outline)
    inside = shapely.contains_xy(outline, [r[1] for r in rows], [r[2] for r in rows])
    return [r for r, i in zip(rows, inside) if i]


def outline_figures(header, a, outline):
    import shapely
    lon, lat = lonlat(header, a["x_m"], a["y_m"])
    pop = a["pop"].astype(np.float64)
    moll = to_moll(outline)
    parts = list(shapely.get_parts(moll))
    mx = to_moll(shapely.points(lon, lat))
    people = []
    for p in parts:
        shapely.prepare(p)
        people.append(float(pop[shapely.contains(p, mx)].sum()))
    main = parts[int(np.argmax(people))]
    near = sum(n for p, n in zip(parts, people) if p.distance(main) <= NEAR_KM * 1000)
    return {"near_main_piece_pop_share": near / max(pop.sum(), 1.0), "pieces": len(parts), "area_km2": moll.area / 1e6,
            "moll": moll}


def ghsl_inside(moll):
    import shapely
    import world_plan
    if not moll.is_valid:
        # an outline that self-touches once projected (kja, T-3287): GEOS refuses containment on it
        moll = shapely.make_valid(moll)
    _, _, p = world_plan.Pop(census=False).inside(moll)
    return float(p.sum())


def fua_people(moll, plan_row):
    """GHS-FUA 2015 people of the plan row's FUAs, else of every FUA whose representative point is
    inside the outline."""
    import pyogrio
    import shapely
    if not os.path.exists(FUA):
        return None, []
    df = pyogrio.read_dataframe(FUA, bbox=tuple(moll.bounds), columns=["eFUA_ID", "eFUA_name", "FUA_p_2015"])
    if plan_row and plan_row.get("source", {}).get("fua"):
        want = set(plan_row["source"]["fua"])
        df = df[df.eFUA_ID.astype(int).isin(want)]
    else:
        shapely.prepare(moll)
        rp = shapely.point_on_surface(df.geometry.to_numpy())
        df = df[shapely.contains(moll, rp)]
    return float(df.FUA_p_2015.sum()), [str(x) for x in df.eFUA_name]


@functools.lru_cache(maxsize=4)
def drawn_units(iso):
    import plan_sources
    return plan_sources.drawn_units(iso, read_json(PLAN)["unit_sources"][iso])


def plan_unit_people(moll, plan_row):
    """The share of its GHSL people inside the pack's outline, of the plan row's unit with the least: a unit the
    pack was built without. In people, so water, islets and desert cut from the outline on purpose don't count."""
    import shapely
    import world_plan
    if not (plan_row or {}).get("units"):
        return {"skip": "no plan units"}
    moll = shapely.make_valid(moll)
    shapely.prepare(moll)
    pop = world_plan.Pop(census=False)
    shares, unread = [], []
    for iso, ids in plan_row["units"].items():
        drawn = drawn_units(iso)
        for uid in ids:
            if uid not in drawn:
                unread.append(uid)
                continue
            name, g = drawn[uid]
            x, y, p = pop.inside(shapely.make_valid(to_moll(g)))
            if p.sum() >= UNIT_PEOPLE_MIN:
                shares.append((float(p[shapely.contains_xy(moll, x, y)].sum() / p.sum()), name or uid, float(p.sum())))
    note = f"; {len(unread)} units not in their source file: {', '.join(unread[:3])}" if unread else ""
    if not shares:
        return {"skip": f"no plan unit of {UNIT_PEOPLE_MIN:,} people" + note}
    low = sorted(shares)[:3]
    return {"value": low[0][0], "detail": f"of {len(shares)} units, least: " + ", ".join(f"{n} {s:.0%} of {p:,.0f}" for s, n, p in low) + note}


_files = {}


def read_json(path):
    """A JSON file, read again only when its size or time changes: the plan, the registry and a
    snapshot are megabytes each, and a gate of many packs reads them once a pack (T-930)."""
    st = os.stat(path)
    key = (st.st_mtime_ns, st.st_size)
    if _files.get(path, (None,))[0] != key:
        _files[path] = (key, shared_lock.read_json(path))
    return _files[path][1]


def whole_units_row(row):
    """True when a world_plan row is built from whole admin units."""
    return bool((row or {}).get("units"))


def plan_row(city, header):
    if not os.path.exists(PLAN):
        return None
    rows = read_json(PLAN).get("metros", [])
    lo, la = header["origin"]["lon"], header["origin"]["lat"]
    for r in rows:
        w, s, e, n = r.get("bbox", (0, 0, 0, 0))
        if r.get("id") == city and w - 0.5 <= lo <= e + 0.5 and s - 0.5 <= la <= n + 0.5:
            return r
    return None


def hospital_beds(city, header):
    p = os.path.join(WORK, f"{city}.medical.audit.json")
    beds = (header.get("medical") or {}).get("beds")
    if os.path.exists(p) and beds:
        with open(p, encoding="utf-8") as f:
            fac = json.load(f)["facilities"]
        b = [r.get("beds_used", 0.0) for r in fac if r.get("kind") == "hospital"]
        top = max(b) if b else 0.0
        name = next((r.get("name", "") for r in fac if r.get("kind") == "hospital" and r.get("beds_used", 0.0) == top), "")
        return {"value": float(top), "detail": f"{name or 'unnamed'}; cap {beds.get('cap_beds', 0):.0f}"}
    if beds:
        return {"value": float(beds.get("cap_beds", 0.0)), "detail": "the site cap (no audit file)"}
    return {"skip": "medical sizes predate T-387's rule"}


def osm_signal(city, header, logs):
    """T-460's `osm_signal:` line: from the build log when given, else remade from the tier 0
    signals and the cached OSM rows (packs built before the line existed)."""
    line = None
    if city in logs:
        with open(logs[city], encoding="utf-8", errors="replace") as f:
            line = next((ln.strip() for ln in f if ln.startswith("osm_signal: ")), None)
    if line is None:
        npz = os.path.join(WORK, f"{city}.tier0_signals.npz")
        if not os.path.exists(npz):
            return {"skip": "not a tier 0 pack"}
        try:
            import tier0
        except Exception as e:  # another agent mid-edit
            return {"skip": f"tier0.py does not import ({type(e).__name__})"}
        src = next((s["name"] for s in header.get("sources", []) if s.get("what") == "jobs"), "")
        m = re.search(r"osm (\d+)%", src)
        blend = dict(tier0.JOB_BLEND, **({"osm": int(m.group(1)) / 100} if m else {}))
        sig = dict(np.load(npz))
        line = tier0.osm_signal_line(city, sig, np.ones(len(sig["h3"])), blend)
    f = dict(kv.split("=", 1) for kv in line.split(" ")[1:])
    return {"land_share": float(f["land_share"]), "top_place_jobs_share": float(f["top_place_jobs_share"]),
            "top_place": f["top_place"], "top_place_name": urllib.parse.unquote(f.get("top_place_name", "-"))}


def job_figures(out, header, a):
    from job_density import proxy_source
    out["proxy_jobs"] = proxy_source(header) is not None
    jobs = a["jobs"].astype(np.float64)
    zone = a["zone"].astype(np.int64)
    out["top_cell_jobs"] = float(jobs.max())
    out["top_cell_jobs_vs_size"] = float(jobs.max() / math.sqrt(max(jobs.sum(), 1.0) / 1000.0))
    out["top_cell_jobs_share"] = jobs.max() / max(jobs.sum(), 1.0)
    ic = int(np.argmax(jobs))
    out["top_cell_at"] = [round(float(v), 4) for v in lonlat(header, a["x_m"][ic], a["y_m"][ic])]
    zj = np.bincount(zone, weights=jobs)
    out["top_zone_jobs_share"] = zj.max() / max(jobs.sum(), 1.0)
    iz = int(np.argmax(zj))
    gx, gy, zm = int(a["zone_gx"][iz]), int(a["zone_gy"][iz]), header["gravity"]["zone_m"]
    x0, y0 = header["gravity"]["grid_origin_m"]
    out["top_zone_at"] = [round(float(v), 4) for v in lonlat(header, x0 + (gx + 0.5) * zm, y0 + (gy + 0.5) * zm)]


def job_checks(f):
    c = []
    c.append(judge("top_cell_jobs", f["top_cell_jobs"], f"at {f['top_cell_at']}"))
    if f["proxy_jobs"]:
        c.append(judge("top_cell_jobs_vs_size", f["top_cell_jobs_vs_size"],
                       f"{f['top_cell_jobs']:,.0f} jobs, {f['top_cell_jobs_share']:.2%}, at {f['top_cell_at']}"))
    else:
        c.append(judge("top_cell_jobs_share_other", f["top_cell_jobs_share"], f"at {f['top_cell_at']}"))
    c.append(judge("top_zone_jobs_share", f["top_zone_jobs_share"], f"at {f['top_zone_at']}"))
    return c


def figures(city, reg, logs):
    """Every figure of one pack, or a reason it could not be read."""
    import shapely  # noqa: F401
    with timed(city, "read_pack"):
        out = fig_read_pack(city, reg)
    with timed(city, "load"):
        header, a = load(city)
    out["header"] = header
    src = {s.get("what"): s.get("name", "") for s in header.get("sources", [])}
    # GHSL scaled to census totals by unit (tier0's admin_totals) is census-built (T-2038)
    out["ghsl_pop"] = src.get("population", "").startswith("GHSL") and ", scaled to " not in src.get("population", "")
    out["osm_mask"] = "OpenStreetMap" in (header.get("water") or {}).get("source", "")
    pop = a["pop"].astype(np.float64)
    jobs = a["jobs"].astype(np.float64)
    out["jobs_per_resident"] = jobs.sum() / max(pop.sum(), 1.0)
    job_figures(out, header, a)
    if "school_enrollment" in a:
        out["top_school_cell_pupils"] = float(a["school_enrollment"].max())
    out["university_enrollment"] = float(a["university_enrollment"].astype(np.float64).sum()) if "university_enrollment" in a else 0.0
    out["sites"] = purpose_sites(a)
    out["hills"] = hill_check(header, a)
    if "drive_near" in a:
        q = a["drive_near"].astype(np.float64)
        q = q[q < 255]
        out["drive_factor_median"] = float(np.median(np.exp(q / 64.0))) if len(q) else None
        out["road_snap_median_m"] = header["routes"]["drive"].get("snap_median_m")
    with timed(city, "largest_hospital_beds"):
        out["hospital"] = hospital_beds(city, header)
    with timed(city, "osm_signals"):
        out["osm"] = osm_signal(city, header, logs)
    with timed(city, "outline"):
        outline = boundary(city)
        of = outline_figures(header, a, outline)
    out.update({k: v for k, v in of.items() if k != "moll"})
    with timed(city, "pop_vs_ghsl"):
        out["ghsl"] = ghsl_inside(of["moll"])
    out["pop"] = pop.sum()
    row = plan_row(city, header)
    out["plan_people"] = row.get("people") if row else None
    out["gate_relax"] = (row or {}).get("gate_relax") or {}
    out["whole_units"] = whole_units_row(row)
    with timed(city, "plan_unit_people_in_pack"):
        out["plan_units"] = plan_unit_people(of["moll"], row)
    if reg.get("kind") != "zone":
        with timed(city, "pop_vs_fua"):
            out["fua"] = fua_people(of["moll"], row)
    with timed(city, "water_mask"):
        mask = Mask(header, a) if header.get("water") else None
    out["mask"] = mask
    out["outline"] = outline
    if mask is not None:
        with timed(city, "water_points_in_water"):
            out["water"] = water_points(header, mask, outline, city=city, row=row)
        try:
            with timed(city, "stations_on_land"):
                st = stations(city, outline, header)
        except SystemExit as e:  # no station file or cache on disk: the check skips
            st, out["stations_error"] = [], str(e)
        out["stations"] = st
        if st:
            sx, sy = to_xy(header, [s[1] for s in st], [s[2] for s in st])
            wet = mask.at(sx, sy)
            out["stations_on_land"] = {"value": float(1 - wet.mean()), "n": len(st),
                                       "wet": [list(s) for s, w in zip(st, wet) if w][:20]}
    return out, header, a


# ---------------------------------------------------------------- judging

def judge(name, value, detail=None, key=None):
    """PASS/WARN/FAIL of a figure against THRESHOLDS[key or name]."""
    t = THRESHOLDS[key or name]
    res = {"name": name, "value": value, "detail": detail}
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        res["status"] = "SKIP"
        res["detail"] = detail or "no figure"
        return res

    def outside(rng):
        lo, hi = rng
        return (lo is not None and value < lo) or (hi is not None and value > hi)
    if "fail" in t and outside(t["fail"]):
        res["status"], res["bound"] = "FAIL", t["fail"]
    elif "warn" in t and outside(t["warn"]):
        res["status"], res["bound"] = "WARN", t["warn"]
    else:
        res["status"] = "PASS"
    return res


def skip(name, why):
    return {"name": name, "status": "SKIP", "value": None, "detail": why}


_report_packs = {}


def report_packs(path):
    """A joint report's packs, kept while the file is unchanged: every report was read once a pack
    gated (1.5 s), and all of them held would be 62 MB of JSON a process (T-930)."""
    st = os.stat(path)
    key = (st.st_mtime_ns, st.st_size)
    if _report_packs.get(path, (None,))[0] != key:
        with open(path, encoding="utf-8") as f:
            _report_packs[path] = (key, set(json.load(f).get("packs", [])))
    return _report_packs[path][1]


def joint_borders(city, header, pairs=None):
    """T-591: after a joint solve, every border pair in the group's joint report is between the
    countries the registry gives its packs (`country`). A pack whose header lacked a
    country once read as US, a false national border to its neighbours (T-590)."""
    import built_dirs
    pairs = pairs or built_dirs.pairs()
    group = (header.get("gravity", {}).get("joint") or {}).get("packs") or []
    if len(group) < 2:
        return skip("joint_borders", "not in a joint group")
    reports = []
    for p in sorted(glob.glob(os.path.join(pairs, "*joint_report.json"))):
        if report_packs(p) == set(group):
            with open(p, encoding="utf-8") as f:
                reports.append((os.path.basename(p), json.load(f)))
    if not reports:
        return skip("joint_borders", "no joint report for " + "+".join(group))
    reg = registry()
    want = {i: reg.get(i, {}).get("country") for i in group}
    known = {v for v in want.values() if v}
    bad = []
    for name, r in reports:
        seen = set()
        for a, b, k in r.get("border_pairs", []):
            for lab in (a, b):
                cc, _, region = lab.partition("-")
                seen.add(cc)
                pack = region[5:] if region.startswith("pack ") else None
                if pack in want and want[pack] and want[pack] != cc:
                    bad.append(f"{lab} but {pack} is {want[pack]} in the registry")
                elif known and cc not in known:
                    bad.append(f"{lab}: {cc} is not a country of the group ({', '.join(sorted(known))})")
        # packs on islands share no border, so a report with no pairs has none to mislabel (T-1018, Hawaii)
        if known - seen and r.get("border_pairs"):
            bad.append(f"{name}: no border pair for {', '.join(sorted(known - seen))}")
    return {"name": "joint_borders", "status": "FAIL" if bad else "PASS", "value": len(group),
            "detail": "; ".join(dict.fromkeys(bad))[:300] or "+".join(group) + ": " + ", ".join(sorted(known))}


def hill_check(header, a):
    """T-7723: `zone_high` and `zone_mountain` (u8, share x 255): both or neither (a flat pack), one a zone."""
    have = [n for n in ("zone_high", "zone_mountain") if n in a]
    status, value, why = "PASS", None, "neither: flat"
    if len(have) == 1:
        status, why = "FAIL", f"only {have[0]}"
    elif have:
        high, mountain = (a[n].astype(np.int64) for n in have)
        if not len(high) == len(mountain) == header["zones"]:
            status, why = "FAIL", f"{len(high)} and {len(mountain)} values for {header['zones']} zones"
        else:
            value = int((high + mountain).max())
            status = "PASS" if value <= 256 else "FAIL"  # 1 over 255 is two shares both rounded up
            why = f"at most {value} of 255 together"
    return {"name": "hill_shares", "status": status, "value": value, "detail": why}


def purpose_sites(a):
    """{purpose: the pack's sites of it} for the purposes REACH_ARRAYS names."""
    return {p: float(a[k].astype(np.float64).sum()) if k in a else 0.0 for p, k in REACH_ARRAYS.items()}


def every_purpose_trips(f, r):
    """Require social and medical everywhere, plus each other purpose with sites."""
    if f.get("sites") is None:
        return skip("every_purpose_trips", "no site figures")
    want = ["social", "medical"]
    want.extend(p for p, s in f["sites"].items() if s > 0 and p not in want)
    none = [p for p in want if not r.get(p, 0) > 0]
    return {"name": "every_purpose_trips", "status": "FAIL" if none else "PASS", "value": len(want) - len(none),
            "detail": f"no outings of {', '.join(none)}" if none else ", ".join(want)}


def rate_checks(city, f, rates, why="Rust check not run"):
    """Check weekday outings per resident. Missing program results skip the checks only for rates=None."""
    c = []
    if rates is None:
        for n in ("school_rate", "university_rate", "every_purpose_trips"):
            c.append(skip(n, why))
    elif city not in rates:
        c.append({"name": "everyday_rates", "status": "FAIL", "value": None, "detail": "trip_bands gave no everyday rows"})
    elif "error" in rates[city]:
        c.append({"name": "everyday_rates", "status": "FAIL", "value": None, "detail": "the everyday layer does not open: " + rates[city]["error"]})
    else:
        r = rates[city]
        c.append(judge("school_rate", r["school"]))
        if f.get("university_enrollment", 1.0) <= 0:  # T-614: no sites is a pack without the purpose (T-582), not a rate of 0
            c.append({"name": "university_rate", "status": "WARN", "value": r["university"],
                      "detail": "no university sites in the pack, the purpose is empty"})
        else:
            c.append(judge("university_rate", r["university"]))
        c.append(every_purpose_trips(f, r))
    return c


def checks_of(city, f, rates, browser, joint=None):
    c = []
    if joint is not None:
        c.append(joint)
    rp = f["read_pack"]
    c.append({"name": "read_pack", "status": "PASS" if rp["ok"] else "FAIL", "value": None, "detail": rp["detail"]})
    w = f.get("water")
    if w is None:
        c.append(skip("water_points_in_water", "no water mask"))
    elif "fail" in w:
        c.append({"name": "water_points_in_water", "status": "FAIL", "value": None, "detail": w["fail"]})
    elif "skip" in w:
        c.append(skip("water_points_in_water", w["skip"]))
    else:
        c.append(judge("water_points_in_water" if f["osm_mask"] else "water_points_in_water_other", w["value"],
                       f"{w['n']} points; dry: {w['dry'][:5]}" if w["dry"] else f"{w['n']} points"))
    s = f.get("stations_on_land")
    c.append(judge("stations_on_land", s["value"], f"{s['n']} stations; in water: {s['wet'][:5]}") if s
             else skip("stations_on_land", f.get("stations_error") or "no OSM stations in the outline"))
    c.extend(rate_checks(city, f, rates))
    if browser is None:
        c.append(skip("browser", "not asked (--browser)"))
    elif not browser:  # a sampled row has its row's figures, so one missing its result FAILs below
        c.append(skip("browser", "not sampled"))
    else:
        bad = [k["name"] for k in browser.get("checks", []) if not k["ok"]]
        ok = browser.get("pass", False)
        un = browser.get("unreached") or {}
        note = "; not required of the test line: " + ", ".join(f"{k} ({v})" for k, v in un.items()) if un else ""
        c.append({"name": "browser", "status": "PASS" if ok else "FAIL", "value": None,
                  "detail": (f"{len(browser.get('checks', []))} checks" if ok else f"failed: {bad or browser.get('error', 'no result')}") + note})
    pop = f["pop"]
    c.append(judge("pop_vs_plan", pop / f["plan_people"]) if f.get("plan_people") else skip("pop_vs_plan", "no world plan row"))
    u = f.get("plan_units") or {"skip": "no plan units"}
    c.append(skip("plan_unit_people_in_pack", u["skip"]) if "skip" in u else judge("plan_unit_people_in_pack", u["value"], u["detail"]))
    fua = f.get("fua")
    if fua is None:
        c.append(skip("pop_vs_fua", "a zone, not a metro"))
    elif not fua[0]:
        c.append(skip("pop_vs_fua", "no FUA in the outline"))
    else:
        name = "pop_vs_fua" if f["ghsl_pop"] else "pop_vs_fua_other"
        c.append(judge(name, pop / fua[0], f"{fua[0]:,.0f} in {', '.join(fua[1][:6])}",
                       key=f"{name}_units" if f.get("whole_units") else None))
    c.append(judge("pop_vs_ghsl" if f["ghsl_pop"] else "pop_vs_ghsl_other", pop / f["ghsl"] if f["ghsl"] else None,
                   f"GHSL 2025 {f['ghsl']:,.0f}"))
    if f["kind"] == "zone":  # whole admin units: their islands are theirs
        c.append(skip("near_main_piece_pop_share", "a zone"))
    else:
        c.append(judge("near_main_piece_pop_share", f["near_main_piece_pop_share"], f"{f['pieces']} pieces"))
    c.append(judge("area_km2", f["area_km2"]))
    c.append(judge("jobs_per_resident", f["jobs_per_resident"]))
    c += job_checks(f)
    c.append(judge("mean_commute_km", f["mean_commute_km"]))
    c.append(judge("top_school_cell_pupils", f.get("top_school_cell_pupils")))
    h = f["hospital"]
    c.append(skip("largest_hospital_beds", h["skip"]) if "skip" in h else judge("largest_hospital_beds", h["value"], h["detail"]))
    if "drive_factor_median" in f:
        c.append(judge("drive_factor_median", f["drive_factor_median"], key="drive_factor_median_zone" if f["kind"] == "zone" else None))
        c.append(judge("road_snap_median_m", f["road_snap_median_m"]))
    else:
        c.append(skip("drive_factor_median", "no routes"))
        c.append(skip("road_snap_median_m", "no routes"))
    if "hills" in f:
        c.append(f["hills"])
    o = f["osm"]
    if "skip" in o:
        c.append(skip("osm_land_share", o["skip"]))
        c.append(skip("osm_top_place_jobs_share", o["skip"]))
    else:
        c.append(judge("osm_land_share", o["land_share"]))
        if f["proxy_jobs"]:
            c.append(judge("osm_top_place_jobs_share", o["top_place_jobs_share"], f"{o['top_place']} {o['top_place_name']}"))
        else:  # a table's jobs are spread within its units, so one place takes at most its unit's share
            c.append(skip("osm_top_place_jobs_share", "jobs from a table, spread within its units"))
    return relaxed(c, f)


def relaxed(c, f):
    """A plan row's `gate_relax` {check: why}: that check's FAIL counts as a WARN for this row only;
    then the fleet's ranges."""
    for k in c:
        why = f.get("gate_relax", {}).get(k["name"])
        if why and k["status"] == "FAIL":
            k["status"], k["detail"] = "WARN", f"{k.get('detail') or ''}; relaxed for this row: {why}"
    fleet_check(c)
    return c


def joint_figures(city, reg, rated=False):
    """T-930: the figures of the re-gate after a joint solve (--joint): job concentration and what the
    solve writes (GRAVITY_ONLY, the header's gravity block, the joint report). Every other check reads
    the pack's own build or a file beside it (the water cache, GHSL, the FUAs, the plan's people, the
    station file, the audits) and was answered at the pack's own gate; the pack is held to the snapshot
    instead (own_pack_unchanged), so a change outside the gravity still FAILs and a newer cache cannot
    park its group (T-3656: Kuala Terengganu on a water cache rebuilt after its build)."""
    out = fig_read_pack(city, reg)
    header, a = load(city)
    job_figures(out, header, a)
    if rated:  # what tells a pack with no sites of a purpose from a rate of 0 (rate_checks)
        out["university_enrollment"] = float(a["university_enrollment"].astype(np.float64).sum()) if "university_enrollment" in a else 0.0
        out["sites"] = purpose_sites(a)
    out["gate_relax"] = (plan_row(city, header) or {}).get("gate_relax") or {}
    return out, header


def joint_checks_of(city, f, own, joint, rates, before=None):
    """`own`: what of the pack itself changed since the snapshot outside the gravity. The rates read
    `everyday_kept_*`, which every solve rewrites (T-3682)."""
    rp = f["read_pack"]
    c = [joint, {"name": "read_pack", "status": "PASS" if rp["ok"] else "FAIL", "value": None, "detail": rp["detail"]},
         {"name": "own_pack_unchanged", "status": "FAIL" if own else "PASS", "value": len(own),
          "detail": ", ".join(own[:10]) or "only its gravity changed"},
         judge("mean_commute_km", f["mean_commute_km"])]
    if f["proxy_jobs"]:
        c += job_checks(f)
    rc = rate_checks(city, f, rates, "no built rates program (TW_TRIP_BANDS_EXE): the solve's everyday_kept_* rates were not checked")
    # a rate that was already out of range before the solve is not the solve's doing (an older member against
    # today's thresholds or sim, as T-3656's water cache): a WARN, so it cannot park the group
    was = {k["name"]: k for k in rate_checks(city, f, before, "")} if before else {}
    for k in rc:
        if k["status"] == "FAIL" and was.get(k["name"], {}).get("status") == "FAIL":
            k["status"], k["detail"] = "WARN", f"{k.get('detail') or ''}; also outside before the solve ({was[k['name']].get('value')})"
    c += rc
    c += [skip("own_build", "the other checks read the pack's own build, unchanged since its gate (T-930)")]
    return relaxed(c, f)


def fleet_check(c):
    """One WARN listing every figure outside the fleet's range widened by FLEET_WIDEN."""
    if not os.path.exists(FLEET):
        c.append(skip("fleet_range", "no checks/pack_gate_fleet.json"))
        return
    with open(FLEET) as f:
        fleet = json.load(f)["ranges"]
    out = []
    for k in c:
        r = fleet.get(k["name"])
        v = k.get("value")
        if r is None or not isinstance(v, (int, float)) or k["status"] == "SKIP":
            continue
        if v < r[0] / FLEET_WIDEN or v > r[1] * FLEET_WIDEN:
            out.append(f"{k['name']} {v:.4g} (fleet {r[0]:.4g}-{r[1]:.4g})")
    c.append({"name": "fleet_range", "status": "WARN" if out else "PASS", "value": len(out), "detail": "; ".join(out) or None})


# ---------------------------------------------------------------- the Rust and browser checks

def everyday_rates(ids, *, joint=False):
    """If a pack panics before the batch prints its CSV, isolate it and recover the other packs."""
    exe = os.environ.get("TW_TRIP_BANDS_EXE")
    if not exe or not os.path.exists(exe):
        if joint:
            return None
        if ids:
            exe, _ = simbin.build(ROOT, "trip_bands", jobs="1")
    if not ids:
        return {}
    rates = _everyday_rates(ids, exe)
    missing = [i for i in ids if i not in rates]
    if len(ids) > 1:
        for i in missing:
            rates.update(_everyday_rates([i], exe))
    return rates


def joint_rates(ids):
    """T-3682: the rates after a joint solve, from the runner's built program (TW_TRIP_BANDS_EXE) only: the
    solve rewrites `everyday_kept_*`, which they read. Without the binary None, since a build from
    sim/ takes minutes to an hour; the checks then SKIP and say why."""
    return everyday_rates(ids, joint=True)


def _everyday_rates(ids, exe):
    cmd = [exe, "--packs-dir", PACKS, "--no-market", "--day", "weekday", "--csv",
           *(os.path.join(PACKS, f"{i}.json") for i in ids)]
    # Full paths for --all and large solves can exceed the Windows command line limit.
    if len(ids) > 1 and len(subprocess.list2cmdline(cmd)) >= 32767:
        mid = len(ids) // 2
        return _everyday_rates(ids[:mid], exe) | _everyday_rates(ids[mid:], exe)
    # The gate judges the pack alone. PACKS has no game attractions.json.
    p = subprocess.run(cmd, env=dict(os.environ, TW_GAME_JSON=PACKS), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    totals = {}
    for row in csv.DictReader(io.StringIO(p.stdout)):
        kind = row["kind"]
        if kind not in ("commute", "long"):
            trips = totals.setdefault(row["pack"], {})
            trips[kind] = trips.get(kind, 0) + float(row["trips"])
    rates = {}
    for city, trips in totals.items():
        # The CSV counts both legs and its residents are commute weights.
        try:
            pop = float(load(city)[1]["pop"].sum(dtype=np.float64))
        except (OSError, KeyError, ValueError, AssertionError) as err:
            rates[city] = {"error": f"cannot read population: {err}"}
            continue
        if pop <= 0:
            rates[city] = {"error": "no residents"}
            continue
        rates[city] = {k: round(v / (2 * pop), 5 if k == "university" else 4) for k, v in trips.items()}
    m = re.search(r"panicked at [^\n]*\n([^\n]+)", p.stdout + "\n" + p.stderr)
    if len(ids) == 1 and ids[0] not in rates and m:
        rates[ids[0]] = {"error": m.group(1).strip()[:300]}
    if not rates:
        print(p.stdout[-2000:], p.stderr[-3000:], flush=True)
    return rates


def chain(sx, sy, start, heading, used):
    """Stations from `start` onward: each step the nearest unused station LINE_GAP_M to LINE_STEP_M
    on, within LINE_TURN_DEG of the heading so far (so the chain follows a curving line)."""
    out, i, h, run = [], start, heading, 0.0
    while len(out) < LINE_MAX // 2:
        dx, dy = sx - sx[i], sy - sy[i]
        d = np.hypot(dx, dy)
        turn = np.abs((np.degrees(np.arctan2(dy, dx)) - h + 180) % 360 - 180)
        ok = (d >= LINE_GAP_M) & (d <= min(LINE_STEP_M, LINE_KM * 500 - run)) & (turn <= LINE_TURN_DEG)
        ok[list(used | set(out))] = False
        if not ok.any():
            break
        j = int(np.flatnonzero(ok)[np.argmin(d[ok])])
        h = float(np.degrees(np.arctan2(dy[j], dx[j])))
        run += float(d[j])
        out.append(j)
        i = j
    return out


def test_line(header, a, f, reg):
    """T-424: the browser check's test line from OSM stations: through the station nearest the
    centre, each way along whichever chain of stations is longest; else made up on the most
    populous heading."""
    cx, cy = to_xy(header, reg["center"][0], reg["center"][1])
    st = [s for s in f.get("stations", []) if s[0]]
    best = []
    if st:
        sx, sy = to_xy(header, [s[1] for s in st], [s[2] for s in st])
        near = (np.hypot(sx - cx, sy - cy) < STATION_KM * 1000) & ~f["mask"].at(sx, sy)
        st = [s for s, k in zip(st, near) if k]
        sx, sy = sx[near], sy[near]
    if st:
        s0 = int(np.argmin(np.hypot(sx - cx, sy - cy)))
        for deg in range(0, 180, 10):
            fwd = chain(sx, sy, s0, deg, {s0})
            back = chain(sx, sy, s0, deg + 180, {s0} | set(fwd))
            line = back[::-1] + [s0] + fwd
            if len(line) > len(best):
                best = line
    if len(best) >= LINE_MIN:
        seen, line = set(), []
        for i in best:
            nm = st[i][0]
            while nm in seen:
                nm += " 2"
            seen.add(nm)
            line.append([nm, round(st[i][1], 5), round(st[i][2], 5)])
        return line, "OSM stations"
    # made up: 9 stops 1.2 km apart on the heading with most people within 600 m, 5 km each way
    px, py, pop = a["x_m"].astype(np.float64), a["y_m"].astype(np.float64), a["pop"].astype(np.float64)
    top, heading = -1.0, 0.0
    for deg in range(0, 180, 5):
        t = math.radians(deg)
        ux, uy = math.cos(t), math.sin(t)
        along = (px - cx) * ux + (py - cy) * uy
        off = np.abs(-(px - cx) * uy + (py - cy) * ux)
        s = pop[(off < 600) & (np.abs(along) < 5000)].sum()
        if s > top:
            top, heading = s, t
    pts = [(cx + k * 1200 * math.cos(heading), cy + k * 1200 * math.sin(heading)) for k in range(-4, 5)]
    lo, la = lonlat(header, [p[0] for p in pts], [p[1] for p in pts])
    return [[f"{reg['name']} {i + 1}", round(float(x), 5), round(float(y), 5)] for i, (x, y) in enumerate(zip(lo, la))], "made up"


def water_pair(header, f, reg):
    """Two land points either side of the water run nearest the centre, from the pack's own mask:
    rows within 5 km, a run at least 200 m wide (else 100 m), land on both sides; failing that, rows
    within 30 km (a desert centre: Flagstaff, T-1018)."""
    m = f["mask"]
    cx, cy = to_xy(header, reg["center"][0], reg["center"][1])
    c0 = int((float(cx) - m.x0) / m.cell)
    r0 = int((float(cy) - m.y0) / m.cell)
    for reach_m, min_px in ((5000, 8), (5000, 4), (30000, 8), (30000, 4)):
        best = None
        for dr in range(0, int(reach_m / m.cell)):
            for r in {r0 - dr, r0 + dr}:
                if not 0 <= r < m.H:
                    continue
                for s, e in m.runs(r):  # runs never touch, so land lies either side
                    if e - s < min_px or s < 3 or e + 3 > m.W:
                        continue
                    d = math.hypot((s + e) / 2 - c0, r - r0)
                    if best is None or d < best[0]:
                        best = (d, r, s, e)
            if best is not None and dr * m.cell > max(1000.0, best[0] * m.cell):
                break
        if best is not None:
            _, r, s, e = best
            y = m.y0 + (r + 0.5) * m.cell
            xs = [m.x0 + (s - 2) * m.cell, m.x0 + (e + 2) * m.cell]
            lo, la = lonlat(header, xs, [y, y])
            return [[round(float(lo[0]), 5), round(float(la[0]), 5)], [round(float(lo[1]), 5), round(float(la[1]), 5)]]
    return None


def purposes_in_reach(header, a, line):
    """T-615: the browser check's purposes the test line can carry: work and social always, the
    others when the pack has sites of that purpose within REACH_M of a station of the line.
    Returns (required, {purpose: why it is not required})."""
    x, y = to_xy(header, [s[1] for s in line], [s[2] for s in line])
    required, unreached = ["work", "social"], {}
    for purpose, key in REACH_ARRAYS.items():
        w = a[key].astype(np.float64) if key in a else None
        if w is None or w.sum() <= 0:
            unreached[purpose] = "the pack has no sites"
            continue
        near = np.zeros(len(w), bool)
        for sx, sy in zip(x, y):
            near |= np.hypot(a["x_m"] - sx, a["y_m"] - sy) < REACH_M
        if (w[near] > 0).any():
            required.append(purpose)
        else:
            unreached[purpose] = f"no sites within {REACH_M / 1000:g} km of the line ({int((w > 0).sum())} elsewhere)"
    return required, unreached


def browser_row(city, header, a, f, reg, out_dir):
    """The browser check's row for one pack ({id, row, out, json} for city-browser.mjs's ROWS, and
    what the result adds)."""
    line, how = test_line(header, a, f, reg)
    required, unreached = purposes_in_reach(header, a, line)
    # no water run within 30 km (Tamanrasset, Tanta): the page skips the crossing check (T-2897)
    pair = water_pair(header, f, reg) if f.get("mask") is not None else None
    # the name the game shows, as zoneNames.ts's zoneName (docs/zones.md "Names")
    game = os.path.join(ROOT, "app", "src", "game")
    shown = reg["name"]
    names = os.path.join(game, "zone-shown.json")
    if os.path.exists(names):
        with open(names, encoding="utf-8") as fh:
            shown = json.load(fh).get(city) or shown
    names = os.path.join(game, "zone-names.json")
    if os.path.exists(names):
        with open(names, encoding="utf-8") as fh:
            shown = (json.load(fh).get(city) or {}).get("name") or shown
    row = {"task": "T-538", "name": shown, "centre": reg["center"], "water": pair, "lineName": "Gate test",
           "colour": "#2a7ab0", "view": reg["center"], "line": line, "purposes": required}
    rp = os.path.join(out_dir, f"{city}.row.json")
    with open(rp, "w", encoding="utf-8") as fh:
        json.dump(row, fh, ensure_ascii=False)
    return ({"id": city, "row": rp, "out": os.path.join(out_dir, f"{city}-"), "json": os.path.join(out_dir, f"{city}.browser.json"),
             "people": float(f.get("pop") or 0)},
            {"line_from": how, "stations": len(line), "unreached": unreached})


BROWSER_SESSIONS = int(os.environ.get("BROWSER_SESSIONS", 3))  # T-965: a zone's check slows with each zone open in its page
# T-2040: a zone this big gets a session of its own. Jakarta (37.5M) passed its checks, then its
# page never let the next zone start, twice; alone it passed in 18 s.
BIG_ZONE_PEOPLE = 20e6
# T-2040: a session whose log has not grown this long is stopped (its zone retried alone, or failed
# if it was alone) and its other zones go on in a fresh one. city-browser.mjs prints before each
# wait and reports progress during the longer new-game wait.
BROWSER_STALL_S = int(os.environ.get("BROWSER_STALL_S", 600))


def browser_parts(rows):
    """The sessions to run: each zone over BIG_ZONE_PEOPLE alone, the rest split in plan order over
    BROWSER_SESSIONS."""
    big = [[r] for r in rows if r.get("people", 0) > BIG_ZONE_PEOPLE]
    rest = [r for r in rows if r.get("people", 0) <= BIG_ZONE_PEOPLE]
    k = max(1, min(BROWSER_SESSIONS, len(rest)))
    size = -(-len(rest) // k)
    return big + [p for p in (rest[n * size:(n + 1) * size] for n in range(k)) if p]


# T-2399: this many rows' browser checks in, none passed and all failing the same way, the rest are not run
# (an app change that breaks the check made every zone wait 300 s, twice, and Jakarta's parked)
BROWSER_SAME_FAIL = int(os.environ.get("BROWSER_SAME_FAIL", 3))


def failure_signature(res, ids):
    """How a browser result failed, with row ids and numbers taken out, so the same fault on different rows compares
    equal; None for a pass."""
    if res.get("pass"):
        return None
    bad = [k["name"] for k in res.get("checks", []) if not k["ok"]]
    why = "" if bad else str(res.get("error") or "no result").strip().split("\n")[0]
    for i in sorted(ids, key=len, reverse=True):
        why = why.replace(i, "<id>")
    return re.sub(r"\d+(\.\d+)?", "#", f"failed: {bad} {why}".strip())


def _kill_tree(p):
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
    p.kill()  # our own handle still ends the session where taskkill is refused (a Codex agent's sandbox)
    try:
        p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        pass


def browser_run(rows, out_dir, stall_s=None, script=None):
    """city-browser.mjs on the rows, BROWSER_SESSIONS sessions at once (T-928, T-965; browser_parts):
    {id: its result}. A session silent for BROWSER_STALL_S is stopped (T-2040)."""
    stall_s = BROWSER_STALL_S if stall_s is None else stall_s
    maps = checkout.MAPS
    for r in rows:
        if os.path.exists(r["json"]):
            os.remove(r["json"])
    queue = [(p, len(p) == 1) for p in browser_parts(rows)]
    running, said, n = [], {}, 0
    # each row's result printed as it lands, so the gate's log keeps growing for the runner's quiet watch (T-1308)
    seen, beat, stopped = set(), time.time(), None

    def same_failure(rows, seen):
        sigs = set()
        for r in rows:
            if r["id"] in seen:
                with open(r["json"], encoding="utf-8") as fh:
                    got = json.load(fh)
                sigs.add(failure_signature({"pass": all(c["ok"] for c in got.get("checks", [])) and bool(got.get("checks")) and not got.get("error"),
                                            "checks": got.get("checks", []), "error": got.get("error")}, [x["id"] for x in rows]))
        return next(iter(sigs)) if len(sigs) == 1 and None not in sigs else None

    def finish(s, stalled=False):
        s["log"].seek(0)
        text = s["log"].read()
        s["log"].close()
        if stalled:
            with open(os.path.join(out_dir, f"browser-stalled-{s['part'][0]['id']}-{s['n']}.log"), "w", encoding="utf-8") as fh:
                fh.write(text)
        for f in (s["lst"], s["log"].name):
            with contextlib.suppress(OSError):
                os.remove(f)
        for r in s["part"]:
            said.setdefault(r["id"], text)

    while queue or running:
        while queue and len(running) < BROWSER_SESSIONS:
            part, alone = queue.pop(0)
            lst = os.path.join(out_dir, f"browser-rows-{os.getpid()}-{n}.json")
            with open(lst, "w", encoding="utf-8") as fh:
                json.dump(part, fh, ensure_ascii=False)
            env = dict(os.environ, ROWS=lst, WORKERS=os.environ.get("WORKERS", "1"))
            log = open(os.path.join(out_dir, f"browser-{os.getpid()}-{n}.log"), "w+", encoding="utf-8", errors="replace")
            p = subprocess.Popen(["node", script or os.environ.get("TW_BROWSER_SCRIPT") or os.path.join(HERE, "city-browser.mjs")], cwd=maps, env=env,
                                 stdout=log, stderr=subprocess.STDOUT)
            running.append({"part": part, "alone": alone, "lst": lst, "log": log, "p": p, "n": n, "size": -1, "still": time.time()})
            n += 1
        time.sleep(1 if stall_s < 60 else 5)
        for s in list(running):
            for r in s["part"]:
                if r["id"] not in seen and os.path.exists(r["json"]):
                    seen.add(r["id"])
                    print(f"  browser {r['id']}: result in ({len(seen)} of {len(rows)})", flush=True)
            if s["p"].poll() is not None:
                finish(s)
                running.remove(s)
                continue
            size, now = os.path.getsize(s["log"].name), time.time()
            if size != s["size"]:
                s["size"], s["still"] = size, now
                continue
            if now - s["still"] < stall_s:
                continue
            # T-2040: stuck (Jakarta's page after its checks, its timers never firing)
            _kill_tree(s["p"])
            running.remove(s)
            left = [r for r in s["part"] if not os.path.exists(r["json"])]
            if not left:
                finish(s)
                continue
            stuck, rest = left[0], left[1:]
            finish(s, stalled=True)
            said.pop(stuck["id"], None)
            if s["alone"]:
                with open(stuck["json"], "w", encoding="utf-8") as fh:
                    json.dump({"city": stuck["id"], "checks": [], "stalled": True,
                               "error": f"browser session made no progress for {stall_s / 60:.0f} min, alone in it; stopped"}, fh)
                print(f"  browser {stuck['id']}: no progress for {stall_s / 60:.0f} min alone in its session; FAIL", flush=True)
            else:
                queue.insert(0, ([stuck], True))
                print(f"  browser {stuck['id']}: no progress for {stall_s / 60:.0f} min; tried again alone", flush=True)
            if rest:
                queue.insert(1 if not s["alone"] else 0, (rest, len(rest) == 1))
        if time.time() - beat > 300:
            beat = time.time()
            print(f"  browser: {len(seen)} of {len(rows)} rows in", flush=True)
        if len(rows) > BROWSER_SAME_FAIL and len(seen) >= BROWSER_SAME_FAIL and (sig := same_failure(rows, seen)):
            for s in running:
                _kill_tree(s["p"])
                finish(s)
            running.clear()
            queue.clear()
            print(f"  browser: the first {len(seen)} rows all failed the same way ({sig}); the rest are not run", flush=True)
            stopped = sig
    out = {}
    for r in rows:
        got = {}
        if os.path.exists(r["json"]):
            with open(r["json"], encoding="utf-8") as fh:
                got = json.load(fh)
        checks = got.get("checks", [])
        with open(r["row"], encoding="utf-8") as fh:
            want = 8 if json.load(fh).get("water") else 7  # no water pair: no crossing check (T-2897)
        res = {"pass": len(checks) == want and all(c["ok"] for c in checks), "checks": checks}
        if got.get("tries", 1) > 1:
            res["tries"] = got["tries"]
        if not res["pass"] and all(c["ok"] for c in checks):  # died after passing checks (T-788)
            res["error"] = (got.get("error") or said.get(r["id"]) or "no result")[-400:]
        sig = failure_signature(dict(res, error=got.get("error") or said.get(r["id"])), [x["id"] for x in rows])
        if stopped and not os.path.exists(r["json"]):
            res, sig = {"pass": False, "checks": [], "error": f"not run: {stopped}"}, stopped
        if sig:
            res["sig"] = sig  # the gate reads this: every row failing one way is a fault of the run (T-2399)
        out[r["id"]] = res
    return out


# T-5884: the browser check opens about this share of a gate's rows, at least 1 and at most 1 + this share, its
# special rows first (browser_sample); of about 690 rows checked to 12-08 3 failed, one of them a row's own fault
BROWSER_SAMPLE = float(os.environ.get("BROWSER_SAMPLE", 0.1))
PARTS_OFF_SHARE = 0.01  # a row with this share of its people off its first land part (the pack's `parts`)
HISTORY = os.path.join(os.path.dirname(OUT), "world_run", "*", "gate")  # every run's gate results


def browser_before(city):
    """Whether a gate's browser check of the row failed before, in any run's results (HISTORY)."""
    for p in glob.glob(os.path.join(HISTORY, f"{city}.json")):
        with contextlib.suppress(OSError, ValueError), open(p, encoding="utf-8") as fh:
            if (json.load(fh).get("browser") or {}).get("pass") is False:
                return True
    return False


def browser_sample(ids, reg, seed):
    """{id: why it is sampled} of the rows `ids`, from their pack headers: every row whose browser check failed before,
    then the special rows in this order (each list once, the most people first in it), then rows in an order seeded by
    `seed` and the id, so a rerun of a batch picks the same; besides the failed ones, about BROWSER_SAMPLE of the rows,
    at least 1, at most 1 + BROWSER_SAMPLE of them. A header that does not read gives no special row."""
    head = {}
    for i in ids:
        with contextlib.suppress(OSError, ValueError):
            head[i] = shared_lock.read_json(os.path.join(PACKS, f"{i}.json"))
    ids = sorted(ids, key=lambda i: (-float((head.get(i, {}).get("totals") or {}).get("pop") or 0), i))
    # rows whose check failed before are always checked, outside the cap (Anita 12-08: 3 of about 690)
    failed = {i: "its browser check failed before" for i in ids if browser_before(i)}
    rest = len(ids) - len(failed)
    most = int(1 + BROWSER_SAMPLE * rest)
    want = min(most, max(1, round(BROWSER_SAMPLE * rest)))
    country = {i: reg[i].get("country") or head.get(i, {}).get("country") for i in ids}
    had = {c.get("country") for i, c in reg.items() if i not in country}
    new, seen = [], set()
    for i in ids:
        if country[i] and country[i] not in had | seen:
            new.append(i)
            seen.add(country[i])

    def off_first(i):
        people = (head.get(i, {}).get("parts") or {}).get("people") or [0]
        return sum(people[1:]) / max(sum(people), 1.0)
    special = [([i for i in ids if i not in failed][:1], "the most people"),
               (new, "a country new to the registry"),
               ((i for i in ids if off_first(i) >= PARTS_OFF_SHARE), "land parts the network cannot cross")]
    out = {}
    for rows, why in special:
        for i in rows:
            if len(out) >= most:
                break
            if i not in failed:
                out.setdefault(i, why)
    for i in sorted(ids, key=lambda i: hashlib.sha1(f"{seed} {i}".encode()).hexdigest()):
        if len(out) >= want:
            break
        if i not in failed:
            out.setdefault(i, "random")
    return {**failed, **out}


# Rows all failing one way may be the rows or the app (Spain's 2 rows, under BROWSER_SAME_FAIL, parked for an app copy
# missing a file), so a shipped zone checked the same way tells them apart; smoke.mjs uses the same zone
CONTROL_ZONE = os.environ.get("GATE_CONTROL_ZONE", "mcu")


def control_fault(seen, reg, logs, out_dir):
    """The message when every row failed the browser check one way (seen: {id: its browser result}) and CONTROL_ZONE
    fails it too; None otherwise, and the rows are judged as they are."""
    sigs = {r.get("sig") for r in seen.values()}
    got = prepare(CONTROL_ZONE, reg.get(CONTROL_ZONE), logs) if len(sigs) == 1 and None not in sigs else {}
    if isinstance(got, dict):  # nothing to tell apart, or the control's pack unreadable
        return None
    f, header, a = got
    print(f"  browser: every row failed the same way; checking {CONTROL_ZONE}, already shipped", flush=True)
    ctl = browser_run([browser_row(CONTROL_ZONE, header, a, f, reg[CONTROL_ZONE], out_dir)[0]], out_dir)[CONTROL_ZONE]
    return None if ctl["pass"] else (f"the browser check failed on all {len(seen)} rows ({next(iter(sigs))}) and on "
                                     f"{CONTROL_ZONE}, already shipped ({ctl.get('sig')}), so the app or the check is at fault")


# ---------------------------------------------------------------- other packs unchanged

def _unmangle(s):
    """Text as first written: packs read in the locale code page re-encoded UTF-8 once per pass
    ("LÃ¤nder", "LÃƒÂ¤nder"), which is no change to the pack (T-768)."""
    for _ in range(4):
        try:
            t = s.encode("cp1252").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return s
        if t == s:
            return s
        s = t
    return s


def _round(v):
    if isinstance(v, str):
        return _unmangle(v)
    if isinstance(v, float):
        return float(f"{v:.9g}")
    if isinstance(v, dict):
        return {k: _round(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_round(x) for x in v]
    return v


def pack_hashes(city):
    """{item: sha} for one pack: each array of its .bin, its header without the arrays' offsets,
    the gravity block and any retired layer, the gravity block, and its outline."""
    import packio
    out = {}
    h = shared_lock.read_json(os.path.join(PACKS, f"{city}.json"))
    buf = shared_lock.read_bytes(os.path.join(PACKS, f"{city}.bin"))
    for arr in h["arrays"]:
        if arr["name"] == packio.RETIRED_LAYER:
            continue
        size = packio.SIZES.get(arr["dtype"], 1)
        out[arr["name"]] = hashlib.sha1(buf[arr["offset"]:arr["offset"] + arr["count"] * size]).hexdigest()
    rest = {k: v for k, v in h.items() if k not in ("arrays", "gravity", packio.RETIRED_LAYER)}
    # the merge's stamp of the res-9 pack it came from changes with the res-9 pack's gravity (T-540)
    stamp = (rest.get("merged") or {}).get("source") if isinstance(rest.get("merged"), dict) else None
    if stamp is not None:
        # the whole merge block, its counts included: the arrays show any change to cells, and a re-merge by
        # newer merge_cells code counts differently with the same cells (T-725's part count; T-2301's brv,
        # merged 2026-10-23, re-merged with identical arrays and cells_merged 5485 -> 5487)
        rest.pop("merged")
    # figures to 9 significant digits: a re-merge recomputes shares in another order (T-540:
    # Rotterdam's school location_match_share moved by one bit in its last place)
    out["header"] = hashlib.sha1(json.dumps(_round(rest), sort_keys=True).encode()).hexdigest()
    out["header:merged_source"] = hashlib.sha1(json.dumps(stamp, sort_keys=True).encode()).hexdigest()
    out["header:gravity"] = hashlib.sha1(json.dumps(h.get("gravity"), sort_keys=True).encode()).hexdigest()
    out["boundary"] = hashlib.sha1(shared_lock.read_bytes(os.path.join(PACKS, f"{city}.boundary.geojson"))).hexdigest()
    return out


_hashes = {}


def pack_stats():
    """{file name: (modified ns, size)} of every file in data/packs, from one directory read: a stat
    of each pack's files took 2.5 s a pack gated (T-930)."""
    out = {}
    with os.scandir(PACKS) as it:
        for e in it:
            st = e.stat()
            out[e.name] = (st.st_mtime_ns, st.st_size)
    return out


def pack_hashes_now(city, stats=None):
    """pack_hashes, kept while the pack's files are unchanged (`stats`: pack_stats, else each file's
    own): a gate of many packs compares every other pack once, not once a pack (T-928)."""
    names = [f"{city}{x}" for x in (".json", ".bin", ".boundary.geojson")]
    if stats is None:
        stats = {}
        for n in names:
            with contextlib.suppress(FileNotFoundError):
                st = os.stat(os.path.join(PACKS, n))
                stats[n] = (st.st_mtime_ns, st.st_size)
    key = tuple(stats.get(n) for n in names)
    if _hashes.get(city, (None,))[0] != key:
        _hashes[city] = (key, pack_hashes(city))
    return _hashes[city][1]


def snapshot(path):
    snap = {c: pack_hashes(c) for c in registry()}
    with open(path, "w") as f:
        json.dump(snap, f)
    print(f"snapshot of {len(snap)} packs -> {path}")


def other_packs_changed(ids, path):
    """Registered packs outside `ids` whose files changed since snapshot `path` (computed once per gate: a changed
    pack elsewhere is a gate fault with no verdict, never a per-row park)."""
    if not path:
        return []
    snap, now, stats, skip_ids = read_json(path), registry(), pack_stats(), set(ids)
    bad = []
    for other, before in snap.items():
        # a pack taken out of the registry since (another run's park or rebuild, T-786) is no concern of this gate
        if other in skip_ids or other not in now:
            continue
        if f"{other}.json" not in stats:
            bad.append(f"{other} gone")
            continue
        diff = changed_items(other, before, False, stats)
        if diff:
            bad.append(f"{other}: {', '.join(diff[:6])}")
    return bad


def changed_items(city, before, solved, stats=None):
    """What of the pack differs from its snapshot hashes `before`, its gravity allowed when `solved`."""
    h = pack_hashes_now(city, stats)
    allowed = GRAVITY_ONLY | {"header:gravity", "header:merged_source"} if solved else set()
    return sorted(k for k in set(before) | set(h) if before.get(k) != h.get(k) and k not in allowed)


# ---------------------------------------------------------------- main

def clean(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, tuple):
        return list(v)
    raise TypeError(type(v))


def prepare(city, reg, logs):
    """(figures, header, arrays) of one pack, or its result when its figures cannot be read."""
    try:
        return figures(city, reg, logs)
    except Exception as e:
        import traceback
        traceback.print_exc()
        checks = [{"name": "figures", "status": "FAIL", "value": None, "detail": f"{type(e).__name__}: {e}"}]
        return {"city": city, "verdict": "park", "checks": checks}


def verdict_of(city, reg, f, header, rates, br, opts):
    with timed(city, "joint_borders"):
        jb = joint_borders(city, header, opts.get("pairs"))
    checks = checks_of(city, f, rates, br, jb)
    verdict = "park" if any(c["status"] == "FAIL" for c in checks) else "ship"
    # the bytes judged (world_run's gate_record.pack_sha): a later reader trusts the verdict only for these (T-5883)
    sha = {f"{x}_sha256": hashlib.sha256(shared_lock.read_bytes(os.path.join(PACKS, f"{city}.{x}"))).hexdigest()
           for x in ("json", "bin")}
    return {"city": city, "kind": reg.get("kind", "city"), "gated": datetime.datetime.now().isoformat(timespec="seconds"),
            "verdict": verdict, "checks": checks, "browser": br, "pack_sha": sha}


def run_joint(city, reg, rates, opts):
    """T-930: the re-gate after a joint solve (joint_figures)."""
    try:
        f, header = joint_figures(city, reg, rates is not None)
        own = changed_items(city, read_json(opts["since"])[city], True)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"city": city, "verdict": "park", "checks": [{"name": "figures", "status": "FAIL", "value": None,
                                                             "detail": f"{type(e).__name__}: {e}"}]}
    checks = joint_checks_of(city, f, own, joint_borders(city, header, opts.get("pairs")), rates, opts.get("before"))
    return {"city": city, "kind": reg.get("kind", "city"), "gated": datetime.datetime.now().isoformat(timespec="seconds"),
            "verdict": "park" if any(c["status"] == "FAIL" for c in checks) else "ship", "checks": checks, "joint": True}


def run(city, reg, logs, rates, opts):
    # a pack not in the snapshot (registered after it) has nothing to be held to: the whole gate
    if opts.get("joint") and city in read_json(opts["since"]):
        with timed(city, "joint_checks"):
            return run_joint(city, reg, rates, opts)
    got = prepare(city, reg, logs)
    if isinstance(got, dict):
        return got
    return verdict_of(city, reg, got[0], got[1], rates, None, opts)


def run_many(ids, reg, logs, rates, opts):
    """T-928, --browser: every pack's figures, then the browser check for a sample of them (browser_sample, T-5884;
    browser_run), then each verdict. Yields (id, result). A check at fault (control_fault) ends the gate with no
    verdict: the rows are not to blame."""
    sample = browser_sample(ids, reg, opts.get("sample") or "")
    print(f"browser: {len(sample)} of {len(ids)} rows sampled: " + ", ".join(f"{c} ({why})" for c, why in sample.items()), flush=True)
    ready, rows, extra, lost = {}, [], {}, []
    # the sampled rows first: one whose figures fail (it parks on them) gives its place to the next row that reads
    for city in [*sample, *(i for i in ids if i not in sample)]:
        got = prepare(city, reg[city], logs)
        if isinstance(got, dict):
            ready[city] = got
            if sample.pop(city, None):
                lost.append(city)
            continue
        f, header, a = got
        if lost and city not in sample:
            sample[city] = f"in place of {lost.pop(0)}, whose figures failed"
            print(f"browser: {city} sampled, {sample[city]}", flush=True)
        if city in sample:
            with timed(city, "browser_row"):
                row, extra[city] = browser_row(city, header, a, f, reg[city], opts["out"])
            extra[city]["sampled"] = sample[city]
            rows.append(row)
        f.pop("mask", None)  # the mask and arrays only make the row; a region's worth would stay in memory
        ready[city] = (f, header)
    t0 = datetime.datetime.now()
    seen = browser_run(rows, opts["out"]) if rows else {}
    took = (datetime.datetime.now() - t0).total_seconds()
    for r in rows:  # the sessions share the packs, so each gets its share of the wall
        SECONDS.setdefault(r["id"], {})["browser"] = took / len(rows)
    print(f"browser: {len(rows)} packs in {min(BROWSER_SESSIONS, len(rows))} sessions, {took:.0f} s", flush=True)
    fault = control_fault(seen, reg, logs, opts["out"])
    if fault:
        raise SystemExit(f"browser check at fault, no verdict for {' '.join(seen)}: {fault}")
    for city in ids:
        got = ready[city]
        if isinstance(got, dict):
            yield city, got
            continue
        br = dict(extra.get(city, {}), **seen.get(city, {}))  # {}: not sampled
        yield city, verdict_of(city, reg[city], got[0], got[1], rates, br, opts)


def summary(r):
    fails = [c for c in r["checks"] if c["status"] == "FAIL"]
    warns = [c for c in r["checks"] if c["status"] == "WARN"]
    skips = sum(c["status"] == "SKIP" for c in r["checks"])

    def short(c):
        v = c.get("value")
        return c["name"] + (f" {v:.4g}" if isinstance(v, (int, float)) else "")
    s = f"{r['city']} {'SHIP' if r['verdict'] == 'ship' else 'PARK'}"
    if fails:
        s += "; FAIL " + ", ".join(short(c) for c in fails)
    if warns:
        s += "; WARN " + ", ".join(short(c) for c in warns)
    return s + f"; {skips} skipped"


def fleet(out_dir):
    reg = registry()
    vals = {}
    for city in reg:
        p = os.path.join(out_dir, f"{city}.json")
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        for c in r["checks"]:
            v = c.get("value")
            if c["name"] in THRESHOLDS and isinstance(v, (int, float)) and c["status"] != "SKIP":
                vals.setdefault(c["name"], []).append(v)
    ranges = {k: [min(v), max(v)] for k, v in vals.items()}
    with open(FLEET, "w") as f:
        json.dump({"task": "T-538", "built": datetime.date.today().isoformat(), "packs": len(reg),
                   "what": "each figure's min and max over the registered packs; the gate WARNs outside [min / 1.5, max x 1.5]",
                   "ranges": ranges}, f, indent=1)
    print(f"{len(ranges)} ranges -> {FLEET}")


def browser_only(ids, reg, logs, out):
    """The browser check on the packs and nothing else, to see that the check itself works on the app as it is
    (checks/smoke.mjs runs it on one small zone). Exits 1 when any fails."""
    rows = []
    for city in ids:
        got = prepare(city, reg[city], logs)
        if isinstance(got, dict):
            print(f"FAIL browser {city}: {got.get('verdict')} before the browser check: "
                  f"{[c['name'] for c in got.get('checks', []) if c['status'] == 'FAIL']}")
            raise SystemExit(1)
        f, header, a = got
        rows.append(browser_row(city, header, a, f, reg[city], out)[0])
    bad = 0
    for city, res in browser_run(rows, out).items():
        ok = res["pass"]
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} browser {city}: {len(res['checks'])} checks" + ("" if ok else f" ({res.get('sig')}; {res.get('error', '')[-200:]})"))
    raise SystemExit(1 if bad else 0)


def main(argv):
    def opt(flag, default=None):
        return argv[argv.index(flag) + 1] if flag in argv else default
    out = opt("--out", OUT)
    os.makedirs(out, exist_ok=True)
    if argv and argv[0] == "snapshot":
        return snapshot(argv[1])
    if argv and argv[0] == "fleet":
        return fleet(out)
    if argv and argv[0] == "rates":
        with open(opt("--to"), "w", encoding="utf-8") as fh:
            json.dump(joint_rates(argv[1].split(",")) or {}, fh)
        return
    if argv and argv[0] == "stations":
        exs = opt("--extracts").split(",")
        write_water_points(argv[1], exs)
        return write_stations(argv[1], exs)
    reg = registry()
    valued = {i for i, x in enumerate(argv) if i and argv[i - 1] in ("--log", "--since", "--out", "--pairs", "--rates-before", "--sample")}
    ids = list(reg) if "--all" in argv else [x for i, x in enumerate(argv) if not x.startswith("--") and i not in valued]
    if not ids:
        raise SystemExit(__doc__)
    logs = dict(x.split("=", 1) for i, x in enumerate(argv) if i and argv[i - 1] == "--log")
    if "--browser-only" in argv:  # T-2399: the browser check alone, for smoke.mjs; BASE names the Vite
        return browser_only([i for i in ids if i in reg], reg, logs, out)
    joint = "--joint" in argv
    if joint and (not opt("--since") or "--browser" in argv):
        raise SystemExit("--joint needs --since <the snapshot before the solve> and takes no --browser")
    t = time.perf_counter()
    rates = None if "--no-rust" in argv else joint_rates(ids) if joint else everyday_rates(ids)
    for i in ids:  # one Rust run for every pack
        SECONDS.setdefault(i, {})["everyday_rates"] = (time.perf_counter() - t) / len(ids)
    opts = {"browser": "--browser" in argv, "since": opt("--since"), "out": out, "pairs": opt("--pairs"), "joint": joint, "sample": opt("--sample"),
            "before": read_json(opt("--rates-before")) if opt("--rates-before") and os.path.exists(opt("--rates-before")) else {}}
    lines = []
    short = [i for i in ids if i not in reg]
    for city in short:
        print(f"{city}: not in the registry", flush=True)
    ids = [i for i in ids if i in reg]
    rows_out = list(run_many(ids, reg, logs, rates, opts) if opts["browser"] else ((c, run(c, reg[c], logs, rates, opts)) for c in ids))
    if ids and opts["since"]:
        changed = other_packs_changed(ids, opts["since"])
        if changed:
            raise SystemExit(f"other packs changed since snapshot, no verdict: {'; '.join(changed[:10])}")
    for city, r in rows_out:
        if r["verdict"] != "ship":
            short.append(city)
        for c in r["checks"]:
            v = c.get("value")
            vs = f"{v:.4g}" if isinstance(v, (int, float)) else ""
            print(f"  {c['status']:4} {c['name']} {vs} {c.get('detail') or ''}".rstrip(), flush=True)
        r["seconds"] = {k: round(v, 2) for k, v in SECONDS.get(city, {}).items()}
        dst = os.path.join(out, f"{city}.json")
        with open(dst + ".part", "w", encoding="utf-8") as f:
            json.dump(r, f, indent=1, default=clean, ensure_ascii=False)
        shared_lock.replace_atomic(dst + ".part", dst)
        lines.append(summary(r))
        print(lines[-1], flush=True)
    if len(lines) > 1:
        print("\n".join(["", "summary:"] + lines))
    print(seconds_summary(ids), flush=True)
    # T-5736: a gate asked for packs passes only when each ships, so a chain or queue job stops at a PARK; world_run
    # reads each verdict from its file instead
    if short:
        print(f"not shipped: {' '.join(short)}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    # T-980: a hand run on a cp1252 console (`-I` ignores PYTHONIOENCODING) met non-Latin details
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main(sys.argv[1:])
