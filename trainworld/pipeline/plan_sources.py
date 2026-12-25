"""Sources, geometry, projection, ground distances and admin-unit readers for world_plan (T-4651).

Everything is computed in Mollweide metres on GHS-POP's 1 km grid (2025 epoch), a pixel counted where
its centre falls; distances that rules name (gaps across water, reach, borders in the log) on the
ground (T-2094).
"""
import collections
import hashlib
import json
import math
import os
import pickle
import subprocess
import sys
import unicodedata
import zipfile
from datetime import datetime
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pyogrio  # noqa: E402
import requests  # noqa: E402
import shapely  # noqa: E402
from pyproj import Transformer  # noqa: E402
from shapely import STRtree, contains_xy  # noqa: E402
from shapely.geometry import shape  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # its siblings under -I too, as the rebuild queue runs it
from geom import clip, overlay, polygonal, unite  # noqa: E402
from country_rules import (  # noqa: E402
    ABSORB,
    ARCHETYPE,
    CORRIDORS,
    COUNTY_ISO,
    DE_FACTO,
    DE_FACTO_TAKE,
    GB_SPLIT_FAR,
    LEFT_OUT,
    NE_FIX,
    NE_INSIDE,
    NE_PART,
    NE_REPLACE,
    NUTS_STRAY,
    SOLVE_REGIONS,
    ZONE_RULES,
)
import checkout  # noqa: E402
import shared_lock  # noqa: E402,F401  (puts tools/ on the path)
import twpaths  # noqa: E402  (the main checkout: an agent tree lacks citybrowser/)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/worldplan"
WORK = ROOT / "data/built/worldplan"  # costly to make again: kept out of data/work (T-5725)
PACKS = ROOT / "data/packs"
OUT = ROOT / "pipeline/world_plan.json"
STATE = WORK / "state.pkl"  # the plan's units and their shares (world_plan.py build, refill)
UCDB_LAYER = "GHS_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A"


def artifacts():
    return twpaths.maps() / "artifacts/trainworld"


def ucdb():
    return twpaths.maps() / f"citybrowser/data/{UCDB_LAYER}.gpkg"

ITL3 = ROOT / "data/raw/tier0/itl3_jan2025_uk_bgc.geojson"
NE = ROOT / "data/raw/world_field/ne_10m_admin_0_countries.zip"
NE_PLACES = ROOT / "data/raw/world_field/ne_10m_populated_places_simple.zip"
COUNTIES = ROOT / "data/raw/cb_2020_us_county_500k.zip"
REGISTRY = ROOT / "app/src/game/registry.json"
ZONE_NAMES = ROOT / "app/src/game/zone-names.json"  # the names the game shows, set by hand over the plan's
UA = {"User-Agent": "trainworld-pipeline/0.1 (rail game data build; python-requests)"}

GHSL = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL"
POP = ("GHS_POP_E2025_GLOBE_R2023A_54009_1000_V1_0",
       f"{GHSL}/GHS_POP_GLOBE_R2023A/GHS_POP_E2025_GLOBE_R2023A_54009_1000/V1-0/GHS_POP_E2025_GLOBE_R2023A_54009_1000_V1_0.zip")
FUA = ("GHS_FUA_UCDB2015_GLOBE_R2019A_54009_1K_V1_0",
       f"{GHSL}/GHS_FUA_UCDB2015_GLOBE_R2019A/V1-0/GHS_FUA_UCDB2015_GLOBE_R2019A_54009_1K_V1_0.zip")
NUTS = ("NUTS_RG_03M_2024_4326_LEVL_3.geojson",
        "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_03M_2024_4326_LEVL_3.geojson")
GEOFABRIK = ("geofabrik-index-v1.json", "https://download.geofabrik.de/index-v1.json")
GB_META = ("geoboundaries-gbOpen-ALL.json", "https://www.geoboundaries.org/api/current/gbOpen/ALL/ALL/")

MIN_POP = 1_000_000      # a metro's people (decision 1)
CENSUS_PRE_SHARE = 0.2   # pre-filter on GHSL before measuring census people inside an urban centre or FUA (T-5058)
CAP = 40_000_000         # people a pack (decision 4)
UNIT_SHARE = 0.5         # a unit is in when this share of its people live inside the area (decision 3)
FUA_SHARE = 0.5          # a FUA joins an urban centre holding this share of its people
MEDIAN_UNIT = 20_000     # the finest level where the median person's unit has this many people
GAP_MIN_KM2 = 5.0        # land of the country no unit covers, from this size, joins a unit (T-897)
GB_CACHE = "t6853"     # bump when gb_units' rules change: the cache beside each file is then rebuilt, and the plan
                       # state refused until `world_plan.py refill` (T-7282)
FAR_PART_KM = 50.0
ABSORB_STEP_M = 500.0    # spacing of the boundary points the nearest unit is found from
NUTS_STRAY_KM = 20.0
ARCHIPELAGO_KM = 50.0    # with `contiguous`, island zones this near join as one archipelago (Anita, 2026-10-22)

# T-3012: a zone or metro is one piece of land. Units (or a unit's whole land: its own exclaves stay with it) join
# into a piece when they lie within TOUCH_M, or within ARCHIPELAGO_KM with no other unit's land across the line
# between them (water, dead space); a line over other land by LAND_CROSS of its length off their own land is a break
TOUCH_M = 500.0
LAND_CROSS = 0.3
BRIDGE_SHARE = 0.25      # a free unit with this share of its people in a metro's area may join it to close a break

FWD = Transformer.from_crs("EPSG:4326", "ESRI:54009", always_xy=True)
INV = Transformer.from_crs("ESRI:54009", "EPSG:4326", always_xy=True)


def log(*a):
    print(*a, flush=True)


def fetch(name, url, sub=""):
    path = RAW / sub / name
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            r = requests.get(url, headers=UA, timeout=600)
            r.raise_for_status()
            break
        except requests.RequestException as e:
            if attempt == 3:
                raise
            log(f"  retry {url}: {e}")
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(r.content)
    os.replace(tmp, path)
    return path


def unzip(stem, url, ext):
    path = RAW / f"{stem}{ext}"
    if not path.exists():
        z = fetch(f"{stem}.zip", url)
        with zipfile.ZipFile(z) as f:
            f.extract(path.name, RAW)
    return path


def to_moll(g):
    return shapely.transform(g, lambda a: np.column_stack(FWD.transform(a[:, 0], a[:, 1])))


def to_ll(g):
    out = shapely.transform(g, lambda a: np.column_stack(INV.transform(a[:, 0], a[:, 1])))
    # a valid Mollweide outline can come out with rings crossing (Sudbury's zone in Canada's replan)
    if out.geom_type in ("Polygon", "MultiPolygon") and not out.is_valid:
        return polygonal(out)
    return out


def ascii_name(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if ord(c) < 128)


def latin(s):
    return bool(s) and all(not c.isalpha() or "LATIN" in unicodedata.name(c, "") for c in s)


# ---------------------------------------------------------------- ground distances

def ground_km(a, b):
    """Great-circle km between two Mollweide points (Mollweide's own distances run short off the
    equator: Moncton to Halifax measures under 150 km)."""
    (lon1, lat1), (lon2, lat2) = INV.transform(*a), INV.transform(*b)
    if not all(map(math.isfinite, (lon1, lat1, lon2, lat2))):  # off the map: a box corner past its edge
        return math.inf
    p1, p2 = math.radians(lat1), math.radians(lat2)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


# T-2094: gaps and lengths measured on the ground. Mollweide's own metres run 0.65-1.9x the ground's away from
# longitude 0, by direction (New Zealand: Cook Strait's 34 km measured 22, Oamaru to Dunedin's 93 measured 176)
_AEQD = {}
GEOD = None


def stretch(g):
    """The most Mollweide metres one ground metre spans, any direction, near Mollweide geometry (or geometries) g: at
    its extreme points, 10% over for the ground between."""
    c = shapely.get_coordinates(g)
    if not len(c):
        return 1.0
    p = c[[0, c[:, 0].argmin(), c[:, 0].argmax(), c[:, 1].argmin(), c[:, 1].argmax()]]
    lon, lat = INV.transform(p[:, 0], p[:, 1])
    cols = []
    sx, sy = np.where(p[:, 0] > 0, -10.0, 10.0), np.where(p[:, 1] > 0, -10.0, 10.0)  # steps inward, off no edge
    for dx, dy, step in ((sx, 0.0, sx), (0.0, sy, sy)):  # ground metres per Mollweide metre along x, then y
        ln, la = INV.transform(p[:, 0] + dx, p[:, 1] + dy)
        cols.append(np.column_stack([np.radians((ln - lon + 180) % 360 - 180) * np.cos(np.radians(lat)),
                                     np.radians(la - lat)]) * 6371e3 / step[:, None])
    s = np.linalg.svd(np.stack(cols, axis=2), compute_uv=False)
    return 1.1 / float(s[:, 1].min())


def ground_gap(a, b):
    """Ground metres between Mollweide geometries a and b, measured azimuthal equidistant on a's point nearest b."""
    if a.distance(b) == 0:
        return 0.0
    from shapely.ops import nearest_points
    p, _ = nearest_points(a, b)
    lon, lat = INV.transform(p.x, p.y)
    k = (round(lon, 1), round(lat, 1))
    if k not in _AEQD:
        _AEQD[k] = Transformer.from_crs("ESRI:54009", f"+proj=aeqd +lon_0={k[0]} +lat_0={k[1]} +ellps=WGS84",
                                        always_xy=True)
    t = _AEQD[k]
    a, b = (shapely.transform(g, lambda c: np.column_stack(t.transform(c[:, 0], c[:, 1]))) for g in (a, b))
    return float(a.distance(b))


def ground_within(a, b, m):
    """Whether Mollweide geometries a and b lie within m metres of each other on the ground."""
    return a.distance(b) <= m * stretch(a) and ground_gap(a, b) <= m


def ground_near(g, geoms, m, tree=None):
    """{index: ground metres} of the Mollweide geometries `geoms` within m metres of Mollweide geometry g on the ground;
    `tree`: an STRtree of them."""
    tree = STRtree(geoms) if tree is None else tree
    out = {}
    for k in tree.query(g, predicate="dwithin", distance=m * stretch(g)):
        d = ground_gap(g, geoms[int(k)])
        if d <= m:
            out[int(k)] = d
    return out


def ground_length(g):
    """Ground metres along Mollweide line g."""
    global GEOD
    if GEOD is None:
        from pyproj import Geod
        GEOD = Geod(ellps="WGS84")
    return float(GEOD.geometry_length(to_ll(g))) if not g.is_empty else 0.0


# ---------------------------------------------------------------- the 1 km population grid

class Pop:
    """GHS-POP 2025 at 1 km, read by TIFF tile (the whole grid is 2.6 GB as floats)."""
    X0, Y0, PIX = -18041000.0, 9000000.0, 1000.0

    def __init__(self, census=True):
        """`census` False: GHSL's own people everywhere (the gate's `pop_vs_ghsl`), no plan_people."""
        import tifffile
        self.tif = unzip(POP[0], POP[1], ".tif")
        self.tf = tifffile.TiffFile(self.tif)
        self.pg = self.tf.pages[0]
        self.th, self.tw = self.pg.tilelength, self.pg.tilewidth
        self.H, self.W = self.pg.imagelength, self.pg.imagewidth
        self.nx = math.ceil(self.W / self.tw)
        self.cache = collections.OrderedDict()
        self.fixes, self.raw, self.census = None, False, census

    def tile(self, ty, tx):
        key = (ty, tx)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        i = ty * self.nx + tx
        fh = self.tf.filehandle
        fh.seek(self.pg.dataoffsets[i])
        seg = np.asarray(self.pg.decode(fh.read(self.pg.databytecounts[i]), i)[0])
        a = seg.reshape(seg.shape[-3], seg.shape[-2]).astype(np.float32)
        a[a < 0] = 0  # nodata -200
        self.plan_people(ty, tx, a)
        self.cache[key] = a
        if len(self.cache) > 600:
            self.cache.popitem(last=False)
        return a

    def people_stamp(self):
        """All zones share this stamp because a tile can touch several countries."""
        import kept
        stamp = (self.census, kept.file_stamp(self.tif))
        if not self.census:
            return stamp
        import admin_totals
        import geom
        sources = []
        for a3, a2 in census_isos().items():
            cfg = {k: v for k, v in admin_totals.CONFIGS[a2].items() if k != "jobs"}
            files = [kept.file_stamp(admin_totals.source_path(cfg[k])) for k in ("totals", "polygons")]
            sources.append((a3, a2, cfg, files))
        replacements = [(iso, kept.file_stamp(path)) for iso, path in NE_REPLACE.items()]
        inputs = (stamp, kept.code_version(__file__, admin_totals.__file__, geom.__file__),
                  kept.file_stamp(NE), replacements, NE_FIX, NE_PART, NE_INSIDE, sources)
        return hashlib.sha256(repr(inputs).encode()).digest()

    def plan_people(self, ty, tx, a):
        """The pixels of a country with census totals (census_isos) scaled in place by their unit's factor
        (plan_factors), so the plan zones on the people its packs will hold (T-3763, T-2296)."""
        if self.raw or not self.census:
            return
        if self.fixes is None:  # iso2: [its land, prepared; its factors once a tile touches it]
            cs = countries()
            self.fixes = {a2: [territory_whole(a3, cs), None] for a3, a2 in census_isos().items()}
            for land, _ in self.fixes.values():
                shapely.prepare(land)
        x0, y1 = self.X0 + tx * self.tw * self.PIX, self.Y0 - ty * self.th * self.PIX
        box = shapely.box(x0, y1 - self.th * self.PIX, x0 + self.tw * self.PIX, y1)
        todo = []
        for k, fx in self.fixes.items():
            if not fx[0].intersects(box):
                continue
            if fx[1] is None:  # the factors read unscaled tiles, none of them kept
                self.raw = True
                self.cache.clear()
                try:
                    fx[1] = plan_factors(self, k, fx[0])
                finally:
                    self.raw = False
                    self.cache.clear()
            todo += fx[1]
        cx = cy = None
        for g, f in todo:
            if f == 1.0 or not g.intersects(box):
                continue
            if cx is None:
                cx, cy = np.meshgrid(x0 + (np.arange(a.shape[1]) + 0.5) * self.PIX, y1 - (np.arange(a.shape[0]) + 0.5) * self.PIX)
            a[contains_xy(g, cx, cy)] *= f

    def pixels(self, bounds):
        """Centres (x, y) and people of the populated pixels in a Mollweide box (`plan_people` applied)."""
        xmin, ymin, xmax, ymax = bounds
        c0 = max(int(math.floor((xmin - self.X0) / self.PIX)), 0)
        c1 = min(int(math.ceil((xmax - self.X0) / self.PIX)), self.W)
        r0 = max(int(math.floor((self.Y0 - ymax) / self.PIX)), 0)
        r1 = min(int(math.ceil((self.Y0 - ymin) / self.PIX)), self.H)
        xs, ys, ps = [], [], []
        for ty in range(r0 // self.th, (r1 - 1) // self.th + 1 if r1 > r0 else 0):
            for tx in range(c0 // self.tw, (c1 - 1) // self.tw + 1 if c1 > c0 else 0):
                a = self.tile(ty, tx)
                ra, rb = max(r0, ty * self.th), min(r1, (ty + 1) * self.th)
                ca, cb = max(c0, tx * self.tw), min(c1, (tx + 1) * self.tw)
                sub = a[ra - ty * self.th:rb - ty * self.th, ca - tx * self.tw:cb - tx * self.tw]
                rr, cc = np.nonzero(sub > 0)
                if len(rr):
                    xs.append(self.X0 + (cc + ca + 0.5) * self.PIX)
                    ys.append(self.Y0 - (rr + ra + 0.5) * self.PIX)
                    ps.append(sub[rr, cc])
        if not xs:
            return np.zeros(0), np.zeros(0), np.zeros(0, np.float32)
        return np.concatenate(xs), np.concatenate(ys), np.concatenate(ps)

    def inside(self, geom):
        x, y, p = self.pixels(geom.bounds)
        shapely.prepare(geom)
        m = contains_xy(geom, x, y)
        return x[m], y[m], p[m]


def census_isos():
    """{alpha-3: alpha-2} of the countries whose rows take an `admin_totals` config (ARCHETYPE or a zone rule's
    module, including country modules like `turkey` that wrap `admin_totals.hook`), whose plan people are those
    totals too (T-2296: Turkey's, planned on GHSL, held 0.84M in Adana's four urban ilce against the register's
    2.01M, so its zones came out over the cap and under the floor)."""
    import admin_totals
    import importlib
    mods = {k: m for k, (_, m) in ARCHETYPE.items() if m}
    mods.update({k: r["module"] for k, r in ZONE_RULES.items() if r.get("module")})
    a2 = iso2s()
    out = {}
    for k, m in sorted(mods.items()):
        c2 = a2.get(k)
        if c2 not in admin_totals.CONFIGS:
            continue
        if m == "admin_totals" or "admin_totals" in importlib.import_module(m).plan_hooks({"iso2": c2}):
            out[k] = c2
    return out


def plan_factors(pop, iso2, land=None):
    """[(Mollweide unit polygon, factor)] for an `admin_totals` config: each unit's total by the config's mode, as
    its rows' builds take it (admin_totals.unit_totals, the shares mode on this grid's people), over GHSL's people in
    the unit (the 1 km grid's, unscaled); a unit GHSL leaves empty or with no total keeps factor 1. The factors are
    worked out on the census polygons as they are, then the polygons are cut to the country's own Natural Earth land
    (`land`), so a county drawn over the border scales no neighbour's pixels (T-3764: Iran's moved 136 one-km pixels
    in Afghanistan and 141 in Azerbaijan)."""
    import admin_totals
    u = admin_totals.units(iso2)
    geoms = [polygonal(to_moll(g)) for g in u.geometry]
    for g in geoms:
        shapely.prepare(g)
    ghsl = np.array([float(pop.inside(g)[2].sum()) for g in geoms])
    want = np.asarray(admin_totals.unit_totals(iso2, lambda: ghsl), float)
    use = (ghsl > 0) & np.isfinite(want)
    f = np.where(use, np.where(use, want, 0.0) / np.where(use, ghsl, 1.0), 1.0)
    log(f"  {iso2} plan people (T-2296): {len(geoms)} units, GHSL {ghsl.sum():,.0f}, totals {want[use].sum():,.0f}; "
        f"factors {np.percentile(f, 10):.2f}-{np.percentile(f, 90):.2f} (10-90%), {int((f < 0.5).sum())} under 0.5, "
        f"{int((f > 2).sum())} over 2")
    if land is not None:
        geoms = [polygonal(overlay(g, "intersection", land)) if not land.contains(g) else g for g in geoms]
        for g in geoms:
            shapely.prepare(g)
    return list(zip(geoms, f.tolist()))


# ---------------------------------------------------------------- Natural Earth, de facto borders, packs

def europe_isos():
    meta = json.loads(fetch(*GB_META).read_text(encoding="utf-8"))
    return {r["boundaryISO"] for r in meta if r["Continent"] == "Europe"}, meta


def countries():
    df = pyogrio.read_dataframe(f"zip://{NE}", columns=["ISO_A3", "ADM0_A3"])
    out = []
    for iso, adm, g in zip(df.ISO_A3, df.ADM0_A3, df.geometry):
        code = iso if iso != "-99" else adm
        out.append((NE_FIX.get(adm, NE_FIX.get(code, code)), polygonal(to_moll(g))))
    return ne_replace(out, to_moll)


def ne_replace(rows, proj=None):
    """[(code, geometry)] of Natural Earth's countries with NE_REPLACE's outlines in place of their own (`proj` takes
    the file's lon/lat to the rows' projection) and cut out of every other country's."""
    new = {}
    for c, path in NE_REPLACE.items():
        if not path.exists():
            raise SystemExit(f"{path} missing (NE_REPLACE {c}): notes/T-4364/scripts/macau_outline.py --write makes it")
        gj = json.loads(path.read_text(encoding="utf-8"))
        g = polygonal(unite([shapely.make_valid(shape(f["geometry"])) for f in gj["features"] if f["geometry"]]))
        new[c] = polygonal(proj(g)) if proj else g
    cut = unite(list(new.values()))
    out, done = [], set()
    for c, g in rows:
        if c in new:
            if c not in done:
                out.append((c, new[c]))
                done.add(c)
        elif g.intersects(cut):
            out.append((c, polygonal(overlay(shapely.make_valid(g), "difference", cut))))
        else:
            out.append((c, g))
    return out + [(c, g) for c, g in new.items() if c not in done]


def territory_whole(iso, cs=None):
    """A country's Natural Earth land (Mollweide); NE_PART's territory, its piece of the country holding it. `cs`:
    countries(), read once by a caller asking for several."""
    cs = countries() if cs is None else cs
    if iso in NE_PART:
        box = to_moll(shapely.box(*NE_PART[iso]).segmentize(0.1))
        return polygonal(overlay(unite([g for i, g in cs if i == NE_INSIDE[iso][0]]), "intersection", box))
    return unite([g for i, g in cs if i == iso])


def territory_units(iso, whole=None):
    """[(unit id, name, Mollweide geometry)] of a territory taken whole (no geoBoundaries units): one unit, or in a
    GB_SPLIT_FAR country one for each cluster of its parts (T-3762: Bonaire, and Saba with Sint Eustatius)."""
    whole = territory_whole(iso) if whole is None else whole
    if whole.is_empty:
        return []
    parts = far_parts(whole) if iso in GB_SPLIT_FAR else [whole]
    return [(f"{iso}-ADM0" if k == 0 else f"{iso}-ADM0~{k}", iso, p) for k, p in enumerate(parts)]


_NE = []


def ne_cached():
    """Cached [countries(), STRtree] in Mollweide."""
    if not _NE:
        ne = countries()
        _NE[:] = [ne, STRtree([h for _, h in ne])]
    return _NE


def de_facto(iso, g):
    """A unit of country `iso` (Mollweide) less the land Natural Earth gives other countries, whose
    borders are the lines each side holds (T-897: geoBoundaries' Cona County runs over Arunachal
    Pradesh, India's Ladakh over Aksai Chin, China's file holds Taiwan, Hong Kong and Macau). None
    when more of it lies in other countries than in its own and under a tenth in its own: a unit of
    the other side."""
    ne, tree = ne_cached()
    sides = DE_FACTO.get(iso, {})
    other = []
    for i in tree.query(g, predicate="intersects"):
        c, h = ne[i]
        if c in sides:
            box = sides[c]
            other.append(h if box is None else overlay(h, "intersection", to_moll(shapely.box(*box).segmentize(0.1))))
    if not other:
        return g
    cut = unite(other)
    lost = overlay(g, "intersection", cut).area
    if lost <= 0:
        return g
    if lost > 0.5 * g.area:
        own = sum(overlay(g, "intersection", ne[i][1]).area for i in tree.query(g, predicate="intersects") if ne[i][0] == iso)
        if own < lost and own < 0.1 * g.area:
            return None
    return polygonal(overlay(g, "difference", cut))


_LEFT = {}


def left_out(iso, g):
    """True when a unit of `iso` (Mollweide) lies mostly on LEFT_OUT's land (T-2344)."""
    if iso not in LEFT_OUT:
        return False
    if iso not in _LEFT:
        path, share = LEFT_OUT[iso]
        gj = json.loads(path.read_text(encoding="utf-8"))
        held = unite([shapely.make_valid(to_moll(shape(f["geometry"]))) for f in gj["features"] if f["geometry"]])
        shapely.prepare(held)
        _LEFT[iso] = (held, share)
    held, share = _LEFT[iso]
    return bool(g.intersects(held)) and overlay(g, "intersection", held).area > share * g.area


def taken_by_other(iso):
    """Whether another country takes the units of `iso` it holds on the ground (DE_FACTO_TAKE)."""
    return any(iso in v for v in DE_FACTO_TAKE.values())


def taken_units(st, iso):
    """Copies, as `iso`'s, of the plan state's units of the countries DE_FACTO_TAKE names for it that de_facto
    gives to another side (T-2344)."""
    out = []
    for other in DE_FACTO_TAKE.get(iso, ()):
        for u in st["units"]:
            if u.iso == other and de_facto(other, u.geom) is None:
                t = Unit(u.id, u.name, iso, u.geom, u.parents)
                t.pop = u.pop
                out.append(t)
    return out


def iso_at(ne, tree, pts):
    """The country of each point (nearest country where a point sits just offshore)."""
    pi, ci = tree.query(pts, predicate="within")
    out = [None] * len(pts)
    for a, b in zip(pi, ci):
        out[a] = ne[b][0]
    for a in range(len(pts)):
        if out[a] is None:
            out[a] = ne[tree.nearest(pts[a])][0]
    return out


def iso2s():
    """ISO 3166 alpha-3 (as countries() codes them) to alpha-2, from Natural Earth."""
    df = pyogrio.read_dataframe(f"zip://{NE}", columns=["ISO_A3", "ADM0_A3", "ISO_A2_EH"], read_geometry=False)
    out = {}
    for iso, adm, a2 in zip(df.ISO_A3, df.ADM0_A3, df.ISO_A2_EH):
        code = iso if iso != "-99" else adm
        key = NE_FIX.get(adm, NE_FIX.get(code, code))
        if a2 != "-99" or key not in out:  # Northern Cyprus (-99) is folded into CYP
            out[key] = a2
    out.update({k: v[1] for k, v in NE_INSIDE.items()})
    return out


def packs():
    """The existing packs (every boundary in data/packs), Mollweide, with their names."""
    names = {c["id"]: c["name"] for c in json.loads(REGISTRY.read_text(encoding="utf-8"))["cities"]}
    out = {}
    for f in sorted(PACKS.glob("*.boundary.geojson")):
        pid = f.name.split(".")[0]
        gj = json.loads(f.read_text(encoding="utf-8"))
        g = polygonal(unite([polygonal(shape(ft["geometry"])) for ft in gj["features"]]))
        out[pid] = {"id": pid, "name": names.get(pid, pid), "geom": polygonal(to_moll(g)), "ll": g}
    return out


def load_fua():
    fpath = unzip(FUA[0], FUA[1], ".gpkg")
    fua = pyogrio.read_dataframe(fpath, columns=["eFUA_ID", "eFUA_name", "Cntry_ISO", "FUA_p_2015"])
    return fua, [polygonal(g) for g in fua.geometry]


def load_ucdb(ne):
    """GHSL's urban centres, their centroids by id, and each one's country."""
    src = ucdb()
    uc = pyogrio.read_dataframe(src, layer=UCDB_LAYER, columns=["ID_UC_G0", "GC_UCN_MAI_2025", "GC_POP_TOT_2025"])
    cen = pyogrio.read_dataframe(src, layer="UC_centroids")
    cen = dict(zip(cen.ID_UC_G0, cen.geometry))
    return uc, cen, iso_at(ne, STRtree([g for _, g in ne]), [cen[i] for i in uc.ID_UC_G0])


# ---------------------------------------------------------------- admin units

class Unit:
    __slots__ = ("id", "name", "iso", "geom", "parents", "pop", "px", "share", "pshare", "free")

    def __init__(self, uid, name, iso, geom, parents):
        self.id, self.name, self.iso, self.geom, self.parents = uid, name, iso, geom, parents
        self.pop, self.px, self.share, self.pshare = 0.0, None, {}, {}


def load_state(check=True):
    """Load the plan state (STATE, read at call time so a driver can point it at a scratch copy) regardless of which
    module pickled Unit; `check`: refuse a state gap-filled under another GB_CACHE than the code's (T-7282)."""
    class Here(pickle.Unpickler):
        def find_class(self, mod, name):
            return Unit if name == "Unit" else super().find_class(mod, name)
    with open(STATE, "rb") as f:
        st = Here(f).load()
    if check and st.get("gb_cache") != GB_CACHE:
        raise SystemExit(f"plan state {STATE} filled under {st.get('gb_cache')}, code is {GB_CACHE}: "
                         f"run pipeline/world_plan.py refill")
    return st


def gb_level(meta, iso, adm):
    rows = [r for r in meta if r["boundaryISO"] == iso and r["boundaryType"] == adm]
    return max(rows, key=lambda r: int(r["admUnitCount"])) if rows else None


def nearest_split(z, geoms, box=None):
    """Shape z cut among `geoms`: for each, the part of z nearer it than the others (Voronoi cells of their borders'
    points every ABSORB_STEP_M), or None; `box` (xmin, ymin, xmax, ymax): only the borders inside it count."""
    from scipy.spatial import cKDTree
    lines = [g.boundary if box is None else clip(g.boundary, *box) for g in geoms]
    pts = [shapely.get_coordinates(shapely.segmentize(ln, ABSORB_STEP_M)) for ln in lines]
    lab = np.concatenate([np.full(len(c), j) for j, c in enumerate(pts)])
    pts, first = np.unique(np.round(np.concatenate(pts)), axis=0, return_index=True)  # shared borders repeat points
    lab = lab[first]
    if len(pts) < 2:  # no Voronoi cells
        return [z if j in lab else None for j in range(len(geoms))]
    sites = shapely.multipoints(pts)
    try:
        cells = shapely.voronoi_polygons(sites, tolerance=1.0, extend_to=z.envelope)
    except shapely.errors.GEOSException:  # GEOS's snapping fails on some valid point sets (Egypt, T-5766)
        cells = shapely.voronoi_polygons(sites, tolerance=0.0, extend_to=z.envelope)
    cells = shapely.get_parts(cells)
    # a cell's every point is nearest its own point, so its centroid (cells are convex) finds it
    owner = lab[cKDTree(pts).query(shapely.get_coordinates(shapely.centroid(cells)))[1]]
    return [overlay(unite(cells[owner == j], coverage=True), "intersection", z) if (owner == j).any() else None
            for j in range(len(geoms))]


def absorb(iso, units):
    """[(unit id, name, Mollweide geometry)] with ABSORB's units of `iso` split among the others."""
    if iso not in ABSORB:
        return units
    name, km = ABSORB[iso]
    gone = {k for k, u in enumerate(units) if u[1] == name}
    if not gone:
        return units
    keep = [k for k in range(len(units)) if k not in gone]
    tree = STRtree([units[k][2] for k in keep])
    add, left = collections.defaultdict(list), 0.0
    for k in sorted(gone):
        z = units[k][2]
        near = [keep[int(i)] for i in tree.query(z, predicate="dwithin", distance=km * 1e3)]
        if not near:
            left += z.area
            continue
        got = 0.0
        for j, part in zip(near, nearest_split(z, [units[j][2] for j in near])):
            piece = polygonal(overlay(part, "intersection", units[j][2].buffer(km * 1e3))) if part is not None else None
            if piece is not None and not piece.is_empty:
                add[j].append(piece)
                got += piece.area
        left += max(z.area - got, 0.0)
    out = []
    for k in keep:
        uid, nm, g = units[k]
        out.append((uid, nm, polygonal(unite([g] + [p.buffer(1) for p in add[k]])) if add[k] else g))
    log(f"  {iso}: {len(gone)} '{name}' units split among {len(add)} others; {left / 1e6:,.0f} km2 beyond {km:.0f} km in no unit (T-2965)")
    return out


def far_parts(g, pop=None):
    """Clusters of g's parts, each part within FAR_PART_KM of another in its cluster: the most populous
    first (with `pop`, a Pop; else the one with the biggest part), as the unit id stays with it (Johor
    Bahru's Pulai holds 0.5M people, a Kelantan Pulai more land)"""
    parts = sorted(shapely.get_parts(g), key=lambda p: -p.area)
    groups = [[parts[0]]]
    for p in parts[1:]:
        k = next((k for k, gr in enumerate(groups) if any(q.distance(p) <= FAR_PART_KM * 1e3 for q in gr)), None)
        if k is None:
            groups.append([p])
        else:
            groups[k].append(p)
    out = [polygonal(unite(gr)) for gr in groups]
    if pop is not None and len(out) > 1:
        out.sort(key=lambda c: -float(pop.inside(c)[2].sum()))
    return out


def gb_units(meta, iso, adm):
    """[(shapeID, name, Mollweide geometry)] of a geoBoundaries level: each unit on its own side of
    the de facto lines (de_facto), and the country's land the file leaves out (Qingdao's and Nanshan's
    old centres in China's ADM3) split among the units beside it (fill_gaps); after them, as
    drawn, the units de_facto gives a side that takes them (DE_FACTO_TAKE), so the state holds them for
    taken_units (T-5776: Crimea's councils, which Russia's rows hold). Cached beside the file."""
    r = gb_level(meta, iso, adm)
    path = fetch(f"{iso}_{adm}.geojson", r["simplifiedGeometryGeoJSON"], "geoboundaries")
    cache = path.with_suffix(f".{GB_CACHE}{'s2' if iso in GB_SPLIT_FAR else ''}{'t' if taken_by_other(iso) else ''}.pkl")
    # a newer NE_REPLACE outline on one of its de facto sides (or its own) redraws its units' lines too (T-4364)
    stamp = max([p.stat().st_mtime for c, p in NE_REPLACE.items() if p.exists() and (c == iso or c in DE_FACTO.get(iso, {}))],
                default=0.0)
    if cache.exists() and cache.stat().st_mtime >= max(path.stat().st_mtime, stamp):
        return absorb(iso, pickle.loads(cache.read_bytes()))
    own, given = gb_read(iso, path, Pop() if iso in GB_SPLIT_FAR else None)
    # the given units lie on the other side's land, so the gaps of this side's own land are filled without them
    out = fill_gaps(iso, own) + (given if taken_by_other(iso) else [])
    tmp = cache.with_suffix(".part")
    tmp.write_bytes(pickle.dumps(out))
    os.replace(tmp, cache)
    return absorb(iso, out)


def gb_read(iso, path, pop=None, skip=()):
    """([(shapeID, name, Mollweide geometry)] on the de facto lines, [the same, as drawn, of the units de_facto
    gives another side]) of a geoBoundaries file, with GB_SPLIT_FAR's far parts apart (`pop`: a Pop, for those);
    features whose shapeID is in `skip` left out unread (not in GB_SPLIT_FAR's files)."""
    gj = json.loads(path.read_text(encoding="utf-8"))
    own, given = [], []
    for f in gj["features"]:
        if f["geometry"] is None or (iso not in GB_SPLIT_FAR and f["properties"].get("shapeID") in skip):
            continue
        g = polygonal(to_moll(shape(f["geometry"])))
        if g.is_empty or g.bounds[2] - g.bounds[0] > 2.0e7:  # wrapped across the antimeridian; far from any metro
            continue
        cut = de_facto(iso, g)
        if cut is not None and cut.is_empty:
            continue
        to, g = (given, g) if cut is None else (own, cut)
        uid = f["properties"].get("shapeID") or f"{iso}-{path.stem.split('_')[-1]}-{len(own) + len(given)}"
        for k, piece in enumerate(far_parts(g, pop) if iso in GB_SPLIT_FAR else [g]):
            to.append((uid if k == 0 else f"{uid}~{k}", f["properties"].get("shapeName") or "", piece))
    return own, given


def gb_file_units(iso, adm, pop=None, skip=(), url=None):
    """[(shapeID, name, Mollweide geometry)] of a geoBoundaries file as fetched (from `url` when not on disk), on
    the de facto lines and with GB_SPLIT_FAR's far parts apart, without gb_units' gap fill (over an hour on
    Canada's ADM3, T-1239) or its cache; features whose shapeID is in `skip` left out unread (not in GB_SPLIT_FAR's
    files)."""
    path = fetch(f"{iso}_{adm}.geojson", url, "geoboundaries") if url else RAW / "geoboundaries" / f"{iso}_{adm}.geojson"
    if iso in GB_SPLIT_FAR and pop is None:
        pop = Pop()
    return gb_read(iso, path, pop, skip)[0]


def drawn_units(iso, src):
    """{unit id: (name, lon/lat geometry)} of a country's plan units (`src`: its `unit_sources` entry) as the source file
    draws them, read in seconds: no de facto lines or gap fill, no plan state. A level's missing file is left out."""
    if src["kind"] == "Natural Earth admin 0":
        return {uid: (name, to_ll(g)) for uid, name, g in territory_units(iso)}
    if src["kind"] == "Census counties":
        df = pyogrio.read_dataframe(f"zip://{COUNTIES}")
        return {r.GEOID: (r.NAMELSAD, r.geometry) for r in df.itertuples() if COUNTY_ISO.get(r.STATEFP, "USA") == iso}
    if src["kind"] in ("NUTS3", "ITL3"):
        uid, name = ("NUTS_ID", "NAME_LATN") if src["kind"] == "NUTS3" else ("ITL325CD", "ITL325NM")
        gj = json.loads((ROOT / src["file"]).read_text(encoding="utf-8"))
        return {f["properties"][uid]: (f["properties"][name], shape(f["geometry"])) for f in gj["features"]}
    out = {}
    pop = Pop() if iso in GB_SPLIT_FAR else None
    for level in sorted(set(src["urls"]) | {src["level"]}):  # Malaysia's Sabah is ADM2 under an ADM3 plan
        path = RAW / "geoboundaries" / f"{iso}_{level}.geojson"
        if not path.exists():
            continue
        for f in json.loads(path.read_text(encoding="utf-8"))["features"]:
            if f["geometry"] is None:
                continue
            uid, g = f["properties"]["shapeID"], shape(f["geometry"])
            for k, part in enumerate([g] if pop is None else [to_ll(q) for q in far_parts(to_moll(g), pop)]):
                out[uid if k == 0 else f"{uid}~{k}"] = (f["properties"].get("shapeName") or "", part)
    return out


def state_lost(st, iso, have, pop=None):
    """[(unit id, name, Mollweide geometry)] of `iso`'s units at the plan state's level that state.pkl lacks
    and country_units takes today: the state predates T-2695, which takes a unit of the chosen level that the
    units taken leave half of (its representative point outside every simplified first-level unit: Buenos
    Aires's comunas, Egypt's North Coast and Port Suez, T-3660). `have`: the state's units as (id, name,
    geometry), before ABSORB, by id and position, never by name (Egypt's file has two North Coasts). A unit
    mostly on another country's land and under a tenth on its own is left out, as de_facto's test (Venezuela's
    Zona en Reclamacion, which Guyana holds)."""
    src = st["sources"].get(iso)
    if not src or src.get("kind") != "geoBoundaries":
        return []
    ids = {u[0] for u in have}
    tree = STRtree([g for _, _, g in have]) if have else None
    ne, netree = ne_cached()
    out = []
    for uid, name, g in gb_file_units(iso, src["level"], pop, skip=ids, url=src.get("urls", {}).get(src["level"])):
        if uid in ids:
            continue
        near = tree.query(g, predicate="intersects") if tree is not None else []
        if len(near) and overlay(g, "difference", unite([have[i][2] for i in near])).area < 0.5 * g.area:
            continue
        on = [(ne[i][0], overlay(g, "intersection", ne[i][1]).area) for i in netree.query(g, predicate="intersects")]
        own = sum(a for c, a in on if c == iso)
        if sum(a for c, a in on if c != iso) > 0.5 * g.area and own < 0.1 * g.area:
            continue
        out.append((uid, name, g))
    if out:
        log(f"  {iso}: {len(out)} units the plan state lacks taken from the file (T-2695, T-3660): "
            f"{', '.join(n or u for u, n, _ in out[:8])}{' ...' if len(out) > 8 else ''}")
    return out


@lru_cache(maxsize=4)
def state_units(iso):
    """[(unit id, name, Mollweide geometry)] of the plan state's units of a country (state.pkl, on the
    de facto lines): the units a `plan_units` rule zones on (T-1191), so its rows build on them too."""
    return units_of_state(load_state(), iso)


def units_of_state(st, iso, lost=True):
    """state_units of plan state `st`; `lost` False: without state_lost's units from the file."""
    out = []
    for u in st["units"]:
        if u.iso == iso:
            g = de_facto(iso, u.geom)
            if g is not None and not g.is_empty:
                out.append((u.id, u.name, g))
    # the lost units after ABSORB: another unit in its list moves its Voronoi ties (STRtree order), and so the
    # shipped units' desert pieces (22 km2 between Kharga and Paris, T-3660)
    out = absorb(iso, out) + (state_lost(st, iso, out) if lost else []) + [
        (u.id, u.name, u.geom) for u in taken_units(st, iso)]
    return corridor_units(iso, out)[0]


def unresolved(st, isos=None):
    """{iso: [unit ids]} the plan's rows hold of a `plan_units` country (its rows build on state_units) that plan state
    `st` itself does not give, state_lost's rescue from the file not counted, as a fresh state is the one it stands in
    for (T-5776: a rebuilt state lost Crimea's councils and 28 first-level units shipped rows hold); `isos`: only those
    countries. Other countries' rows build on their files read afresh (osm_units.gb_source), not on the state."""
    held = collections.defaultdict(set)
    if not OUT.exists():
        return {}
    for r in json.loads(OUT.read_text(encoding="utf-8"))["metros"]:
        for iso, ids in (r.get("units") or {}).items():
            if ZONE_RULES.get(iso, {}).get("plan_units") and (isos is None or iso in isos):
                held[iso] |= set(ids)
    out = {}
    for iso in sorted(held):
        lack = held[iso] - {uid for uid, _, _ in units_of_state(st, iso, lost=False)}
        if lack:
            out[iso] = sorted(lack)
    return out


def corridor_units(iso, units):
    """([(id, name, geom)], corridor unit ids): the country's units with CORRIDORS' listed units cut along its strip
    (T-3287), the same in the plan and in the builds (osm_units reads state_units)."""
    c = CORRIDORS.get(iso)
    if not c or not c["units"]:
        return units, set()
    import gap_fill
    strip = gap_fill.corridor_strip(c["routes"], c["km"], FWD)
    return gap_fill.corridor_split(units, set(c["units"]), strip)


def fill_gaps(iso, units):
    """Units with the pieces of their country's land (Natural Earth) that no unit covers, from
    GAP_MIN_KM2, each split among the units within 100 m of it, every part to its nearest unit (T-6853: a coastal
    sliver runs past many units, and Lebanon's whole coast went to Tyre)."""
    ne = ne_cached()[0]
    own = [h for c, h in ne if c == iso]
    if not own or not units:
        return units
    gaps = polygonal(overlay(unite(own), "difference", unite([g for _, _, g in units])))
    pieces = [p for p in shapely.get_parts(gaps) if p.area >= GAP_MIN_KM2 * 1e6]
    if not pieces:
        return units
    tree = STRtree([g for _, _, g in units])
    add = collections.defaultdict(list)
    n = 0
    for p in pieces:
        # in file order: the first of two units wins their shared border points, so STRtree's order would move ties
        near = sorted(int(k) for k in tree.query(p, predicate="dwithin", distance=100.0))
        if not near:
            continue
        n += 1
        # only borders near the piece count: Nunavut borders 1,283 pieces (T-5756)
        box = tuple(np.array(p.bounds) + [-1e3, -1e3, 1e3, 1e3])
        parts = [p] if len(near) == 1 else nearest_split(p, [units[k][2] for k in near], box)
        took = []
        for k, part in zip(near, parts):
            part = polygonal(part) if part is not None else None
            if part is not None and not part.is_empty:
                add[k].append(part)
                took.append(units[k][1])
        if p.area >= 500e6:
            log(f"  {iso}: {p.area / 1e6:,.0f} km2 no unit covers, added to {', '.join(took)}")
    log(f"  {iso}: {n} pieces of land no unit covers ({sum(p.area for v in add.values() for p in v) / 1e6:,.0f} km2) "
        f"added to {len(add)} units")
    out = list(units)
    for k, ps in add.items():
        uid, name, g = out[k]
        out[k] = (uid, name, polygonal(unite([g] + [p.buffer(1) for p in ps])))
    return out


MOVED_KM2 = 0.05  # a refilled unit closer than this to its stored shape differs by glue buffers and rounding only
_POP = []


def _utf8_output():
    """A pool worker's stdout and stderr as utf-8: a spawned worker doesn't inherit its parent's reconfigure, and a
    redirected log is cp1252 on Windows, which unit names in log lines break."""
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    sys.stderr.reconfigure(encoding="utf-8")


def _refill_country(task):
    """(iso, {unit id: (WKB, people, pixels or None)} of the units whose shape moved, log line): one country's refill."""
    iso, src, stored, need, near_px = task
    t0 = datetime.now()
    if not _POP:
        _POP.append(Pop())
    pop = _POP[0]
    pop.cache.clear()
    drawn = {}
    for adm, url in src["urls"].items():
        drawn.update((uid, g) for uid, _, g in gb_file_units(iso, adm, pop, url=url))
    old = {uid: shapely.from_wkb(g) for uid, _, g in stored}
    # a unit the file gives another side or never drew (a hand unit) stays as stored and out of the fill, as
    # country_units leaves given units out of it; the rest cut back to their outlines, keeping the state's own cuts
    cut = []
    for uid, name, _ in stored:
        if uid in drawn and old[uid] is not None and not old[uid].is_empty:
            c = polygonal(overlay(old[uid], "intersection", drawn[uid]))
            if not c.is_empty:
                cut.append((uid, name, c))
    # the file's units the state lacks are land, not gap: after the state's own, which so win shared border points
    lost = state_lost({"sources": {iso: src}}, iso, cut, pop)
    new = {uid: g for uid, _, g in absorb(iso, fill_gaps(iso, cut + lost))}
    tree = STRtree([shapely.from_wkb(g) for g in need]) if need else None
    out, moved, big, people = {}, 0.0, 0, 0.0
    for uid, _, _ in cut:
        g, was = new.get(uid), old[uid]
        if g is None:  # ABSORB's own name: absorbed, as gb_units would
            continue
        gone = overlay(was, "difference", g.buffer(5))
        got = overlay(g, "difference", was.buffer(5))
        km2 = (gone.area + got.area) / 1e6
        if km2 < MOVED_KM2:
            continue
        x, y, p = pop.inside(g)
        px = (x, y, p) if uid in near_px or (tree is not None and len(tree.query(g, predicate="intersects"))) else None
        out[uid] = (shapely.to_wkb(g), float(p.sum()), px)
        moved += km2
        big += km2 >= 5
        people += float(pop.inside(gone)[2].sum()) if not gone.is_empty else 0.0
    secs = (datetime.now() - t0).total_seconds()
    return iso, out, (f"  {iso}: {len(stored)} units, {len(out)} moved ({big} by 5+ km2, {moved:,.0f} km2), "
                      f"{people:,.0f} people off their unit, {secs:.0f} s")


def refill_state(st, jobs=1):
    """Plan state `st`'s geoBoundaries units gap-filled again by today's fill_gaps (ABSORB after it, as gb_units), each
    stored unit first cut back to its drawn outline, as a fresh state would hold them (T-7282: the 12-08 state gave
    Canada's 49th-parallel strip whole to Cardston County and Lake Ontario to Prince Edward County). The units whose
    shape moved get their people and pixels again; returns them, for world_plan to redo their shares. Stamps
    `st["gb_cache"]`, which load_state checks."""
    from multiprocessing import Pool, TimeoutError
    by = collections.defaultdict(list)
    for u in st["units"]:
        by[u.iso].append(u)
    ptree = STRtree([q["geom"] for q in st["packs"].values()])
    pgeoms = [q["geom"] for q in st["packs"].values()]
    tasks = []
    for iso, src in st["sources"].items():
        if src.get("kind") != "geoBoundaries" or not by[iso]:
            continue
        us = by[iso]
        if len({u.id for u in us}) < len(us):  # the fill's results are matched back by id
            raise SystemExit(f"refill: {iso}'s plan state units repeat an id")
        box = shapely.box(*shapely.total_bounds([u.geom for u in us]))
        # build()'s `need`: a unit touching a metro area or pack of its country keeps its pixels
        need = [shapely.to_wkb(m["area"]) for m in st["ms"] if iso in m["countries"]]
        need += [shapely.to_wkb(pgeoms[i]) for i in ptree.query(box, predicate="intersects")]
        tasks.append((iso, src, [(u.id, u.name, shapely.to_wkb(u.geom)) for u in us], need,
                      {u.id for u in us if u.px is not None}))
    tasks.sort(key=lambda t: -len(t[2]))  # the big countries first, so no worker is left with one at the end
    log(f"refill: {len(tasks)} geoBoundaries countries, {sum(len(t[2]) for t in tasks):,} units, {jobs} jobs")
    t0 = datetime.now()
    changed = []
    with Pool(jobs, initializer=_utf8_output) as pool:
        it, n = pool.imap_unordered(_refill_country, tasks), 0
        while n < len(tasks):
            try:
                iso, out, line = it.next(timeout=60)
            except TimeoutError:
                log(f"  refill: {n}/{len(tasks)} countries, {(datetime.now() - t0).total_seconds() / 60:.0f} min")
                continue
            n += 1
            for u in by[iso]:
                if u.id in out:
                    g, u.pop, u.px = out[u.id]
                    u.geom = shapely.from_wkb(g)
                    changed.append(u)
            log(f"{line} ({n}/{len(tasks)}, {(datetime.now() - t0).total_seconds() / 60:.0f} min)")
    st["gb_cache"] = GB_CACHE
    return changed


def assign_pixels(units, x, y, p):
    """Each pixel to the unit holding its centre (-1 for none); x sorted ascending."""
    lab = np.full(len(x), -1, np.int32)
    for k, (_, _, g) in enumerate(units):
        b = g.bounds
        a, z = np.searchsorted(x, b[0]), np.searchsorted(x, b[2], side="right")
        if a == z:
            continue
        sel = np.arange(a, z)
        sel = sel[(y[a:z] >= b[1]) & (y[a:z] <= b[3])]
        if len(sel):
            shapely.prepare(g)
            sel = sel[contains_xy(g, x[sel], y[sel])]
            lab[sel] = k
    return lab


def census_units(iso, pop):
    """The US's or Puerto Rico's Census 2020 counties (COUNTIES), each with its people and pixels,
    read part by part (Aleutians West crosses the 180th meridian)."""
    df = pyogrio.read_dataframe(f"zip://{COUNTIES}").sort_values("GEOID")  # by state: Pop's tile cache holds
    units = []
    for r in df.itertuples():
        if COUNTY_ISO.get(r.STATEFP, "USA") != iso:
            continue
        g = polygonal(to_moll(r.geometry))
        u = Unit(r.GEOID, f"{r.NAMELSAD}, {r.STUSPS}", iso, g, [(r.STATEFP, r.STATE_NAME)])
        px = [pop.inside(part) for part in shapely.get_parts(g)]
        u.px = tuple(np.concatenate([q[k] for q in px]) for k in range(3))
        u.pop = float(u.px[2].sum())
        units.append(u)
    src = {"kind": "Census counties", "file": "data/raw/cb_2020_us_county_500k.zip",
           "release": "US Census Bureau cartographic boundary file 2020, 1:500,000", "licence": "public domain",
           "level": "county", "count": len(units)}
    log(f"  {iso}: {len(units)} counties, {sum(u.pop for u in units) / 1e6:.1f}M people (GHSL)")
    return units, src


def country_units(iso, meta, nuts, pop, need, whole=None):
    """The units a country lends to metros, at its unit level, with people and (for those touching
    `need`) their pixels. Returns (units, source description)."""
    if iso in COUNTY_ISO.values() or iso == "USA":
        return census_units(iso, pop)
    if iso == "GBR":
        gj = json.loads(ITL3.read_text(encoding="utf-8"))
        raw = [(f["properties"]["ITL325CD"], f["properties"]["ITL325NM"],
                polygonal(to_moll(shape(f["geometry"])))) for f in gj["features"]]
        src = {"kind": "ITL3", "file": "data/raw/tier0/itl3_jan2025_uk_bgc.geojson", "release": "ONS ITL3 January 2025"}
        parents = [[(u[0][:3], ""), (u[0][:4], "")] for u in raw]
        levels = {"ITL3": raw}
        chosen = "ITL3"
    elif iso in nuts:
        raw = nuts[iso]
        src = {"kind": "NUTS3", "file": f"data/raw/worldplan/{NUTS[0]}", "release": "Eurostat GISCO NUTS 2024, 1:3M"}
        parents = [[(u[0][:3], ""), (u[0][:4], "")] for u in raw]
        levels = {"NUTS3": raw}
        chosen = "NUTS3"
    else:
        adms = [a for a in ("ADM1", "ADM2", "ADM3", "ADM4") if gb_level(meta, iso, a)
                and int(gb_level(meta, iso, a)["admUnitCount"]) <= 30000]
        if adms:
            levels = {a: gb_units(meta, iso, a) for a in adms}
            chosen = None
        elif whole is not None and not whole.is_empty:  # no geoBoundaries (Hong Kong, Macau): the territory whole
            raw = territory_units(iso, whole)
            parents = [[] for _ in raw]
            levels = {"ADM0": raw}
            chosen = "ADM0"
            src = {"kind": "Natural Earth admin 0", "file": "data/raw/world_field/ne_10m_admin_0_countries.zip"}
        else:
            return [], None
    allg = [g for lv in levels.values() for _, _, g in lv]
    bx = np.array([g.bounds for g in allg])
    x, y, p = pop.pixels((bx[:, 0].min(), bx[:, 1].min(), bx[:, 2].max(), bx[:, 3].max()))
    o = np.argsort(x, kind="stable")
    x, y, p = x[o], y[o], p[o]
    labs, sums = {}, {}
    for a, lv in levels.items():
        labs[a] = assign_pixels(lv, x, y, p)
        sums[a] = np.bincount(labs[a][labs[a] >= 0], weights=p[labs[a] >= 0], minlength=len(lv))
    if chosen is None:
        # the finest level whose median person lives in a unit of MEDIAN_UNIT or more, among levels
        # covering at least half the people the best-covering level does
        best = max(s.sum() for s in sums.values())
        chosen = adms[0]
        for a in adms[1:]:
            s = sums[a]
            if s.sum() < 0.5 * best or len(s) < 2:
                continue
            per = s[labs[a][labs[a] >= 0]]  # each pixel's unit people, weighted by the pixel's people
            w = p[labs[a] >= 0]
            o2 = np.argsort(per)
            med = per[o2][np.searchsorted(np.cumsum(w[o2]), 0.5 * w.sum())]
            if med >= MEDIAN_UNIT:
                chosen = a
        coarse = [a for a in adms if a < chosen]

        def reps_in(lv, g):
            r = np.array([u[2].representative_point().coords[0] for u in lv])
            shapely.prepare(g)
            return [lv[k] for k in np.nonzero(contains_xy(g, r[:, 0], r[:, 1]))[0]]

        def take(lvs, dec):
            """(units, their levels) of `lvs` ({level: units}): each first-level unit's own at its level in `dec`
            ({first-level id: level}, the chosen level where absent), then T-2695's."""
            out, at = [], []
            for top in lvs["ADM1"]:
                a = dec.get(top[0], chosen)
                got = [top] if a == "ADM1" else reps_in(lvs[a], top[2])
                out += got
                at += [a] * len(got)
            # T-2695: a unit whose representative point lies in no first-level unit (a coastal unit against a
            # simplified first-level coast) was in no unit: Avellaneda, Ushuaia and 11 of Buenos Aires's comunas,
            # Brazil's Guaruja. Each unit of the chosen level that the units taken leave half of is taken too
            ids, tree = {u[0] for u in out}, STRtree([u[2] for u in out])
            for u in lvs[chosen]:
                if u[0] in ids:
                    continue
                near = tree.query(u[2], predicate="intersects")
                if not len(near) or overlay(u[2], "difference", unite([out[i][2] for i in near])).area >= 0.5 * u[2].area:
                    out.append(u)
                    at.append(chosen)
            return out, at
        # where the chosen level misses part of a first-level unit (Moscow has no ADM2 in
        # geoBoundaries), that unit takes the finest level covering 90% of its people
        raw, own, filled = [], [], 0
        if coarse and coarse[0] == "ADM1":
            # T-5776: decided on the units as each file draws them: the land fill_gaps glues on would pass a level that
            # leaves a first-level unit out (Uruguay's departments glued onto Tambores, Moscow city onto Naro-Fominsky)
            # and stay glued to a neighbour of a unit taken whole
            drawn, given = {}, set()
            for a in [a for a in adms if a <= chosen]:
                mine, gv = gb_read(iso, RAW / "geoboundaries" / f"{iso}_{a}.geojson", pop)
                gv = gv if taken_by_other(iso) else []
                given |= {u[0] for u in gv}
                drawn[a] = mine + gv
            dlab = {a: assign_pixels(lv, x, y, p) for a, lv in drawn.items()}
            l1 = dlab["ADM1"]
            tot1 = np.bincount(l1[l1 >= 0], weights=p[l1 >= 0], minlength=len(drawn["ADM1"]))
            dec = {}
            for k, top in enumerate(drawn["ADM1"]):
                dec[top[0]] = next(a for a in [chosen] + coarse[::-1]
                                   if a == "ADM1" or p[(l1 == k) & (dlab[a] >= 0)].sum() >= 0.9 * tot1[k])
            if all(a == chosen for a in dec.values()):  # the cached glued units, as they are
                raw, own = take(levels, dec)
            else:  # the units taken glued once, together, so no glue lies under a unit taken whole
                raw, own = take(drawn, dec)
                # where two files draw the same land, the finer file's unit holds it (Saudi Arabia's ADM2 file draws
                # 39,666 km2 of the Eastern Region's desert in Najran's Sharurah)
                tree = STRtree([u[2] for u in raw])
                for k, (uid, nm, g) in enumerate(raw):
                    over = [raw[j][2] for j in tree.query(g, predicate="intersects") if own[j] > own[k]]
                    if over:
                        raw[k] = (uid, nm, polygonal(overlay(g, "difference", unite(over))))
                own = [a for a, u in zip(own, raw) if not u[2].is_empty]
                raw = [u for u in raw if not u[2].is_empty]
                mine = [k for k, u in enumerate(raw) if u[0] not in given]
                for k, u in zip(mine, fill_gaps(iso, [raw[k] for k in mine])):
                    raw[k] = u
                # ABSORB after the gap fill, as gb_units: its desert beyond reach stays in no unit (T-2965)
                at = {u[0]: a for u, a in zip(raw, own)}
                raw = absorb(iso, raw)
                own = [at[u[0]] for u in raw]
                filled = sum(a != chosen for a in own)
        else:
            raw, own = list(levels[chosen]), [chosen] * len(levels[chosen])
        # parents: the coarser levels' units holding each unit's representative point
        parents = [[] for _ in raw]
        reps = np.array([g.representative_point().coords[0] for _, _, g in raw])
        for a in coarse:
            lv = levels[a]
            got = {}
            for c, (_, _, g) in enumerate(lv):
                shapely.prepare(g)
                for k in np.nonzero(contains_xy(g, reps[:, 0], reps[:, 1]))[0]:
                    got[int(k)] = c
            for k in range(len(raw)):
                c = got.get(k)
                if own[k] <= a:
                    parents[k].append((raw[k][0], raw[k][1]))
                else:
                    parents[k].append((lv[c][0], lv[c][1]) if c is not None else (f"none-{a}", ""))
        labs[chosen] = assign_pixels(raw, x, y, p)
        sums[chosen] = np.bincount(labs[chosen][labs[chosen] >= 0], weights=p[labs[chosen] >= 0], minlength=len(raw))
        r = gb_level(meta, iso, chosen)
        src = {"kind": "geoBoundaries", "level": chosen,
               "urls": {a: gb_level(meta, iso, a)["simplifiedGeometryGeoJSON"] for a in sorted(set(own))},
               "release": f"gbOpen, built {r['buildDate']}", "licence": r["boundaryLicense"]}
        if filled:
            src["coarser_where_missing"] = filled
    lab, s = labs[chosen], sums[chosen]
    units = []
    tree = STRtree([g for _, _, g in raw])
    near = set(int(i) for i in tree.query(need, predicate="intersects")) if not need.is_empty else set()
    for k, (uid, name, g) in enumerate(raw):
        u = Unit(uid, name, iso, g, parents[k])
        u.pop = float(s[k])
        if k in near:
            m = lab == k
            u.px = (x[m], y[m], p[m])
        units.append(u)
    src["level"] = chosen
    src["count"] = len(raw)
    return units, src


def load_nuts(europe):
    gj = json.loads(fetch(*NUTS).read_text(encoding="utf-8"))
    out = collections.defaultdict(list)
    for f in gj["features"]:
        pr = f["properties"]
        iso = {"XK": "XKX"}.get(pr["ISO3_CODE"], pr["ISO3_CODE"])  # GISCO gives Kosovo no ISO3
        if iso in europe and iso != "GBR":
            out[iso].append((pr["NUTS_ID"], pr["NAME_LATN"], polygonal(to_moll(shape(f["geometry"])))))
    for iso, us in out.items():
        geo = {uid: g for uid, _, g in us}
        for a, b in NUTS_STRAY.items():
            if a in geo and b in geo:
                parts = sorted(shapely.get_parts(geo[a]), key=lambda p: -p.area)
                far = [p for p in parts[1:] if p.distance(parts[0]) > NUTS_STRAY_KM * 1e3]
                if far:
                    geo[a] = polygonal(unite([p for p in parts if not any(p is q for q in far)]))
                    geo[b] = polygonal(unite([geo[b]] + far))
        out[iso] = [(uid, name, geo[uid]) for uid, name, _ in us]
    return dict(out)


# ---------------------------------------------------------------- contiguity

class Land:
    """All the land a piece's line may run over: [(key, geometry)] with a tree."""
    def __init__(self, pairs):
        self.keys = [k for k, _ in pairs]
        self.geoms = [g for _, g in pairs]
        self.tree = STRtree(self.geoms) if pairs else None


def land_pieces(nodes, others, reach_m=None):
    """[[node ids]] of `nodes` ({id: geometry}, metres), biggest piece first (most nodes, ties by area), the nodes joined as
    described above; `others`: a Land of all other land, a node's own key skipped."""
    ids = list(nodes)
    if len(ids) < 2:
        return [ids]
    reach_m = ARCHIPELAGO_KM * 1000 if reach_m is None else reach_m
    geoms = [nodes[i] for i in ids]
    root = list(range(len(ids)))

    def find(a):
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        return a
    mine = set(ids)
    own_tree = STRtree(geoms)
    for a, b in zip(*own_tree.query(geoms, predicate="dwithin", distance=reach_m * stretch(geoms))):
        a, b = int(a), int(b)
        if a >= b or find(a) == find(b):
            continue
        d, gap = geoms[a].distance(geoms[b]), ground_gap(geoms[a], geoms[b])
        if gap > reach_m:
            continue
        if gap > TOUCH_M and others is not None and others.tree is not None:
            from shapely.ops import nearest_points
            line = shapely.LineString(nearest_points(geoms[a], geoms[b]))
            # lengths of the line's union with the land, so units that overlap (a city drawn inside its district) count once
            over = unite([overlay(line, "intersection", others.geoms[int(k)]) for k in others.tree.query(line, predicate="intersects")
                                      if others.keys[int(k)] not in mine] or [shapely.LineString()]).length
            # the share is of the line's stretch off the nodes' own land: a line to a far node of the same piece runs
            # mostly over that piece, which hid a unit ringed by another row's land (T-5059: Tigaon, Shamirpet)
            own = unite([overlay(line, "intersection", geoms[int(k)]) for k in own_tree.query(line, predicate="intersects")]).length
            if over > 0 and over >= LAND_CROSS * max(d - own, 0.0):
                continue
        root[find(a)] = find(b)
    by = collections.defaultdict(list)
    for k, i in enumerate(ids):
        by[find(k)].append(i)
    return sorted(by.values(), key=lambda m: (-len(m), -sum(nodes[i].area for i in m)))


def bridge_metro(key, mine, free, others):
    """T-3012: the units `mine` of a metro in more than one piece, closed by the free units touching two pieces that have
    BRIDGE_SHARE of their people in its area (biggest share first); the pieces still apart then are not the metro's:
    (units to add, units to give back)."""
    add = []
    while True:
        nodes = {u.id: u.geom for u in mine + add}
        pcs = land_pieces(nodes, others)
        if len(pcs) < 2:
            return add, []
        sets = [unite([nodes[i] for i in pc]) for pc in pcs]
        cand = []
        for u in free:
            sh = u.share.get(key, 0.0)
            if sh >= BRIDGE_SHARE and u.id not in nodes and sum(u.geom.distance(g) <= TOUCH_M for g in sets) >= 2:
                cand.append((sh, u))
        if not cand:
            break
        add.append(max(cand, key=lambda t: t[0])[1])
    # no bridge: the piece with the most people stays
    pop = {u.id: u.pop for u in mine + add}
    pcs.sort(key=lambda pc: -sum(pop[i] for i in pc))
    drop = {i for pc in pcs[1:] for i in pc}
    return [u for u in add if u.id not in drop], [u for u in mine if u.id in drop]


# ---------------------------------------------------------------- ids, timezones, Geofabrik, row helpers

def retired_ids():
    """Ids saves may still name though no row, pack or registry entry has them now (T-3764: Afghanistan's zones took
    Mariveles' `mri` an hour after a redraw retired it, and eight ids zone-successors.json maps on): the committed
    registry's, and zone-successors.json's keys and successors (a successor may be a plan row not yet gated; were that
    row dropped, a new row taking its id would inherit the old zones' saves). A new row never takes one."""
    out = set()
    try:
        head = subprocess.run(["git", "show", "HEAD:trainworld/app/src/game/registry.json"], cwd=checkout.MAPS,
                              capture_output=True, text=True, encoding="utf-8", check=True,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        out |= {c["id"] for c in json.loads(head)["cities"]}
    except (subprocess.CalledProcessError, OSError, ValueError, KeyError) as x:
        log(f"  the committed registry could not be read ({type(x).__name__}); its ids are not kept from new rows")
    succ = REGISTRY.parent / "zone-successors.json"
    if succ.exists():
        table = json.loads(succ.read_text(encoding="utf-8"))
        out |= set(table) | {v for v in table.values() if v}
    return out


def make_id(name, used):
    s = "".join(c for c in ascii_name(name).lower() if c.isalpha()) or "xxx"
    s = s + "xxx"
    cands = [s[:3]]
    cands += [s[0] + s[1] + c for c in s[3:]]
    cands += [s[0] + b + c for i, b in enumerate(s[1:]) for c in s[i + 2:]]
    cands += [s[0] + b + c for b in "abcdefghijklmnopqrstuvwxyz" for c in "abcdefghijklmnopqrstuvwxyz"]
    for c in cands:
        if c not in used and c not in ("con", "prn", "aux", "nul"):  # Windows device names (T-788: Cornwall)
            used.add(c)
            return c
    raise RuntimeError(name)


def std_offset(tz):
    from zoneinfo import ZoneInfo
    z = ZoneInfo(tz)
    offs = [datetime(2025, mth, 15, 12, tzinfo=z).utcoffset().total_seconds() / 3600 for mth in (1, 7)]
    return math.floor(min(offs))


def geofabrik():
    import geofabrik as gf
    gj = json.loads(fetch(*GEOFABRIK).read_text(encoding="utf-8"))
    ex = {}
    for f in gj["features"]:
        pr = f["properties"]
        url = pr["urls"]["pbf"]
        path = gf.extract_id(url)
        g = polygonal(shape(f["geometry"]))
        ex[pr["id"]] = {"id": pr["id"], "parent": pr.get("parent"), "path": path, "geom": g,
                        "multi": len(pr.get("iso3166-1:alpha2", [])) > 1}
    kids = collections.defaultdict(list)
    for e in ex.values():
        kids[e["parent"]].append(e["id"])
    for e in ex.values():
        shapely.prepare(e["geom"])
    return ex, kids


_GROUPS = {}  # Geofabrik id: whether it holds another extract of its parent (extracts)

# An extract named for a pack whose land in it is all in a smaller one (qie's corner of Vietnam: asia/sea is 3.7 GB
# and its read passes the 30-minute step limit). The coverage rule ties the two on the same share and picks the group.
SUBSTITUTE = {"asia/sea": "asia/vietnam"}


def extracts(outline, ex, kids, tol=0.005):
    """The smallest Geofabrik extracts covering the outline (lon/lat): descend from the continents
    while a node's children (single-country ones first) cover its part, a set of children that
    group no other child against a single one covering it (states against us-midwest), then drop
    any extract that lies inside another chosen one."""
    ref = outline.area

    def covers(ids, part):
        return overlay(part, "difference", unite([ex[c]["geom"] for c in ids])).area <= tol * ref

    def grouping(c):
        if c not in _GROUPS:
            g = ex[c]["geom"]
            _GROUPS[c] = any(d != c and g.contains(ex[d]["geom"].representative_point())
                             and overlay(ex[d]["geom"], "difference", g).area <= 0.01 * ex[d]["geom"].area
                             for d in kids.get(ex[c]["parent"], []))
        return _GROUPS[c]

    def greedy(pool, part):  # largest share of the part first
        pool = sorted(pool, key=lambda c: -overlay(ex[c]["geom"], "intersection", part).area)
        use = []
        for c in pool:
            use.append(c)
            if covers(use, part):
                break
        out = []
        for c in use:
            out += rec(c, overlay(part, "intersection", ex[c]["geom"]))
        return out

    def rec(node, part):
        cs = [c for c in kids.get(node, []) if ex[c]["geom"].intersects(part)
              and overlay(ex[c]["geom"], "intersection", part).area > 1e-3 * ref]
        whole = [rec(c, part) for c in cs if covers([c], part)]
        # siblings that group no other sibling (T-1015: US states, beside the us-midwest group)
        leaves = [c for c in cs if not ex[c]["multi"] and not grouping(c)]
        if whole and len(leaves) > 1 and covers(leaves, part):
            whole.append(greedy(leaves, part))
        if whole:
            return min(whole, key=lambda r: sum(ex[c]["geom"].area for c in r))
        for pool in ([c for c in cs if not ex[c]["multi"]], cs):
            if pool and covers(pool, part):
                return greedy(pool, part)
        return [node] if node is not None else cs
    got = sorted(set(rec(None, outline)) - {None})
    keep = [a for a in got if not any(b != a and overlay(ex[a]["geom"], "difference", ex[b]["geom"]).area <= 0.01 * ex[a]["geom"].area
                                      for b in got)]
    # one smaller extract elsewhere in the tree covering it all (T-1015: Puerto Rico lies in
    # central-america's polygon, not north-america's, but has an extract of its own there)
    area = sum(ex[a]["geom"].area for a in keep)
    b = outline.bounds
    one = [c for c, e in ex.items() if e["geom"].area < area and not e["multi"]
           and e["geom"].bounds[0] <= b[0] and e["geom"].bounds[1] <= b[1] and e["geom"].bounds[2] >= b[2]
           and e["geom"].bounds[3] >= b[3] and covers([c], outline)]
    if one:
        keep = [min(one, key=lambda c: ex[c]["geom"].area)]
    return list(dict.fromkeys(SUBSTITUTE.get(ex[a]["path"], ex[a]["path"]) for a in keep))


def held_row(r):
    """A row Anita holds (Russia, Belarus, Ukraine): it keeps its id, order and status through any replan (T-774)."""
    return bool(r.get("units")) and r.get("status") == "held"


def solve_region(iso, u):
    """The joint commute solve region of a unit's row (SOLVE_REGIONS), or None for a country solved whole."""
    if iso not in SOLVE_REGIONS or not u.parents:
        return None
    first = u.parents[0][1]
    return SOLVE_REGIONS[iso].get(first) or ascii_name(first.split()[0]).lower()
