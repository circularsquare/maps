"""T-275: routed walking and driving for a finished city pack.

    python pipeline/routes.py <city> [<city> ...] [--extracts a,b] [--keep-pbf]
    python pipeline/routes.py --download <city> ...      (only fetch and read the OSM extracts)
    python pipeline/routes.py --stage walk --unparted [--list]   (the walk factors of every pack
                                                  made before T-700's split by bank; --list: only name them)
    python pipeline/routes.py <city> --stage parts   (only the land parts, for a finished pack, merged
                                                  or not; parts_run.py does every pack, extract by extract)

    python pipeline/routes.py --stage hills [<city> ...]   (only `zone_high` and `zone_mountain`, into
                                                  finished packs and their market files; all when none
                                                  is named; stop it any time and run it again)

Adds these to data/packs/<city>.json/.bin in place (nothing else in the pack changes):

- `walk`: the walking barrier raster, `walk_row`/`walk_x` (row runs like the water mask, at
  `WALK_CELL_M`): water from the pack's own water mask, with every OSM way a person may walk
  over a bridge on (footways, paths, streets; not motorways or `foot=no`) burnt back in as land.
  The game finds walks to its stations on it (sim `demand::routes`).
- `walk_zone`: per part of a gravity zone (`walk_part`, each cell's: the zone's cells split by
  bank, T-700), the walk's detour factor to each part of the zones within `WALK_WIN` squares
  (u8, `ln(f) * 64`; 0 = no detour), for the walk share between cells.
- `drive`: routed road distance over straight distance between zones (u8, `ln(f) * 64`), for
  zones within `DRIVE_WIN` squares (`drive_near`, each zone's window in canonical order) and
  between supercells of `SUPER` x `SUPER` squares per region beyond it (`drive_far`; `SUPER_ZONE`
  for a countryside zone, T-1084). Places join roads on their own land part.
- `part`: each cell's land part (u16, T-2213), land a car can reach from any point of it, and the
  header block `parts` (per part its people, jobs, cells, whether it reaches the grid's edge, its
  world landmass). See "land parts" below.
- `zone_high`, `zone_mountain`: per gravity zone, the share of high hills and of mountains round its middle
  (u8, share x 255; both left out where all are flat; zone_terrain.hills, T-7723).

Roads and bridges come from Geofabrik's OpenStreetMap extracts, one per first-level region of the
pack (`EXTRACTS`; any country's region ids can be added there, or `--extracts` names them), read
with GDAL's OSM driver and cached in data/raw/osm/ as compact .npz files; the .osm.pbf downloads
are deleted once read unless --keep-pbf. Data (c) OpenStreetMap contributors, ODbL.

Interface (what the runtime reads, docs/demand-runtime.md "Routed walking and driving") is in the
header's `routes` block. A zone's window is enumerated the same way here and in the sim:
squares (dx, dy) with dx and dy from -W to W, dx outer, then the zones of that square in zone id
order; zones themselves are the pack's (`zone`, `zone_gx`, `zone_gy`).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")  # before numpy; Anita is using the machine

import json
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from netget import UA  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OSM = os.path.join(RAW, "osm")
PACKS = os.environ.get("TW_PACKS", os.path.join(ROOT, "data", "packs"))  # TW_PACKS: work on copies

# A pack's first-level region id (header `regions.ids`) -> Geofabrik extract. US: state FIPS.
EXTRACTS = {
    "09": "north-america/us/connecticut", "10": "north-america/us/delaware",
    "11": "north-america/us/district-of-columbia", "24": "north-america/us/maryland",
    "25": "north-america/us/massachusetts", "33": "north-america/us/new-hampshire",
    "34": "north-america/us/new-jersey", "36": "north-america/us/new-york",
    "42": "north-america/us/pennsylvania", "44": "north-america/us/rhode-island",
    "51": "north-america/us/virginia", "54": "north-america/us/west-virginia",
    "50": "north-america/us/vermont",
    # Canada (T-277): province codes as the Toronto pack names them, or pass --extracts
    "ON": "north-america/canada/ontario", "35": "north-america/canada/ontario",
}

# Roads a car routes over: every public street but service ways (driveways, parking aisles).
# Residential streets are in: without them rural places (whose town roads OSM often tags
# residential) joined the network kilometres away and drives came out 1.5-1.7x the straight line.
# Each end joins the nearest point of these roads in a straight line x ROAD_DETOUR.
DRIVE_CLASSES = ("motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
                 "secondary", "secondary_link", "tertiary", "tertiary_link", "unclassified",
                 "residential", "living_street", "road")
# Ways a person may walk over a bridge on (unless foot=no, access=no/private without foot=yes).
WALK_CLASSES = ("primary", "primary_link", "secondary", "secondary_link", "tertiary",
                "tertiary_link", "unclassified", "residential", "living_street", "service", "road",
                "pedestrian", "footway", "path", "steps", "cycleway", "track", "corridor",
                "trunk", "trunk_link")
ROAD_DETOUR = 1.3
# The stored factor of a pair no road joins. The sim multiplies every stored factor by 1.3 / 1.210
# (`road_routed_scale`, sim/src/demand/kernel.rs), so this one drives at ROAD_DETOUR.
NO_PATH_FACTOR = 1.210
# road pieces in a connected part of the graph smaller than this many junctions are not joined to
MIN_COMPONENT = 200


def pbf_path(extract):
    return os.path.join(OSM, extract.replace("/", "_") + ".osm.pbf")


def npz_path(extract):
    return os.path.join(OSM, extract.replace("/", "_") + ".ways2.npz")


def download(extract):
    import geofabrik
    import netget
    import requests
    path = pbf_path(extract)
    if os.path.exists(path):
        return path
    netget.require_download(geofabrik.ELSEWHERE.get(extract, geofabrik.BASE + extract), path,
                            f"routes.download({extract!r})")
    url = geofabrik.url(extract)
    print(f"  downloading {url}", flush=True)
    t0 = time.time()
    tmp = path + ".part"
    with requests.get(url, headers=UA, timeout=600, stream=True) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    os.replace(tmp, path)
    print(f"  {os.path.getsize(path) / 1e6:.0f} MB in {time.time() - t0:.0f} s", flush=True)
    return path


def tag(other, key):
    """A value from GDAL's other_tags text ('"k"=>"v","k2"=>"v2"'), or ''."""
    if not other:
        return ""
    i = other.find('"' + key + '"=>"')
    if i < 0:
        return ""
    j = i + len(key) + 5
    return other[j:other.find('"', j)]


# Road vehicles a way closed to motor traffic (access=no, motor_vehicle=no) may still let through, and
# then it joins land parts: Rikers Island's bridge is access=no, bus=yes (T-2257).
CAR_EXCEPTIONS = ("motor_vehicle", "motorcar", "bus", "psv", "hgv", "goods", "delivery", "taxi", "minibus", "coach",
                  "tourist_bus", "share_taxi", "hov", "agricultural", "forestry")


def car_may_use(other, access, motor):
    """Whether some car, bus or lorry may use the way (its OSM other_tags; access and motor as read_ways has them).
    An emergency access way closed to the public takes no exceptions: Suomenlinna's service tunnel is
    access=no, motor_vehicle=permit (T-2257)."""
    if access != "no" and motor != "no":
        return True
    if tag(other, "service") == "emergency_access":
        return False
    return any(tag(other, k) not in ("", "no") for k in CAR_EXCEPTIONS)


_DCLASS = {c: i for i, c in enumerate(DRIVE_CLASSES)}
WAYS_RULE = 2257  # the task that last changed way_flags; a cached .ways2.npz from another is stale


def way_flags(h, o):
    """A way's class and read_ways flags from its highway value and OSM other_tags."""
    cls, flags = 255, 0
    access = tag(o, "access")
    motor = tag(o, "motor_vehicle") or tag(o, "motorcar")
    if tag(o, "area") != "yes" and (h in _DCLASS or h in ("service", "track")):
        if access != "no" and motor != "no" and h in _DCLASS and access != "private" and motor != "private":
            cls = _DCLASS[h]
            flags |= 1
        elif car_may_use(o, access, motor):
            flags |= 4
    if h in WALK_CLASSES and tag(o, "bridge") not in ("", "no"):
        foot = tag(o, "foot")
        walkable = foot not in ("no", "private") and (access not in ("no", "private") or foot in ("yes", "designated", "permissive"))
        if h in ("trunk", "trunk_link") and foot not in ("yes", "designated", "permissive"):
            walkable = False  # many trunk bridges carry no sidewalk; OSM says foot=yes where one does
        if walkable:
            flags |= 2
    return cls, flags


def read_ways(extract, keep_pbf=False, cache=True):
    """The extract's drivable roads and walkable bridges, cached as an .npz (unless not `cache`):
    per way its class (index into DRIVE_CLASSES, or 255 for walk-only), flags (1 drivable,
    2 bridge a person may walk on, 4 any other way some car may use, private roads, service ways
    and tracks included: it joins land parts, T-2213), and its points (lon, lat) in one flat array
    with offsets. A cache from another WAYS_RULE is read again (before T-2213 they had no flag 4, and
    parts_run.py's first run took them as they were, T-2257)."""
    out = npz_path(extract)
    if os.path.exists(out):
        w = dict(np.load(out))
        if int(w.get("rule", 0)) == WAYS_RULE:
            return w
    import pyogrio
    path = download(extract)
    t0 = time.time()
    classes = sorted(set(DRIVE_CLASSES) | set(WALK_CLASSES))
    where = "highway IN (" + ",".join(f"'{c}'" for c in classes) + ")"
    df = pyogrio.read_dataframe(path, layer="lines", columns=["highway", "other_tags"], where=where)
    print(f"  {extract}: {len(df):,} ways read in {time.time() - t0:.0f} s", flush=True)
    hw = df["highway"].to_numpy()
    other = df["other_tags"].fillna("").to_numpy()
    cls = np.full(len(df), 255, np.uint8)
    flags = np.zeros(len(df), np.uint8)
    for i in range(len(df)):
        cls[i], flags[i] = way_flags(hw[i], other[i])
    keep = flags > 0
    geoms = df.geometry.to_numpy()[keep]
    import shapely
    coords, idx = shapely.get_coordinates(geoms, return_index=True)
    off = np.zeros(len(geoms) + 1, np.int64)
    np.add.at(off, idx + 1, 1)
    off = np.cumsum(off)
    w = dict(cls=cls[keep], flags=flags[keep], off=off, lon=coords[:, 0].astype(np.float64), lat=coords[:, 1].astype(np.float64),
             rule=np.int64(WAYS_RULE))
    if cache:
        np.savez(out, **w)
    print(f"  {extract}: {int(keep.sum()):,} kept ({int((flags[keep] & 1).sum()):,} drivable, {int((flags[keep] & 2).sum()):,} walkable bridges, "
          f"{int((flags[keep] & 4).sum()):,} other ways a car may use), {len(coords):,} points", flush=True)
    if not keep_pbf:
        os.remove(path)
    return w


# ---------------------------------------------------------------- frame and helpers

R_EARTH = 6371008.8
WALK_CELL_M = 50.0     # the walking barrier raster's pixel
WALK_WATER_FRAC = 0.75 # a 50 m pixel is a barrier when 3 of its 4 water-mask pixels are water
BRIDGE_EXTEND_M = 60.0 # a bridge's ends are carried this far on, onto the bank
MIN_LAND_PX = 40       # land enclosed by water smaller than this (0.1 km², a res-9 cell) is water
WALK_WIN = 2           # zone walk factors to zones within this many squares
DRIVE_WIN = 6          # zone drive factors within this many squares, supercells beyond
SUPER = 4              # supercell side, in squares (a metro's)
SUPER_ZONE = 8         # ... a countryside zone's (T-1084: 16 km, Anita 2026-10-23)
QSCALE = 64.0          # factor = exp(q / QSCALE), q a byte


def local_xy(lon, lat, lon0, lat0):
    k = np.cos(np.radians(lat0))
    return R_EARTH * np.radians(lon - lon0) * k, R_EARTH * np.radians(lat - lat0)


def quantise(f):
    return np.clip(np.rint(QSCALE * np.log(np.maximum(f, 1.0))), 0, 255).astype(np.uint8)


def merged(ways, flag):
    """The ways with `flag` set, from every extract: (offsets, lon, lat, class)."""
    offs, lons, lats, cls = [np.zeros(1, np.int64)], [], [], []
    base = 0
    for w in ways:
        keep = np.nonzero(w["flags"] & flag)[0]
        o = w["off"]
        n = o[keep + 1] - o[keep]
        idx = np.repeat(o[keep], n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
        lons.append(w["lon"][idx])
        lats.append(w["lat"][idx])
        offs.append(base + np.cumsum(n))
        cls.append(w["cls"][keep])
        base += int(n.sum())
    return np.concatenate(offs), np.concatenate(lons), np.concatenate(lats), np.concatenate(cls)


def water_mask(header, a):
    import water
    wb = header["water"]
    (x0, y0), (W, H) = wb["origin_m"], wb["size"]
    return water.WaterMask(x0, y0, wb["cell_m"], W, H, np.array(a["water_row"]), np.array(a["water_x"]))


# ---------------------------------------------------------------- walking barrier raster

def line_pixels(x, y, off, x0, y0, cell, W, H, extend_m=0.0, step=None, chunk=400_000):
    """Flat indices (row x W + column) of the pixels of a W x H grid under each polyline,
    4-connected (a diagonal step takes its corner too, so a path can follow it pixel to pixel
    without cutting a corner), each end carried `extend_m` on; sampled every `step` metres
    (cell / 5 by default)."""
    step = cell / 5 if step is None else step
    nway = len(off) - 1
    if extend_m:
        first, last = off[:-1], off[1:] - 1
        ok = last > first
        x = x.copy()
        y = y.copy()
        for a_, b_ in ((first[ok], first[ok] + 1), (last[ok], last[ok] - 1)):
            dx, dy = x[a_] - x[b_], y[a_] - y[b_]
            n = np.maximum(np.hypot(dx, dy), 1e-6)
            x[a_] += dx / n * extend_m
            y[a_] += dy / n * extend_m
    way = np.repeat(np.arange(nway), np.diff(off))
    s = np.nonzero(way[1:] == way[:-1])[0]
    return seg_pixels(x[s], y[s], x[s + 1], y[s + 1], x0, y0, cell, W, H, step, chunk)


def seg_pixels(xa_all, ya_all, xb_all, yb_all, x0, y0, cell, W, H, step, chunk=400_000):
    """line_pixels for straight segments (a, b)."""
    out = []
    for s0 in range(0, len(xa_all), chunk):
        sl = slice(s0, s0 + chunk)
        xa, ya, xb, yb = xa_all[sl], ya_all[sl], xb_all[sl], yb_all[sl]
        L = np.hypot(xb - xa, yb - ya)
        k = np.ceil(L / step).astype(np.int64) + 1
        seg = np.repeat(np.arange(len(xa)), k)
        t = (np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k)) / np.repeat(np.maximum(k - 1, 1), k)
        px = xa[seg] + (xb - xa)[seg] * t
        py = ya[seg] + (yb - ya)[seg] * t
        c = np.floor((px - x0) / cell).astype(np.int64)
        r = np.floor((py - y0) / cell).astype(np.int64)
        inb = (c >= 0) & (c < W) & (r >= 0) & (r < H)
        out.append(r[inb] * W + c[inb])
        same = seg[1:] == seg[:-1]
        diag = same & (c[1:] != c[:-1]) & (r[1:] != r[:-1])
        rc, cc = r[:-1][diag], c[1:][diag]
        inb = (cc >= 0) & (cc < W) & (rc >= 0) & (rc < H)
        out.append(rc[inb] * W + cc[inb])
    return np.unique(np.concatenate(out)) if out else np.zeros(0, np.int64)


def burn(bar, x, y, off, x0, y0, cell):
    """Clear (make walkable) the pixels under each polyline, its ends carried BRIDGE_EXTEND_M
    onto the bank."""
    H, W = bar.shape
    bar.flat[line_pixels(x, y, off, x0, y0, cell, W, H, extend_m=BRIDGE_EXTEND_M)] = False


def walk_raster(header, a, ways):
    """The walking barrier at WALK_CELL_M: water (from the pack's own mask), less bridges."""
    import water
    m = water_mask(header, a)
    f = int(round(WALK_CELL_M / m.cell))
    assert abs(f * m.cell - WALK_CELL_M) < 1e-6, "the walk pixel must be a whole number of water pixels"
    bar = m.dense(f) >= WALK_WATER_FRAC
    lon0, lat0 = header["origin"]["lon"], header["origin"]["lat"]
    off, lon, lat, _ = merged(ways, 2)
    x, y = local_xy(lon, lat, lon0, lat0)
    before = int(bar.sum())
    burn(bar, x, y, off, m.x0, m.y0, WALK_CELL_M)
    # islets (rocks, marsh hummocks, pier ends) are water to the walk: a cell centred out on the
    # water joins the nearest real shore, not a speck of land beside it
    from scipy.ndimage import label
    lab, nlab = label(~bar)
    size = np.bincount(lab.ravel())
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    small = size < MIN_LAND_PX
    small[0] = False
    small[edge] = False
    islets = small[lab]
    bar[islets] = True
    out = water.WaterMask.from_dense(m.x0, m.y0, WALK_CELL_M, bar)
    info = {"bridges": len(off) - 1, "pixels_opened": before - int(bar.sum()) + int(islets.sum()),
            "islets_closed": int(islets.sum())}
    return out, info


# ---------------------------------------------------------------- land parts (T-2213)
# A part is land a car can reach from any other point of it: the pack's water at 50 m with every
# pixel under a drivable way made land (bridges, tunnels, causeways, and wherever the mask and the
# roads disagree), islets closed as for the walk, then 8-connected land. Ferries join nothing
# (Anita, 2026-11-03: the player's ferry is an island's only way). notes/T-2207.md 2.

PART_FLAGS = 1 | 4    # read_ways flags of the ways that join land
PART_PAD_M = 20_000.0 # segments with an end this near the 50 m grid are drawn on it
SNAP_SEP = 1e8        # a third coordinate per part, so the nearest road point is on the cell's own part


def water50(header, a):
    """The pack's water at WALK_CELL_M as the walk raster has it before its bridges (a pixel water
    when 3 of its 4 mask pixels are), and the grid's origin (x0, y0) in the pack frame."""
    m = water_mask(header, a)
    f = int(round(WALK_CELL_M / m.cell))
    return m.dense(f) >= WALK_WATER_FRAC, (m.x0, m.y0)


def way_segments(ways, flag, lon0, lat0):
    """The straight segments (xa, ya, xb, yb) of the ways with `flag`, in the frame at (lon0, lat0)."""
    off, lon, lat, _ = merged(ways, flag)
    x, y = local_xy(lon, lat, lon0, lat0)
    way = np.repeat(np.arange(len(off) - 1), np.diff(off))
    s = np.nonzero(way[1:] == way[:-1])[0]
    return x[s], y[s], x[s + 1], y[s + 1]


def road_water_pixels(bar, origin, xa, ya, xb, yb):
    """The water pixels of `bar` (flat indices) under the segments, sampled every half pixel."""
    H, W = bar.shape
    x0, y0 = origin
    x1, y1 = x0 + W * WALK_CELL_M, y0 + H * WALK_CELL_M

    def near(x, y):
        return (x >= x0 - PART_PAD_M) & (x <= x1 + PART_PAD_M) & (y >= y0 - PART_PAD_M) & (y <= y1 + PART_PAD_M)
    k = near(xa, ya) | near(xb, yb)
    idx = seg_pixels(xa[k], ya[k], xb[k], yb[k], x0, y0, WALK_CELL_M, W, H, WALK_CELL_M / 2)
    return idx[bar.flat[idx]].astype(np.uint32)


ISLET_KEEP_M = 150.0   # T-2421: an islet holding a cell stays land this far from other land
ISLET_KEEP_PX = 8      # ... and this big (0.02 km2): smaller ones are piers, moorings and mask specks


def land_labels(bar, opened, cells=None):
    """The land of `bar` with the `opened` pixels made land and islets (under MIN_LAND_PX, off the
    grid's edge) made water, labelled 8-connected (int32, 0 water); the labels on the edge; a summary.
    `cells` (x, y, origin): an islet of ISLET_KEEP_PX or more that is some cell's land (`pixel_labels`)
    and ISLET_KEEP_M or more from other land stays land (Liberty Island; a mask sliver beside a shore
    still closes)."""
    from scipy.ndimage import distance_transform_edt, find_objects, label
    bar = bar.copy()
    bar.flat[opened] = False
    lab, n = label(~bar, structure=np.ones((3, 3), bool))
    size = np.bincount(lab.ravel(), minlength=n + 1)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    small = size < MIN_LAND_PX
    small[0] = False
    small[edge] = False
    kept = 0
    if cells is not None and small.any():
        x, y, origin = cells
        cl = pixel_labels(lab, origin, x, y)
        pad = int(np.ceil(ISLET_KEEP_M / WALK_CELL_M)) + 1
        boxes = find_objects(lab)
        for i in np.unique(cl[(cl > 0) & small[cl]]):
            if size[i] < ISLET_KEEP_PX:
                continue
            r, c = boxes[i - 1]
            r0, c0 = max(r.start - pad, 0), max(c.start - pad, 0)
            sub = lab[r0:r.stop + pad, c0:c.stop + pad]
            other = (sub > 0) & (sub != i) & ~small[sub]
            if not other.any() or distance_transform_edt(~other)[sub == i].min() * WALK_CELL_M >= ISLET_KEEP_M:
                small[i] = False
                kept += 1
    islets = small[lab]
    lab[islets] = 0
    return lab, edge[edge > 0], {"pixels_opened": int(len(opened)), "islets_closed": int(islets.sum()), "islets_kept": kept}


def pixel_labels(lab, origin, x, y):
    """The label under each point; a point on water takes the nearest land pixel's (0 if none)."""
    H, W = lab.shape
    c = np.clip(np.floor((x - origin[0]) / WALK_CELL_M).astype(np.int64), 0, W - 1)
    r = np.clip(np.floor((y - origin[1]) / WALK_CELL_M).astype(np.int64), 0, H - 1)
    out = lab[r, c].astype(np.int64)
    for i in np.nonzero(out == 0)[0]:
        for R in (8, 40, 200, 1000, max(H, W)):
            sub = lab[max(0, r[i] - R):r[i] + R + 1, max(0, c[i] - R):c[i] + R + 1]
            rr, cc = np.nonzero(sub)
            if len(rr):
                k = np.argmin((rr + max(0, r[i] - R) - r[i]) ** 2 + (cc + max(0, c[i] - R) - c[i]) ** 2)
                out[i] = sub[rr[k], cc[k]]
                break
    return out


def land_parts(header, a, lab, edge, origin, info, extracts, wf=None):
    """Each cell's part (u16) and the `parts` header block, from the labelled land. A part is a
    label holding cells, or all the labels reaching the grid's edge on one world landmass (land
    that goes on past the grid, joined there by roads the pack does not see: a river's two banks
    with the bridge beyond the edge); numbered by people and jobs, most first. Also the label ->
    part map (-1 for land with no cell)."""
    import datetime
    import water
    import world_field
    x, y = a["x_m"].astype(np.float64), a["y_m"].astype(np.float64)
    pop, jobs = a["pop"].astype(np.float64), a["jobs"].astype(np.float64)
    w = pop + jobs
    lon0, lat0 = header["origin"]["lon"], header["origin"]["lat"]
    wf = wf or world_field.load()

    def busiest(group):
        """Each group's busiest cell (groups 0..n-1 of the cells)."""
        o = np.lexsort((-w, group))
        return o[np.r_[0, np.nonzero(np.diff(group[o]))[0] + 1]]
    cl = pixel_labels(lab, origin, x, y)
    labels, inv = np.unique(cl, return_inverse=True)
    inv = inv.ravel()
    lon, lat = water.to_lonlat(x[busiest(inv)], y[busiest(inv)], lon0, lat0)
    lmass = np.array([wf.locate(float(lo), float(la))[1] for lo, la in zip(lon, lat)], np.int64)
    is_open = np.isin(labels, edge)
    # a group per interior label, one per landmass for the open ones
    key = np.where(is_open, -1 - lmass, labels)
    keys, ginv = np.unique(key, return_inverse=True)
    ginv = ginv.ravel()
    g_cell = ginv[inv]
    pp = np.bincount(g_cell, pop, len(keys))
    jj = np.bincount(g_cell, jobs, len(keys))
    order = np.lexsort((keys, -(pp + jj)))
    assert len(order) <= 65535, f"{len(order)} parts"
    rank = np.empty(len(order), np.int64)
    rank[order] = np.arange(len(order))
    part = rank[g_cell].astype(np.uint16)
    n = len(order)
    top = busiest(part.astype(np.int64))
    lon, lat = water.to_lonlat(x[top], y[top], lon0, lat0)
    g_open = np.zeros(len(keys), bool)
    g_open[ginv[is_open]] = True
    g_mass = np.zeros(len(keys), np.int64)
    g_mass[ginv] = lmass
    landmass = [int(v) for v in g_mass[order]]
    lab_part = np.full(int(lab.max()) + 1, -1, np.int64)
    lab_part[labels] = rank[ginv]
    block = {"task": "T-2213", "built": str(datetime.date.today()),
             "rule": "land of the pack's water mask at 50 m (a pixel water when 3 of its 4 mask pixels are), every pixel "
                     "under an OSM way some car may use (DRIVE_CLASSES, service ways and tracks, private ones too) made "
                     "land, islets under 0.1 km2 off the grid's edge made water unless 0.02 km2 or more, some cell's land "
                     "and 150 m or more from other land (T-2421); a part is 8-connected land holding cells, "
                     "or all such land reaching the grid's edge on one world landmass (joined beyond the edge); a cell's "
                     "part the land under its centre or the nearest land; numbered by people and jobs, most first. "
                     "Ferries join nothing",
             "osm": "Geofabrik extracts, (c) OpenStreetMap contributors, ODbL", "extracts": list(extracts),
             "layout": "per part: people, jobs, cells, open (its land reaches the grid's edge, so it may go on into "
                       "a neighbouring pack), landmass (the world field's, T-375, at its busiest cell), lon and lat of that "
                       "cell; `part` per cell",
             "parts": n, **info,
             "people": [round(float(v), 1) for v in pp[order]], "jobs": [round(float(v), 1) for v in jj[order]],
             "cells": [int(v) for v in np.bincount(part, minlength=n)],
             "open": [int(v) for v in g_open[order]],
             "landmass": landmass, "lon": [round(float(v), 5) for v in lon], "lat": [round(float(v), 5) for v in lat]}
    return part, block, lab_part


def pack_parts(header, a, ways, extracts):
    """`land_parts` for a pack from its extracts' ways; also the labels and their origin, for the snap."""
    bar, origin = water50(header, a)
    seg = way_segments(ways, PART_FLAGS, header["origin"]["lon"], header["origin"]["lat"])
    opened = road_water_pixels(bar, origin, *seg)
    lab, edge, info = land_labels(bar, opened, (a["x_m"].astype(np.float64), a["y_m"].astype(np.float64), origin))
    part, block, lab_part = land_parts(header, a, lab, edge, origin, info, extracts)
    return part, block, lab_part, lab, origin


def write_parts(city, part, block, dry=False):
    """`part` (the res-9 pack's cells') and the `parts` block into data/packs/<city>. A merged pack
    takes them in its res-9 copy and, merged by merge_cells' rule, in itself;
    one whose merged cells would span two parts is merged again from the res-9 copy. `dry`: only
    say which it would be."""
    import built_dirs
    import merge_cells as mc
    import packio
    from read_pack import load_pack
    with open(os.path.join(PACKS, f"{city}.json"), encoding="utf-8") as f:
        live = json.load(f)
    arr = {"part": (part, "u16", "cell")}
    if "merged" not in live:
        if not dry:
            write_arrays(city, arr, "parts", block)
        return "res-9 pack"
    if mc.written(city) != mc.stamp(PACKS, city):
        sys.exit(f"{city}: the merged pack changed after merging; merge it again first")
    res9 = built_dirs.res9()
    h9, a9 = load_pack(city, res9)
    assert len(part) == h9["cells"], f"{city}: {len(part)} parts for {h9['cells']} res-9 cells"
    specs = [e for e in h9["arrays"] if e["name"] != "part"] + [{"name": "part", "dtype": "u16", "per": "cell", "count": h9["cells"]}]
    cells, _ = mc.merge(dict(h9, arrays=specs), dict(a9, part=part))
    lh, la = load_pack(city, PACKS)
    same = all(np.array_equal(cells[e["name"]], la[e["name"]]) for e in lh["arrays"]
               if e.get("per") == "cell" and e["name"] != "part")
    if dry:
        return "would add" if same else f"would merge again ({lh['cells']:,} -> {len(cells['h3']):,} cells)"
    packio.put_arrays(os.path.join(res9, city), h9, arr, "parts", block)
    if not same:
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            info = mc.run(city)
        return f"merged again ({h9['cells']:,} -> {info['cells']:,} cells, was {lh['cells']:,})"
    lh["merged"]["source"] = mc.stamp(res9, city)
    packio.put_arrays(os.path.join(PACKS, city), lh, {"part": (cells["part"], "u16", "cell")}, "parts", block)
    mc.write_stamp(city)
    return "added"


# ---------------------------------------------------------------- the road graph

class RoadGraph:
    """Drivable OSM ways as an undirected graph of their junctions (points shared by ways, way
    ends), each edge the length of road between two, in the pack frame's metres. Every point of
    every way is kept for snapping: a place joins the road at its nearest point, which lies on the
    edge between junctions `pa` and `pb`, `la` and `lb` metres along the road from them."""

    def __init__(self, ways, lon0, lat0, box=None):
        off, lon, lat, cls = merged(ways, 1)
        x, y = local_xy(lon, lat, lon0, lat0)
        nway = len(off) - 1
        way = np.repeat(np.arange(nway), np.diff(off))
        if box is not None:
            x0, y0, x1, y1 = box
            inside = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
            keepw = np.zeros(nway, bool)
            keepw[way[inside]] = True
            kp = keepw[way]
            x, y, lon, lat, way = x[kp], y[kp], lon[kp], lat[kp], way[kp]
        key = np.rint(lon * 1e7).astype(np.int64) * (1 << 31) + np.rint(lat * 1e7).astype(np.int64)
        uniq, node = np.unique(key, return_inverse=True)
        node = node.ravel()
        s = np.nonzero(way[1:] == way[:-1])[0]
        seglen = np.hypot(x[s + 1] - x[s], y[s + 1] - y[s])
        deg = np.bincount(np.concatenate([node[s], node[s + 1]]), minlength=len(uniq))
        start = np.ones(len(way), bool)
        start[1:] = way[1:] != way[:-1]
        end = np.ones(len(way), bool)
        end[:-1] = way[1:] != way[:-1]
        kept = (deg[node] != 2) | start | end
        # length along each way to each point
        step = np.zeros(len(way))
        step[s + 1] = seglen
        cum = np.cumsum(step)
        kp = np.nonzero(kept)[0]
        same = way[kp[1:]] == way[kp[:-1]]
        ea, eb = node[kp[:-1]][same], node[kp[1:]][same]
        el = cum[kp[1:]][same] - cum[kp[:-1]][same]
        nz = ea != eb
        # compact the kept nodes
        used = np.unique(np.concatenate([ea[nz], eb[nz]]))
        remap = np.full(len(uniq), -1, np.int64)
        remap[used] = np.arange(len(used))
        lo, hi = np.minimum(remap[ea[nz]], remap[eb[nz]]), np.maximum(remap[ea[nz]], remap[eb[nz]])
        ln = el[nz]
        # parallel edges: keep the shortest
        order = np.lexsort((ln, hi, lo))
        lo, hi, ln = lo[order], hi[order], ln[order]
        firstp = np.ones(len(lo), bool)
        firstp[1:] = (lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1])
        self.lo, self.hi, self.len = lo[firstp], hi[firstp], np.maximum(ln[firstp], 0.01)
        self.n = len(used)
        pos_of = np.full(len(uniq), -1, np.int64)
        pos_of[node[::-1]] = np.arange(len(node))[::-1]
        p = pos_of[used]
        self.x, self.y = x[p], y[p]
        self.edges = len(self.lo)
        self.points = len(x)
        # every point on its edge: the kept points before and after it on its way
        k_after = np.searchsorted(kp, np.arange(len(way)), side="left")
        k_after = np.minimum(k_after, len(kp) - 1)
        nxt = kp[k_after]
        prv = kp[np.maximum(np.searchsorted(kp, np.arange(len(way)), side="right") - 1, 0)]
        pa, pb = remap[node[prv]], remap[node[nxt]]
        ok = (pa >= 0) & (pb >= 0) & (way[prv] == way[np.arange(len(way))]) & (way[nxt] == way[np.arange(len(way))])
        # places join only roads of the network proper: a piece of main road whose only links are
        # streets left out of the graph (residential, service) would leave them cut off
        from scipy.sparse.csgraph import connected_components
        nc, comp = connected_components(self.csr(), directed=False)
        size = np.bincount(comp)
        self.big = size[comp] >= MIN_COMPONENT
        ok &= np.where(pa >= 0, self.big[np.maximum(pa, 0)], False)
        self.components = int((size >= MIN_COMPONENT).sum())
        self.px, self.py = x[ok], y[ok]
        self.pa, self.pb = pa[ok], pb[ok]
        self.la, self.lb = (cum - cum[prv])[ok], (cum[nxt] - cum)[ok]
        self.pseg = prv[ok]          # the edge's first point: the same for every point of one edge
        self.pcum = cum[ok]

    @property
    def joinable(self):
        """Whether any road point is there to snap to (none on an island whose roads are all
        pieces under MIN_COMPONENT, with no network in reach)."""
        return len(self.px) > 0

    def csr(self, extra=None):
        """The graph as a symmetric CSR matrix, with `extra` edges (a, b, metres) added."""
        from scipy.sparse import coo_matrix
        lo, hi, ln = self.lo, self.hi, self.len
        n = self.n
        if extra is not None:
            ea, eb, el = extra
            lo, hi, ln = np.concatenate([lo, ea]), np.concatenate([hi, eb]), np.concatenate([ln, el])
            n = max(n, int(max(ea.max(), eb.max())) + 1)
        return coo_matrix((np.concatenate([ln, ln]), (np.concatenate([lo, hi]), np.concatenate([hi, lo]))), shape=(n, n)).tocsr()

    def snap(self, px, py, water_dense, wm, k=8, part=None, road_part=None):
        """Each place's nearest road point whose straight line to it crosses no water (the 25 m
        mask), else the nearest. With `part` (each place's) and `road_part` (each road point's, -1
        for none), only road points on the place's own part, where its part has any (T-2213).
        Returns the point's index and the metres to it."""
        from scipy.spatial import cKDTree
        tree = cKDTree(np.column_stack([self.px, self.py]))
        d, i = tree.query(np.column_stack([px, py]), k=k)
        if part is not None:
            t3 = cKDTree(np.column_stack([self.px, self.py, road_part * SNAP_SEP]))
            d3, i3 = t3.query(np.column_stack([px, py, np.asarray(part, np.float64) * SNAP_SEP]), k=k,
                              distance_upper_bound=SNAP_SEP / 2)
            miss = ~np.isfinite(d3)
            d3[miss], i3[miss] = np.repeat(d3[:, :1], k, 1)[miss], np.repeat(i3[:, :1], k, 1)[miss]
            has = np.isfinite(d3[:, 0])
            d[has], i[has] = d3[has], i3[has]
        choice = np.zeros(len(px), np.int64)
        done = np.zeros(len(px), bool)
        for j in range(k):
            ok = ~done & ~crosses_water(px, py, self.px[i[:, j]], self.py[i[:, j]], water_dense, wm)
            choice[ok] = j
            done |= ok
        rows = np.arange(len(px))
        return i[rows, choice], d[rows, choice]


def crosses_water(xa, ya, xb, yb, dense, wm, step=25.0):
    """Whether each segment passes over a water pixel (sampled every `step` metres)."""
    out = np.zeros(len(xa), bool)
    L = np.hypot(xb - xa, yb - ya)
    H, W = dense.shape
    for s0 in range(0, len(xa), 200_000):
        sl = slice(s0, s0 + 200_000)
        k = np.ceil(L[sl] / step).astype(np.int64) + 1
        seg = np.repeat(np.arange(len(k)), k)
        t = (np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k)) / np.repeat(np.maximum(k - 1, 1), k)
        px = xa[sl][seg] + (xb[sl] - xa[sl])[seg] * t
        py = ya[sl][seg] + (yb[sl] - ya[sl])[seg] * t
        c = np.floor((px - wm.x0) / wm.cell).astype(np.int64)
        r = np.floor((py - wm.y0) / wm.cell).astype(np.int64)
        inb = (c >= 0) & (c < W) & (r >= 0) & (r < H)
        wet = np.zeros(len(px), bool)
        wet[inb] = dense[r[inb], c[inb]]
        out[sl] = np.bincount(seg, weights=wet, minlength=len(k)) > 0
    return out


# ---------------------------------------------------------------- zones

class ZoneSet:
    """The pack's zones, their cells and the window enumeration shared with the sim."""

    def __init__(self, header, a):
        self.zone = a["zone"].astype(np.int64)
        self.gx = a["zone_gx"].astype(np.int64)
        self.gy = a["zone_gy"].astype(np.int64)
        self.n = len(self.gx)
        self.reg = a["zone_region"].astype(np.int64) if "zone_region" in a else np.zeros(self.n, np.int64)
        # T-852: 1 for a 2x2 block (`zone_size`); windows go by its lower-left square, as the sim's
        self.big = (a["zone_size"].astype(np.int64) == 2) if "zone_size" in a else np.zeros(self.n, bool)
        self.nreg = int(self.reg.max()) + 1
        self.cx, self.cy = a["x_m"].astype(np.float64), a["y_m"].astype(np.float64)
        if "commute_home" in a:
            w = a["commute_home"].astype(np.float64) + a["commute_work"].astype(np.float64)
        else:
            w = a["pop"].astype(np.float64) + a["jobs"].astype(np.float64)
        self.w = w + 1e-3  # every cell counts a little
        order = np.argsort(self.zone, kind="stable")
        self.cells = order
        self.coff = np.zeros(self.n + 1, np.int64)
        self.coff[1:] = np.cumsum(np.bincount(self.zone, minlength=self.n))
        # each zone's representative cell: the one nearest its weighted centre
        ws = np.bincount(self.zone, weights=self.w, minlength=self.n)
        mx = np.bincount(self.zone, weights=self.w * self.cx, minlength=self.n) / ws
        my = np.bincount(self.zone, weights=self.w * self.cy, minlength=self.n) / ws
        self.mx, self.my = mx, my
        d = np.hypot(self.cx - mx[self.zone], self.cy - my[self.zone])
        rep = np.zeros(self.n, np.int64)
        best = np.full(self.n, np.inf)
        for c in range(len(d)):  # small loop body, fine for 200k
            z = self.zone[c]
            if d[c] < best[z]:
                best[z] = d[c]
                rep[z] = c
        self.rep = rep
        self.rx, self.ry = self.cx[rep], self.cy[rep]
        self.wz = ws
        self.gw, self.gh = int(self.gx.max()) + 1, int(self.gy.max()) + 1
        self.grid = np.full((self.gw, self.gh, self.nreg), -1, np.int64)
        self.grid[self.gx, self.gy, self.reg] = np.arange(self.n)

    def window(self, i, W):
        """Zone ids in zone i's window of W squares, canonical order (dx outer, dy, region)."""
        out = []
        for dx in range(-W, W + 1):
            gx = self.gx[i] + dx
            if gx < 0 or gx >= self.gw:
                continue
            for dy in range(-W, W + 1):
                gy = self.gy[i] + dy
                if gy < 0 or gy >= self.gh:
                    continue
                for r in range(self.nreg):
                    j = self.grid[gx, gy, r]
                    if j >= 0:
                        out.append(j)
        return np.array(out, np.int64)


# ---------------------------------------------------------------- hills

def pack_hills(header, a):
    """{name: values} of `zone_high` and `zone_mountain` for a pack's zones, round each one's people-weighted
    middle; {} where all are flat."""
    import zone_terrain
    zs = ZoneSet(header, a)
    lon0, lat0 = header["origin"]["lon"], header["origin"]["lat"]
    return zone_terrain.hills(lon0 + np.degrees(zs.mx / (R_EARTH * np.cos(np.radians(lat0)))), lat0 + np.degrees(zs.my / R_EARTH))


def file_stamps(*paths):
    return tuple((p, s.st_size, s.st_mtime_ns) for p in paths for s in [os.stat(p)])


def hill_source(city):
    """(the res-9 copy of a merged pack that has one, else None; the stamps of the files a pack's figures come
    from, that copy's or the pack's own, as its build made them)."""
    import packio
    import shared_lock
    stem = os.path.join(PACKS, city)
    copy = packio.res9_copy(stem, shared_lock.read_json(stem + ".json"))
    return copy, file_stamps((copy or stem) + ".json", (copy or stem) + ".bin")


def figure_pack(city):
    """(the stamps of what was read, pack_hills of it; None for a pack without zones). Only reads, so it runs
    outside the lock and `hills` takes its figures while the files are still those."""
    from read_pack import load_pack
    copy, stamps = hill_source(city)
    header, a = load_pack(city, os.path.dirname(copy) if copy else PACKS)
    return stamps, pack_hills(header, a) if "zone_gx" in a else None


def hills(city, ready=None):
    """pack_hills into data/packs/<city>, and into its res-9 copy when merged, so a later --undo keeps them.
    `ready` is an earlier figure_pack. Returns what it did."""
    import shutil
    import merge_cells as mc
    import packio
    import shared_lock
    import zone_terrain
    from read_pack import load_pack
    names = zone_terrain.HILL_ARRAYS
    stem = os.path.join(PACKS, city)
    copy, stamps = hill_source(city)
    new = ready[1] if ready and ready[0] == stamps else figure_pack(city)[1]
    if new is None:
        return "no zones"
    header, a = load_pack(city, PACKS)
    h9, a9 = load_pack(city, os.path.dirname(copy)) if copy else (header, a)

    def right(have):
        return all(n in have and np.array_equal(have[n], new[n]) if n in new else n not in have for n in names)

    def put(at, head):
        packio.put_arrays(at, head, {n: (v, "u8", "zone") for n, v in new.items()}, drop=[n for n in names if n not in new])

    if not copy:
        if right(a):
            return "right"
        put(stem, header)
        return "written"
    folder = os.path.dirname(copy)
    # there while the live pack is written, before the merge's stamp: what that file pair was and will be
    mark = os.path.join(folder, f"{city}.hills")
    marked = shared_lock.read_json(mark) if os.path.exists(mark) else None
    if right(a) and right(a9) and not marked:
        return "right"
    if marked:
        live = mc.stamp(PACKS, city)
        changed = any(live[k] not in (marked["from"][k], marked["to"][k]) for k in live)
    else:
        changed = mc.stale(city, PACKS, folder)
    if changed:
        raise SystemExit(f"{city}: the merged pack changed after merging; merge it again first")
    put(copy, h9)
    header["merged"]["source"] = mc.stamp(folder, city)
    staged = os.path.join(folder, "staged", city)
    os.makedirs(os.path.dirname(staged), exist_ok=True)
    shutil.copyfile(stem + ".bin", staged + ".bin")
    put(staged, header)
    shared_lock.write_atomic(mark, json.dumps({"from": mc.stamp(PACKS, city), "to": mc.stamp(os.path.dirname(staged), city)}))
    for ext in (".bin", ".json"):
        shared_lock.replace_atomic(staged + ext, stem + ext)
    mc.write_stamp(city, PACKS, folder)  # takes the mark away
    return "written"


def figure_market(city):
    """(the market file's stamps, its hill fields), or None where there is none. Only reads, as figure_pack."""
    import market_zones
    import shared_lock
    path = os.path.join(PACKS, f"{city}.market.json")
    if not os.path.exists(path):
        return None
    stamps = file_stamps(path)
    out = shared_lock.read_json(path)
    return stamps, market_zones.hill_fields(out["sites"], out["frame"], len(out["zones"]))


def market_hills(city, ready=None):
    """The same two figures into data/packs/<city>.market.json, per market zone. Returns what it did."""
    import pathlib
    import market_zones
    import shared_lock
    import zone_terrain
    path = pathlib.Path(PACKS) / f"{city}.market.json"
    if not path.exists():
        return "no market file"
    if not ready or ready[0] != file_stamps(str(path)):
        ready = figure_market(city)
    out, new = shared_lock.read_json(path), ready[1]
    if all(out.get(n) == new.get(n) for n in zone_terrain.HILL_ARRAYS):
        return "right"
    for n in zone_terrain.HILL_ARRAYS:
        out.pop(n, None)
    market_zones.write(path, dict(out, **new))
    return "written"


def hills_stage(cities):
    """T-7723: `hills` and `market_hills` over finished packs, every pack in data/packs when none is named. It does
    not start while a world run is live. A plan row not yet shipped is left: a run may be building or gating it,
    and a pack changed after its verdict is gated again. Each file is written under the lock its other writers
    hold, and the figures are worked out before it, so several of these with their own ids run side by side."""
    import collections
    import glob
    import freeze
    import shared_lock
    sys.path.append(os.path.join(ROOT, "tools"))
    from progress import Progress
    tree = os.path.dirname(os.path.dirname(os.path.abspath(PACKS)))
    live = freeze.live_runs(tree)
    if live:
        raise SystemExit(f"hills: not started, {', '.join(live)} live")
    plan = os.path.join(tree, "pipeline", "world_plan.json")
    read = [None, set()]

    def unshipped():
        if os.path.exists(plan) and read[0] != (now := file_stamps(plan)):
            rows = shared_lock.read_json(plan)["metros"]
            read[:] = now, {r.get("id") for r in rows if r.get("status") not in (None, "shipped")}
        return read[1]

    def early(figure, city):
        try:
            return figure(city)
        except Exception:  # a writer halfway through its two files: worked out again under the lock
            return None

    def one(city):
        """Whether the row was shipped when each of its files was written."""
        for lock, figure, write, kind in (("packs", figure_pack, hills, "pack "), ("registry", figure_market, market_hills, "market ")):
            if city in unshipped():
                return False
            ready = early(figure, city)
            # never one lock inside the other: other tools take the two in either order
            with shared_lock.held(lock, f"routes.py hills {city}", root=tree):
                if city in unshipped():
                    return False
                done[kind + write(city, ready)] += 1
        return True

    def pack_ids(ext):
        return {os.path.basename(p)[:-len(ext)] for p in glob.glob(os.path.join(PACKS, "*" + ext))}

    # both files: the folder's other .json and .bin files are not packs
    names = cities or sorted(c for c in pack_ids(".json") & pack_ids(".bin") if "." not in c and "intercity" not in c)
    done, failed, waiting = collections.Counter(), [], []
    with Progress("hills", len(names)) as status:
        for city in names:
            try:
                if not one(city):
                    waiting.append(city)
            except (Exception, SystemExit) as e:
                failed.append(city)
                print(f"{city}: {type(e).__name__}: {e}", flush=True)
            status.count += 1
            status.label = f"{city}, {len(failed)} failed"
    print("hills: " + ", ".join(f"{k} {v}" for k, v in sorted(done.items())), flush=True)
    if waiting:
        print(f"hills: not shipped, left for a later run ({len(waiting)}): {' '.join(waiting)}", flush=True)
    if failed:
        raise SystemExit(f"hills: {len(failed)} failed: {' '.join(failed)}")


# ---------------------------------------------------------------- drive factors

_G = {}
NEAR_LIMIT_M = 50_000.0  # a near pair's road beyond this counts as this (its factor a floor)


def _init(path):
    d = np.load(path)
    from scipy.sparse import csr_matrix
    _G["g"] = csr_matrix((d["data"], d["indices"], d["indptr"]), shape=tuple(d["shape"]))
    for k in d.files:
        if k not in ("data", "indices", "indptr", "shape"):
            _G[k] = d[k]


def _near(zs):
    """Dijkstra (to NEAR_LIMIT_M) from the representative of each zone in zs, from its virtual
    node joined to its road point's two junctions: the factor to each zone of its window, its
    cells' road metres over their straight metres, weighted by their commuters."""
    from scipy.sparse.csgraph import dijkstra
    G = _G
    nj = int(G["njunctions"])
    D = dijkstra(G["g"], directed=False, indices=nj + np.asarray(zs), limit=NEAR_LIMIT_M)
    out = []
    for b, i in enumerate(zs):
        d = np.minimum(D[b], NEAR_LIMIT_M)
        J = G["win_ids"][G["win_off"][i]:G["win_off"][i + 1]]
        cs = np.concatenate([G["cells"][G["coff"][j]:G["coff"][j + 1]] for j in J])
        grp = np.repeat(np.arange(len(J)), G["coff"][J + 1] - G["coff"][J])
        S = np.hypot(G["cx"][cs] - G["rx"][i], G["cy"][cs] - G["ry"][i])
        road = np.minimum(d[G["ca"][cs]] + G["cla"][cs], d[G["cb"][cs]] + G["clb"][cs])
        along = np.where(G["cseg"][cs] == G["zseg"][i], np.abs(G["ccum"][cs] - G["zcum"][i]), np.inf)
        R = G["zconn"][i] + np.minimum(road, along) + G["cconn"][cs]
        w = G["w"][cs] * (S > 1.0)
        num = np.bincount(grp, weights=w * R, minlength=len(J))
        den = np.bincount(grp, weights=w * S, minlength=len(J))
        out.append((i, np.where(den > 0, num / np.maximum(den, 1e-9), NO_PATH_FACTOR)))
    return out


def _far(reps):
    """Full Dijkstra from each supercell's representative zone: road metres to every zone."""
    from scipy.sparse.csgraph import dijkstra
    G = _G
    nj = int(G["njunctions"])
    D = dijkstra(G["g"], directed=False, indices=nj + np.asarray(reps))
    nz = len(G["rx"])
    return [(i, (G["zconn"][i] + D[b, nj:nj + nz] + G["zconn"]).astype(np.float32)) for b, i in enumerate(reps)]


def super_of(city):
    """The pack's supercell side: countryside zones' far trips are looked up coarser (T-1084)."""
    import build_city as b
    return SUPER_ZONE if b.CITIES.get(city, {}).get("kind") == "zone" else SUPER


def drive_tables(zs, graph, wm, dense, workers=2, log=print, side=SUPER, cell_part=None, road_part=None):
    """Near (zone windows) and far (supercells of side x side squares) drive factors. With
    `cell_part` and `road_part`, places join roads on their own land part (T-2213). A pack with
    no road to join (`RoadGraph.joinable`) stores NO_PATH_FACTOR for every pair (T-5718)."""
    wins = [zs.window(i, DRIVE_WIN) for i in range(zs.n)]
    win_off = np.zeros(zs.n + 1, np.int64)
    win_off[1:] = np.cumsum([len(w) for w in wins])
    win_ids = np.concatenate(wins)
    # supercells per region, numbered in order of their first zone; each one's heaviest zone
    skey = (zs.gx // side) * 100_000 + (zs.gy // side) * 10 + zs.reg
    _, first, sup = np.unique(skey, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    sup = rank[sup.ravel()]
    nsup = len(order)
    srep = np.zeros(nsup, np.int64)
    best = np.full(nsup, -1.0)
    for i in range(zs.n):
        if zs.wz[i] > best[sup[i]]:
            best[sup[i]] = zs.wz[i]
            srep[sup[i]] = i
    rows = np.repeat(np.arange(zs.n), np.diff(win_off))
    if graph.joinable:
        f, ff, snap_m = _routed(zs, graph, wm, dense, workers, log, cell_part, road_part, rows, win_off, win_ids,
                                sup, srep)
    else:
        log(f"  no road to join within reach ({graph.n:,} junctions, none in a piece of {MIN_COMPONENT}): "
            f"every drive at {ROAD_DETOUR} times the straight line", flush=True)
        f, ff, snap_m = np.full(len(win_ids), NO_PATH_FACTOR), np.full((nsup, nsup), NO_PATH_FACTOR), None
    stats = {"zones": zs.n, "near_pairs": int(len(f)), "supercells": nsup,
             "snap_median_m": snap_m, "near_limit_m": NEAR_LIMIT_M}
    return quantise(f), sup.astype(np.uint16), quantise(ff).ravel(), stats, (rows, win_ids, f, None)


def _routed(zs, graph, wm, dense, workers, log, cell_part, road_part, rows, win_off, win_ids, sup, srep):
    """`drive_tables`' factors over the roads: each near pair's (mean of the two directions), the
    supercells' (nsup x nsup), and the median metres from a cell to its road."""
    import multiprocessing as mp
    import tempfile
    nsup = len(srep)
    t0 = time.time()
    rp = None if cell_part is None else cell_part[zs.rep]
    zp, zd = graph.snap(zs.rx, zs.ry, dense, wm, part=rp, road_part=road_part)
    cp, cd = graph.snap(zs.cx, zs.cy, dense, wm, part=cell_part, road_part=road_part)
    log(f"  snapped {zs.n:,} zones and {len(zs.cx):,} cells to the roads in {time.time() - t0:.0f} s "
        f"(median cell {np.median(cd):.0f} m from a road, 95% {np.quantile(cd, 0.95):.0f} m)", flush=True)
    nj = graph.n
    # a virtual node per zone representative, joined to the two junctions of its road point
    vz = nj + np.arange(zs.n)
    extra = (np.concatenate([vz, vz]), np.concatenate([graph.pa[zp], graph.pb[zp]]),
             np.maximum(np.concatenate([graph.la[zp], graph.lb[zp]]), 0.01))
    g = graph.csr(extra)
    tmp = os.path.join(tempfile.gettempdir(), f"t275_graph_{os.getpid()}.npz")
    np.savez(tmp, data=g.data, indices=g.indices, indptr=g.indptr, shape=np.array(g.shape), njunctions=nj,
             zconn=zd * ROAD_DETOUR, zseg=graph.pseg[zp], zcum=graph.pcum[zp],
             ca=graph.pa[cp], cb=graph.pb[cp], cla=graph.la[cp], clb=graph.lb[cp], cseg=graph.pseg[cp],
             ccum=graph.pcum[cp], cconn=cd * ROAD_DETOUR,
             cells=zs.cells, coff=zs.coff, cx=zs.cx, cy=zs.cy, rx=zs.rx, ry=zs.ry, w=zs.w,
             win_off=win_off, win_ids=win_ids)
    near = [None] * zs.n
    Rs = np.zeros((nsup, zs.n), np.float32)
    t0 = time.time()
    with mp.Pool(workers, initializer=_init, initargs=(tmp,)) as pool:
        done = 0
        for res in pool.imap_unordered(_far, [list(srep[s:s + 8]) for s in range(0, nsup, 8)]):
            for i, r in res:
                Rs[sup[i]] = r
            done += len(res)
        log(f"  routes from {nsup} supercells in {time.time() - t0:.0f} s", flush=True)
        t0 = time.time()
        done = 0
        for res in pool.imap_unordered(_near, [list(range(s, min(zs.n, s + 16))) for s in range(0, zs.n, 16)]):
            for i, f in res:
                near[i] = f
            done += len(res)
            if done % 800 < 16 or done == zs.n:
                el = time.time() - t0
                log(f"  routes from {done:,} of {zs.n:,} zones, {el:.0f} s, about {el / done * (zs.n - done):.0f} s left", flush=True)
    os.remove(tmp)
    # near: the mean of the two directions
    from scipy.sparse import coo_matrix
    vals = np.concatenate(near)
    M = coo_matrix((vals, (rows, win_ids)), shape=(zs.n, zs.n)).tocsr()
    fwd = np.asarray(M[rows, win_ids]).ravel()
    back = np.asarray(M[win_ids, rows]).ravel()
    f = 0.5 * (fwd + back)
    # far: from each supercell's representative to every zone, weighted by the zones' commuters
    S = np.hypot(zs.rx[srep][:, None] - zs.rx[None, :], zs.ry[srep][:, None] - zs.ry[None, :])
    good = np.isfinite(Rs) & (S > 1.0)
    w = zs.wz[None, :] * good
    num = np.zeros((nsup, nsup))
    den = np.zeros((nsup, nsup))
    for a_ in range(nsup):
        num[a_] = np.bincount(sup, weights=w[a_] * np.where(good[a_], Rs[a_], 0.0), minlength=nsup)
        den[a_] = np.bincount(sup, weights=w[a_] * S[a_], minlength=nsup)
    num, den = num + num.T, den + den.T
    ff = np.where(den > 0, num / np.maximum(den, 1e-9), NO_PATH_FACTOR)
    return f, ff, round(float(np.median(cd)), 1)


# ---------------------------------------------------------------- the pack

def zones_check(zs):
    """The zones the tables are laid out by, as the sim checks them (`routes::zones_check`)."""
    h = 0
    for i in range(zs.n):
        v = int(zs.gx[i]) * 1_000_003 + int(zs.gy[i]) * 1_009 + int(zs.reg[i]) + 500 * int(zs.big[i])
        h = (h + (i + 1) * v) % (1 << 64)
    return h % (1 << 52)


def refuse_merged(city, header):
    if "merged" in header:
        sys.exit(f"{city}: merged; routes runs on the res-9 pack: merge_cells.py {city} --through "
                 f"\"routes {{id}} <args>\" (T-1261)")


def write_arrays(city, arrays, block_key, block, drop=()):
    """Replace or add `arrays` {name: (np array, dtype name, per)} and header[block_key] = block
    in data/packs/<city>, reading the pack fresh first (other steps may have written it). Arrays
    named in `drop` go (their bytes stay until the next rewrite of the .bin)."""
    import packio
    from read_pack import load_pack
    header, _ = load_pack(city, PACKS)
    refuse_merged(city, header)
    stem = os.path.join(PACKS, city)
    with open(stem + ".bin", "rb") as f:
        buf = bytearray(f.read())
    header["arrays"] = [e for e in header["arrays"] if e["name"] not in arrays and e["name"] not in drop]
    # rewrite the .bin without the bytes of replaced arrays when they are its tail (a rerun)
    gone = [e for e in load_pack(city, PACKS)[0]["arrays"] if e["name"] in arrays or e["name"] in drop]
    if gone:
        start = min(e["offset"] for e in gone)
        if all(e["offset"] < start for e in header["arrays"]):
            del buf[start:]
    for name, (v, dt, per) in arrays.items():
        buf += b"\0" * (-len(buf) % 8)
        header["arrays"].append({"name": name, "dtype": dt, "per": per, "offset": len(buf), "count": int(len(v))})
        buf += np.ascontiguousarray(v).tobytes()
    header[block_key] = block
    packio.write(stem, header, buf)
    return len(buf)


def build(city, ex_arg=None, keep=False, workers=2, stage="all"):
    """Everything routes.py adds, for one finished pack (any country, given its extracts).
    stage "drive": the raster and the drive tables only; "walk": the walk factors only (needs
    the first stage's raster in the pack)."""
    from read_pack import load_pack
    t_all = time.time()
    if stage == "parts":
        return parts_stage(city, ex_arg, keep)
    with open(os.path.join(PACKS, f"{city}.json"), encoding="utf-8") as f:
        refuse_merged(city, json.load(f))
    if stage == "walk":
        return walk_stage(city, t_all)
    header, a = load_pack(city, PACKS)
    lon0, lat0 = header["origin"]["lon"], header["origin"]["lat"]
    exs = ex_arg or extracts_of(header)
    print(f"{city}: extracts {', '.join(exs)}", flush=True)
    ways = [read_ways(e, keep) for e in exs]
    wm = water_mask(header, a)
    dense = wm.dense()
    t0 = time.time()
    walk, winfo = walk_raster(header, a, ways)
    print(f"  walk raster {walk.W} x {walk.H} of {WALK_CELL_M:.0f} m: {walk.water_pixels() / (walk.W * walk.H):.1%} barrier, "
          f"{winfo['bridges']:,} walkable bridges opened {winfo['pixels_opened']:,} pixels ({time.time() - t0:.0f} s)", flush=True)
    t0 = time.time()
    part, pblock, lab_part, lab, porigin = pack_parts(header, a, ways, exs)
    print(f"  land parts: {pblock['parts']:,}, {sum(pblock['people'][1:]):,.0f} people off the first, "
          f"{pblock['pixels_opened']:,} water pixels opened under roads ({time.time() - t0:.0f} s)", flush=True)
    zs = ZoneSet(header, a)
    t0 = time.time()
    pad = 20_000.0
    box = (wm.x0 - pad, wm.y0 - pad, wm.x0 + wm.W * wm.cell + pad, wm.y0 + wm.H * wm.cell + pad)
    graph = RoadGraph(ways, lon0, lat0, box)
    print(f"  road graph: {graph.n:,} junctions, {graph.edges:,} roads, from {graph.points:,} points ({time.time() - t0:.0f} s)", flush=True)
    t_drive = time.time()
    side = super_of(city)
    # road points take the part of the land under them (none off the grid or on land with no cell)
    H, W = lab.shape
    c = np.floor((graph.px - porigin[0]) / WALK_CELL_M).astype(np.int64)
    r = np.floor((graph.py - porigin[1]) / WALK_CELL_M).astype(np.int64)
    inb = (c >= 0) & (c < W) & (r >= 0) & (r < H)
    road_part = np.full(len(c), -1.0)
    road_part[inb] = lab_part[lab[r[inb], c[inb]]]
    near_q, sup, far_q, stats, diag = drive_tables(zs, graph, wm, dense, workers=workers, side=side,
                                                   cell_part=part.astype(np.int64), road_part=road_part)
    stats["seconds"] = round(time.time() - t_drive)
    f = diag[2]
    print(f"  drive factors: near pairs {len(f):,}, median {np.median(f):.3f}, "
          f"share over 1.5 {np.mean(f > 1.5):.1%}, over 2 {np.mean(f > 2):.1%}; {stats['supercells']} supercells ({stats['seconds']} s)", flush=True)
    import datetime
    walk_block = walk.header({"source": "the pack's water mask at 50 m (a pixel half water or more), less OSM ways a person may walk over a bridge on",
                              **winfo})
    walk_block["encoding"] = walk_block["encoding"].replace("water_", "walk_")
    block = {
        "built": str(datetime.date.today()),
        "task": "T-275",
        "extracts": exs,
        "zones": zs.n,
        "zones_check": zones_check(zs),
        "osm": "Geofabrik extracts, (c) OpenStreetMap contributors, ODbL",
        "walk": walk_block,
        "drive": {"window": DRIVE_WIN, "super": side, "supercells": stats["supercells"], "regions": zs.nreg,
                  "q": QSCALE, "factor": "routed road metres / straight metres = exp(q / q_scale); straight x factor is the road",
                  "layout": "drive_near: per zone, its window's zones (dx -W..W outer, dy -W..W, region) that exist, one byte each; drive_far: supercells x supercells; drive_super: each zone's supercell",
                  "roads": list(DRIVE_CLASSES), "graph": {"junctions": graph.n, "roads": graph.edges}, **stats},
    }
    write_arrays(city, {"walk_row": (walk.row_off.astype(np.uint32), "u32", "walk"),
                        "walk_x": (walk.xs.astype(np.uint16), "u16", "walk"),
                        "drive_near": (near_q, "u8", "routes"),
                        "drive_super": (sup, "u16", "zone"),
                        "drive_far": (far_q, "u8", "routes")}, "routes", block, drop=("walk_zone", "walk_part"))
    write_arrays(city, {"part": (part, "u16", "cell")}, "parts", pblock)
    hills(city)
    if stage == "all":
        walk_stage(city, t_all)


def res9_pack(city):
    """The pack's res-9 version (header, arrays): data/packs's, or a merged pack's copy in data/built/res9."""
    import built_dirs
    from read_pack import load_pack
    with open(os.path.join(PACKS, f"{city}.json"), encoding="utf-8") as f:
        merged_ = "merged" in json.load(f)
    return load_pack(city, built_dirs.res9() if merged_ else PACKS)


def parts_stage(city, ex_arg=None, keep=False):
    """Only the land parts (`part`, `parts`), for a finished pack, merged or not (T-2213)."""
    t0 = time.time()
    header, a = res9_pack(city)
    exs = ex_arg or header.get("routes", {}).get("extracts") or extracts_of(header)
    ways = [read_ways(e, keep) for e in exs]
    part, block = pack_parts(header, a, ways, exs)[:2]
    how = write_parts(city, part, block)
    print(f"{city}: {block['parts']:,} land parts, {sum(block['people'][1:]):,.0f} people off the first; {how} "
          f"({time.time() - t0:.0f} s)", flush=True)


def walk_stage(city, t_all):
    """The walk factors between zones, by the sim's own walk search (the one the game runs)."""
    import simbin
    from read_pack import load_pack
    out = os.path.join(ROOT, "data", "work", f"{city}.walk_zone.u8")
    t0 = time.time()
    simbin.run(ROOT, "pack_walk", [os.path.join(PACKS, f"{city}.json"), out, "--window", str(WALK_WIN)])
    wz = np.fromfile(out, np.uint8)
    part = np.fromfile(out + ".part", np.uint8)
    header, _ = load_pack(city, PACKS)
    assert len(part) == header["cells"], f"{city}: {len(part)} walk parts for {header['cells']} cells"
    block = header["routes"]
    block["walk_zone"] = {"window": WALK_WIN, "q": QSCALE, "seconds": round(time.time() - t0), "parts": True,
                          "factor": "walk metres around water / straight metres = exp(q / q_scale), from each part's representative cell to the window part's cells",
                          "parts_rule": "walk_part: each zone's cells split by bank (T-700): a part is the cells its representative reaches by a walk of at most 1.5 x the straight line + 500 m, at most 4 a zone",
                          "layout": "per zone, per part of it: as drive_near, with the walk's window, then each window zone's parts"}
    n = write_arrays(city, {"walk_zone": (wz, "u8", "routes"), "walk_part": (part, "u8", "cell")}, "routes", block)
    print(f"{city}: routes written, pack {n / 1e6:.2f} MB, {time.time() - t_all:.0f} s in all", flush=True)


def us_states_on_grid(header):
    """US state FIPS whose TIGER polygon meets the pack's water grid (its extent plus 2 km): the
    bridges and roads just over a state line are part of the walks and drives inside."""
    path = os.path.join(RAW, "tl_2020_us_state.zip")
    if not os.path.exists(path) or "water" not in header:
        return []
    import water
    wb = header["water"]
    (x0, y0), (W, H), c = wb["origin_m"], wb["size"], wb["cell_m"]
    lon0, lat0 = header["origin"]["lon"], header["origin"]["lat"]
    lo, la = water.to_lonlat(np.array([x0, x0 + W * c]), np.array([y0, y0 + H * c]), lon0, lat0)
    from shapely.geometry import box
    ext = box(lo[0], la[0], lo[1], la[1])
    geoms, recs = water.read_shp(path, (lo[0], la[0], lo[1], la[1]))
    return sorted(r["STATEFP"] for g, r in zip(geoms, recs) if g.intersects(ext))


def extracts_of(header):
    ids = header.get("regions", {}).get("ids", [])
    if "US state" in header.get("regions", {}).get("source", ""):
        ids = sorted(set(ids) | {r for r in us_states_on_grid(header) if r in EXTRACTS})
    missing = [r for r in ids if r not in EXTRACTS]
    if missing:
        raise SystemExit(f"no OSM extract for regions {missing}; add them to EXTRACTS or pass --extracts")
    return sorted({EXTRACTS[r] for r in ids})


def main(argv):
    keep = "--keep-pbf" in argv
    ex_arg = None
    if "--extracts" in argv:
        ex_arg = argv[argv.index("--extracts") + 1].split(",")
    workers = 2
    stage = argv[argv.index("--stage") + 1] if "--stage" in argv else "all"
    if "--workers" in argv:
        workers = int(argv[argv.index("--workers") + 1])
    skip = {",".join(ex_arg)} if ex_arg else set()
    if "--workers" in argv:
        skip.add(str(workers))
    skip.add(stage)
    cities = [a for a in argv if not a.startswith("--") and a not in skip]
    if stage == "hills":
        return hills_stage(cities)
    os.makedirs(OSM, exist_ok=True)
    from read_pack import load_pack
    if "--check" in argv:
        # which packs have routes for their present zones (the game ignores stale ones)
        import glob
        names = cities or sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(PACKS, "*.json"))
                                 if "." not in os.path.basename(p)[:-5] and "intercity" not in p)
        for c in names:
            header, a = load_pack(c, PACKS)
            if "zones" not in header or "zone_gx" not in a:
                continue
            rb = header.get("routes")
            if rb is None:
                print(f"{c}: no routes (run pipeline/routes.py {c})")
                continue
            ok = rb.get("zones") == header["zones"] and rb.get("zones_check") == zones_check(ZoneSet(header, a))
            have = [n for n in ("walk_row", "walk_zone", "drive_near", "drive_far") if n in a]
            print(f"{c}: routes {rb.get('built')}, {'current' if ok else 'STALE: made for other zones, rerun pipeline/routes.py ' + c}; arrays {', '.join(have)}")
        return
    if "--download" in argv:
        exs = set(ex_arg or [])
        for c in cities:
            header, _ = load_pack(c, PACKS)
            exs |= set(extracts_of(header))
        for e in sorted(exs):
            read_ways(e, keep)
        return
    if "--unparted" in argv and not cities:
        # T-700: every pack whose walk factors predate the split by bank, with current routes
        import glob
        for p in sorted(glob.glob(os.path.join(PACKS, "*.json"))):
            c = os.path.basename(p)[:-5]
            if "." in c or "intercity" in c:
                continue
            header, a = load_pack(c, PACKS)
            rb = header.get("routes")
            if rb is None or "walk_row" not in a or "zone_gx" not in a:
                continue
            current = rb.get("zones") == header.get("zones") and rb.get("zones_check") == zones_check(ZoneSet(header, a))
            if current and not (rb.get("walk_zone") or {}).get("parts"):
                cities.append(c)
        print(f"walk factors without parts: {len(cities)} packs: {' '.join(cities)}", flush=True)
        if "--list" in argv:
            return
    for c in cities:
        build(c, ex_arg, keep, workers, stage)


if __name__ == "__main__":
    main(sys.argv[1:])
