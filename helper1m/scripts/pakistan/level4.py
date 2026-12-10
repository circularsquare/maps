"""Pakistan level 4: the tehsil level with every unit over 500,000 (2026) split into parts.

    C:\\Python39\\python.exe helper1m\\scripts\\pakistan\\localities.py   2023 locality tables
    C:\\Python39\\python.exe helper1m\\scripts\\pakistan\\geocode.py      place them
    C:\\Python39\\python.exe helper1m\\scripts\\pakistan\\level4.py       this; rewrites level 4
                                                                      in population.csv
    C:\\Python39\\python.exe helper1m\\scripts\\build_country.py pakistan

fetch.py runs this too, after levels 1-3. Writes
  data/pakistan/level4.gpkg        one polygon per level-4 unit (code, name, parent, group)
  data/pakistan/level4_parts.csv   every locality and GHSL cell behind each part
and returns the level-4 population rows. Done the way India's level4.py is, with the
2023 census's own small areas in place of India's 2011 wards and villages.

Units and codes
  A level-3 unit at or under 500,000 in 2026 (the viewer's straight line through 2017 and
  2023) is carried as itself, code = level-3 code + "-00". Each one over is replaced by
  parts, code + "-01", "-02", ... with parent = the level-3 code. 500,000 is her number
  (2026-11-29); India splits over 750,000.

What a part is made of (atoms), all 2023 census counts
  Villages: PBS 2023 census Table 31, every mauza / deh / village with its count
      (localities.py), placed by name on GeoNames and OSM places (geocode.py): 62% of rural
      people by their own name, 35% at the median of their patwar or tapedar circle's (or
      qanungo halqa's) placed villages, 2% not placed. Each tehsil's villages are scaled to
      its Table 1 rural count (they differ by the 1.04M counted by head only, mostly).
  Towns: Table 2, every municipal corporation, committee, town committee and cantonment
      with its 2023 and 2017 counts, a corporation once per tehsil (and once per Karachi
      sub-division, which is how Karachi's districts get census-sized parts). A town's
      outline is grown on GHSL 2025 (1 km) from its place: all towns of a tehsil grow at once,
      the free cell nearest its start going first (towns stay round), each until its cells hold its
      census count (GHSL scaled to the tehsil's census total). A town with no place found
      starts from the densest free cell in the tehsil. In a unit that is all towns (under
      ALL_TOWN village people), a town over TOWN_SPLIT that runs out of dense cells beside it
      while short of its count starts again from the free dense cell nearest its start, once
      the other towns have stopped (her ask, 2026-11-29: Raiwind,
      all Lahore MCorp, had grown over one cluster holding 21% of its count, so five times
      its people sat in the south corner and the northern suburbs were near empty).
  Unplaced village people are spread over the cells no town took, by GHSL.
Grouping, as India's
  A town over 500,000 (2026) is cut into its GHSL cells, its count shared by GHSL with no
  cell over GHSL_CAP per km2, and the cells bisected at the population median until each
  group is under PART_MAX; parts named by direction from the town's centre. A town over
  TOWN_PART is a part of its own. Everything else (villages, small towns, spread cells) is
  bisected the same way and named by direction from the tehsil's centre, with the largest
  town in it. A part under MERGE_UNDER joins the nearest part it touches.
Parts are in one piece (her ask, 2026-11-29: Karachi had parts of three separate squares)
  Each atom's land is the Voronoi cells of its points (a village's place, a town's cell
  centres), clipped to the level-3 outline, so the atoms tile their unit. Atoms whose land
  shares an edge touch, and grouping only ever joins touching atoms: a bisection half is
  flooded from one end of the axis through touching atoms, a cut-off bit of the other half
  joins the first, and small parts merge into a part they touch. Towns grow through side
  neighbours only (not corners) and nearest their start first, so they come out round.
  Villages that share a place (a circle's median) draw once and go together; a village under
  BIG_VILLAGE inside a town's cells goes with that town; a bigger one grows on GHSL like a
  town, after the towns. Any piece of a part still apart (joined only outside a wiggly
  outline) goes to the neighbour it shares the longest edge with, land only. Left in pieces:
  parts of units that are themselves in pieces (5 on 2026-11-29). The outlines are a rough
  gist of where people live, not legal lines.
Years
  2023: the atoms' counts, apportioned (largest remainder) to the unit's figure. 2017: towns
  their own 2017 count; the rest share the unit's 2017 rural count (unit minus those towns)
  in proportion to 2023; apportioned to the unit's 2017 figure. So parts add up to their
  unit exactly in both years, and a town part grows at its own 2017-23 rate.
"""
import heapq
import os
import re
import sys

os.environ.setdefault("OMP_NUM_THREADS", "2")
import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shapely  # noqa: E402
from shapely.geometry import MultiPoint  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DATA = os.path.join(REPO, "helper1m", "data", "pakistan")
GHSL = os.path.join(REPO, "trainworld", "data", "raw", "worldplan",
                    "GHS_POP_E2025_GLOBE_R2023A_54009_1000_V1_0.tif")
OUT_GPKG = os.path.join(DATA, "level4.gpkg")
OUT_PARTS = os.path.join(DATA, "level4_parts.csv")
CRS = "ESRI:54009"          # GHSL's Mollweide, metres, equal-area

SPLIT_OVER = 500_000        # a level-3 unit over this in SPLIT_YEAR is split
SPLIT_YEAR = 2026
PART_MAX = 500_000          # bisect a group again while it is over this (SPLIT_YEAR)
TOWN_SPLIT = 500_000        # a town over this is cut into GHSL pieces
TOWN_PART = 200_000         # a town this big is a part of its own
MERGE_UNDER = 100_000       # a part smaller than this joins its nearest neighbour
GHSL_CAP = 100_000          # people per km2, at most, in a town piece (as India)
SEED_M = 3000               # a town's first cell: the densest free one this near its place
TOWN_RATE = (-0.02, 0.07)   # a town's own 2017 count is used when its 2017-23 yearly rate is in this
ALL_TOWN = 0.05             # a unit with under this share of village people is all towns
URBAN_FLOOR = 2000         # a town grows only into cells with at least this many people per km2
                            # (GHSL 2025): it stops at its built-up edge, not in the villages
BIG_VILLAGE = 20_000        # a village this big grows on GHSL like a town (a Karachi deh of
                            # 100,000+ is a town in all but name); a smaller one inside a
                            # town's cells goes with that town


def log(*a):
    print("  level 4:", *a)


def straight(p, year):
    """The viewer's estimate: the line through the last two years."""
    ys = sorted(p)
    y0, y1 = ys[-2], ys[-1]
    return p[y1] + (p[y1] - p[y0]) / (y1 - y0) * (year - y1)


def compass(dx, dy):
    if dx * dx + dy * dy < 1e6:     # within 1 km of the centre
        return "central"
    a = (np.degrees(np.arctan2(dx, dy)) + 360) % 360
    return ["north", "northeast", "east", "southeast", "south", "southwest", "west",
            "northwest"][int((a + 22.5) // 45) % 8]


def apportion(shares, total):
    """Integers proportional to shares summing exactly to total."""
    shares = np.asarray(shares, float)
    if shares.sum() <= 0:
        shares = np.ones_like(shares)
    raw = shares / shares.sum() * total
    out = np.floor(raw).astype(int)
    rem = int(total - out.sum())
    if rem:
        out[np.argsort(-(raw - out))[:rem]] += 1
    return out


def cap_density(w, km2, total):
    """Weights scaled to total with no piece over GHSL_CAP per km2, the excess spread over
    the others in proportion (repeated until nothing is over)."""
    w = np.asarray(w, float)
    x = w / w.sum() * total if w.sum() > 0 else np.full(len(w), total / max(len(w), 1))
    cap = GHSL_CAP * np.asarray(km2, float)
    for _ in range(50):
        over = x > cap
        if not over.any():
            break
        spare = (x[over] - cap[over]).sum()
        x[over] = cap[over]
        free = ~over & (x < cap)
        if not free.any():
            # every piece at the cap: the cap cannot hold, so the excess goes back
            # in proportion and the total is kept
            x += spare * x / x.sum()
            break
        x[free] += spare * x[free] / x[free].sum()
    return x


def pull_in(poly, inner, xy):
    """Points (n x 2) moved to the nearest point just inside poly where they lie outside."""
    xy = np.asarray(xy, float).reshape(-1, 2).copy()
    out = ~shapely.contains_xy(poly, xy[:, 0], xy[:, 1])
    if out.any():
        lines = shapely.shortest_line(inner, shapely.points(xy[out]))
        xy[out] = shapely.get_coordinates(shapely.get_point(lines, 0))
    return xy


def components(idx, adj):
    """Connected pieces of the atoms idx, joined only through atoms in idx."""
    left, out = set(idx), []
    while left:
        s = left.pop()
        comp, stack = [s], [s]
        while stack:
            for j in adj[stack.pop()]:
                if j in left:
                    left.discard(j)
                    comp.append(j)
                    stack.append(j)
        out.append(sorted(comp))
    return out


def bisect(atoms, idx, adj, limit):
    """Recursive bisection of the connected atoms idx by population, across the longer axis,
    until each group is at most limit (or one atom). Both halves stay connected: one half is
    flooded from the low end of the axis through touching atoms, lowest first, until it holds
    half the people; pieces of the other half cut off from its main piece join the first."""
    pop = {i: atoms[i]["w26"] for i in idx}
    total = sum(pop.values())
    if total <= limit or len(idx) == 1:
        return [list(idx)]
    xy = np.array([atoms[i]["xy"] for i in idx])
    p = np.array([pop[i] for i in idx])
    w = p / total if total > 0 else np.full(len(idx), 1 / len(idx))
    spread = np.sqrt((w[:, None] * (xy - (w[:, None] * xy).sum(0)) ** 2).sum(0))
    ax = int(np.argmax(spread))
    coord = {i: atoms[i]["xy"][ax] for i in idx}
    inside = set(idx)
    start = min(idx, key=lambda i: (coord[i], i))
    heap, seen, first, got = [(coord[start], start)], {start}, [], 0.0
    while heap:
        _, i = heapq.heappop(heap)
        if first and got + pop[i] - total / 2 > total / 2 - got:
            break                                   # taking it overshoots more than stopping
        first.append(i)
        got += pop[i]
        if got >= total / 2:
            break
        for j in adj[i]:
            if j in inside and j not in seen:
                seen.add(j)
                heapq.heappush(heap, (coord[j], j))
    rest = inside - set(first)
    if not rest:
        rest = {first.pop()}
    pieces = sorted(components(rest, adj), key=lambda c: sum(pop[i] for i in c))
    second = pieces.pop()
    for c in pieces:
        first += c
    return bisect(atoms, sorted(first), adj, limit) + bisect(atoms, second, adj, limit)


def split_connected(atoms, idx, adj, limit):
    out = []
    for comp in components(idx, adj):
        out += bisect(atoms, comp, adj, limit)
    return out


def atom_regions(unit_poly, atoms):
    """Each atom's land: the Voronoi cells of its points, clipped to the unit, so the atoms
    tile the unit. A village placed inside a town's grown cells has no land of its own (it
    would punch a hole in the town); it goes wherever its host goes, the atom whose land
    holds it. Returns (regions, adj, host): adj[i] the atoms whose land meets i's along a
    line, land in pieces that touch nothing else (islands) tied to the nearest atom so the
    graph is connected; host[i] for an atom without land, else None."""
    n = len(atoms)
    xy, lab = [], []
    for i, a in enumerate(atoms):
        if a.get("in_town"):
            continue
        for p in a["pts"]:
            xy.append(p)
            lab.append(i)
    if not xy:          # only villages inside towns: give them their points back
        for i, a in enumerate(atoms):
            for p in a["pts"]:
                xy.append(p)
                lab.append(i)
    xy = np.round(np.asarray(xy, float), 1)
    lab = np.asarray(lab)
    # A place given twice (villages put at their circle's median share one point) draws
    # once, for the first atom there; an atom left with no place of its own goes with
    # that one. (Moving repeats a few metres apart gave each a thin wedge of a cell.)
    _, first, inv = np.unique(xy, axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).ravel()
    owner_of = lab[first[inv]]
    first = np.sort(first)
    share_host = {}
    for i, o in zip(lab, owner_of):
        if o != i:
            share_host.setdefault(int(i), int(o))
    xy, lab = xy[first], lab[first]
    share_host = {i: o for i, o in share_host.items() if i not in set(lab.tolist())}
    regions = [None] * n
    if len(set(lab)) == 1:
        regions[lab[0]] = unit_poly
    else:
        cells = shapely.voronoi_polygons(MultiPoint(xy),
                                         extend_to=unit_poly.envelope.buffer(5000))
        cells = gpd.GeoDataFrame(geometry=list(cells.geoms), crs=CRS)
        pts = gpd.GeoDataFrame({"atom": lab}, geometry=shapely.points(xy), crs=CRS)
        j = gpd.sjoin(cells, pts, predicate="contains", how="inner")
        j["geometry"] = j.geometry.intersection(unit_poly)
        for i, g in j.groupby("atom"):
            r = shapely.union_all(g.geometry.values)
            if not r.is_empty:
                regions[int(i)] = r
        # a Voronoi cell clipped by a bent outline (a river bend, a neck of the unit) can
        # come in pieces; a piece holding none of the atom's places goes to the atom it
        # shares the longest edge with
        orphans = []
        for i in range(n):
            if regions[i] is None or regions[i].geom_type != "MultiPolygon":
                continue
            own = shapely.points(xy[lab == i])
            keep, lose = [], []
            for pc in regions[i].geoms:
                (keep if shapely.intersects(pc.buffer(10), own).any() else lose).append(pc)
            if keep and lose:
                regions[i] = shapely.union_all(keep)
                orphans += [(pc, i) for pc in lose]
        while orphans:
            left = []
            for pc, home_atom in orphans:
                best, edge = None, 1.0
                for i in range(n):
                    r = regions[i]
                    if r is None or not r.intersects(pc):
                        continue
                    s = shapely.length(shapely.intersection(r.boundary, pc.boundary))
                    if s > edge:
                        best, edge = i, s
                if best is None:
                    left.append((pc, home_atom))
                else:
                    regions[best] = shapely.union_all([regions[best], pc])
            if len(left) == len(orphans):
                for pc, home_atom in left:  # touching nothing else: stays where it was
                    regions[home_atom] = shapely.union_all([regions[home_atom], pc])
                break
            orphans = left
    adj = [set() for _ in range(n)]
    have = [i for i in range(n) if regions[i] is not None]
    geoms = np.array([regions[i] for i in have])
    tree = shapely.STRtree(geoms)
    pa, pb = tree.query(geoms, predicate="intersects")
    keep = pa < pb
    pa, pb = pa[keep], pb[keep]
    if len(pa):
        shared = shapely.length(shapely.intersection(shapely.boundary(geoms[pa]),
                                                     shapely.boundary(geoms[pb])))
        for a, b, s in zip(pa, pb, shared):
            if s > 1:                                      # metres: a line, not a corner
                adj[have[a]].add(have[b])
                adj[have[b]].add(have[a])
    host = [None] * n
    for i in range(n):
        if regions[i] is None:
            if regions[share_host.get(i, i)] is not None:
                host[i] = share_host[i]
                continue
            pt = shapely.points(atoms[i]["xy"])
            hits = tree.query(pt, predicate="intersects")
            host[i] = have[int(hits[0] if len(hits) else tree.nearest(pt))]
    comps = components(have, adj)
    while len(comps) > 1:
        comps.sort(key=len)
        c = comps.pop(0)
        others = [i for k in comps for i in k]
        a_xy = np.array([atoms[i]["xy"] for i in c])
        o_xy = np.array([atoms[i]["xy"] for i in others])
        d = np.hypot(a_xy[:, None, 0] - o_xy[None, :, 0], a_xy[:, None, 1] - o_xy[None, :, 1])
        a, b = np.unravel_index(int(np.argmin(d)), d.shape)
        adj[c[a]].add(others[b])
        adj[others[b]].add(c[a])
        comps = components(have, adj)
    return regions, adj, host


def tidy_pieces(geoms):
    """Last pass for parts still in pieces (land joined only outside a wiggly outline): the
    largest piece stays and every other piece goes to the part it shares the longest edge
    with. The people stay counted where they were, so a little land moves, not people. A
    piece touching no other part (an island, a piece of a unit in pieces) stays."""
    for k in list(geoms):
        pieces = sorted(getattr(geoms[k], "geoms", [geoms[k]]), key=lambda p: -p.area)
        pieces = [p for p in pieces if p.geom_type == "Polygon"]
        if len(pieces) < 2:
            continue
        keep, give = pieces[:1], pieces[1:]
        for pc in give:
            best, edge = None, 0.0
            for j, g in geoms.items():
                if j == k:
                    continue
                s = shapely.length(shapely.intersection(pc.boundary, g.boundary))
                if s > edge:
                    best, edge = j, s
            if best is None or edge <= 1:
                keep.append(pc)
            else:
                geoms[best] = shapely.union_all([geoms[best], pc])
        geoms[k] = shapely.union_all(keep)
    return geoms


# ---- names -------------------------------------------------------------------------------

def title(s):
    keep = {"MC", "TC", "DMC", "MCORP", "QH", "PC"}

    def cap(w):          # Gulshan-e-Iqbal, not Gulshan-e-iqbal
        return "-".join("e" if p.lower() == "e" and k else p[:1].upper() + p[1:].lower()
                        for k, p in enumerate(w.split("-")))
    out = []
    for w in str(s).split():
        out.append("MCorp" if w.upper() == "MCORP" else w.upper() if w.upper() in keep
                   else cap(w))
    return " ".join(out)


def town_label(name):
    s = str(name).upper()
    part = re.search(r"\(PART OF (.*?)\s*(SUB-DIVISION|TALUKA|TEHSIL)\)", s)
    s = re.sub(r"\(PART OF .*?\)", " ", s)
    s = s.replace("DISTRICT MUNICIPAL CORPORATION", "DMC")
    s = re.sub(r"METROPOLITAN CORPORATION|MUNICIPAL CORPORATION", "MCORP", s)
    s = title(re.sub(r"\s+", " ", s).strip())
    if part:
        s += f" in {title(part.group(1))}"
    return s


def unit_label(name):
    return re.sub(r"\s*\(.*?\)\s*", " ", str(name)).strip()


# ---- inputs ------------------------------------------------------------------------------

def inputs():
    cw = pd.read_csv(os.path.join(DATA, "crosswalk.csv"))
    cw = cw[cw.source == "pbs_table1"][["province", "district", "unit", "adm3"]]
    cu = pd.read_csv(os.path.join(DATA, "census_units.csv"))
    cu = cu[cu.level == "tehsil"].rename(columns={"name": "unit"})
    cu = cu.merge(cw, on=["province", "district", "unit"])
    r = pd.read_csv(os.path.join(DATA, "rural_localities.csv"), keep_default_na=False,
                    dtype={"hadbast": str})
    rp = pd.read_csv(os.path.join(DATA, "rural_points.csv")).set_index("row")
    r = r.join(rp.reindex(r.index)).merge(cw, on=["province", "district", "unit"], how="left")
    u = pd.read_csv(os.path.join(DATA, "urban_localities.csv"), keep_default_na=False)
    up = pd.read_csv(os.path.join(DATA, "urban_points.csv")).set_index("row")
    u = u.join(up.reindex(u.index)).merge(cw, on=["province", "district", "unit"], how="left")
    u["pop17"] = pd.to_numeric(u.pop17, errors="coerce")
    g = gpd.read_file(os.path.join(DATA, "boundaries", "adm3.gpkg")).set_index("code")
    return cu, r, u, g


def to_xy(lon, lat):
    pts = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs=4326).to_crs(CRS)
    return np.column_stack([pts.x.values, pts.y.values])


def ghsl_cells(src, poly):
    """GHSL cells meeting poly (CRS): DataFrame r, c, x, y (centre of the part inside), w
    (people in 2025 inside poly), km2 (inside)."""
    from rasterio.windows import Window
    t = src.transform
    x0, y0, x1, y1 = poly.bounds
    c0, c1 = int((x0 - t.c) // t.a), int((x1 - t.c) // t.a) + 1
    r0, r1 = int((t.f - y1) // -t.e), int((t.f - y0) // -t.e) + 1
    arr = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype(float)
    arr[arr < 0] = 0
    rr, cc = np.mgrid[0:arr.shape[0], 0:arr.shape[1]]
    rr, cc = rr.ravel(), cc.ravel()
    xs, ys = t.c + (c0 + cc) * t.a, t.f + (r0 + rr) * t.e
    boxes = shapely.box(xs, ys + t.e, xs + t.a, ys)
    keep = shapely.intersects(boxes, poly)
    inside = shapely.intersection(boxes[keep], poly)
    frac = shapely.area(inside) / (t.a * -t.e)
    cen = shapely.point_on_surface(inside)
    d = pd.DataFrame(dict(r=rr[keep] + r0, c=cc[keep] + c0, x=shapely.get_x(cen),
                          y=shapely.get_y(cen), w=arr[rr[keep], cc[keep]] * frac, km2=frac))
    return d[d.km2 > 1e-4].reset_index(drop=True)


def grow_towns(cells, seeds, quotas, scale, owner=None, jump=None):
    """All towns grow at once over the cells, fairly: the town furthest from its count
    (as a share of it) takes the free cell beside it nearest its first cell (densest
    first among equals), until each has its count or no free cell left beside it. Nearest
    first keeps towns round; densest first made them snake along dense streaks. Only
    cells of URBAN_FLOOR+ people per km2. Returns owner per cell (-1 = no town)."""
    n = len(cells)
    owner = np.full(n, -1) if owner is None else owner.copy()
    at = {(r, c): i for i, (r, c) in enumerate(zip(cells.r.values, cells.c.values))}
    rs, cs, w = cells.r.values, cells.c.values, cells.w.values
    dense = w / np.maximum(cells.km2.values, 1e-6) >= URBAN_FLOOR
    quotas = np.maximum(np.asarray(quotas, float), 1)
    got = np.zeros(len(quotas))
    front = [[] for _ in quotas]
    home = {}
    towns = []

    def claim(i, t):
        owner[i] = t
        got[t] += w[i] * scale
        r0, c0 = home.setdefault(t, (rs[i], cs[i]))
        # side neighbours only: a town that grows corner to corner comes out as a chain
        # of squares touching at a point. A thin cell is taken only as a step to a dense
        # one beyond it (where the dense cells meet only at a corner), after every dense
        # cell beside the town.
        for j in side(i):
            if owner[j] == -1:
                d = round(np.hypot(rs[j] - r0, cs[j] - c0), 3)
                heapq.heappush(front[t], (0 if dense[j] else 1, d, -w[j], j))

    def side(i):
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            j = at.get((rs[i] + dr, cs[i] + dc))
            if j is not None:
                yield j

    for t, s in enumerate(seeds):
        if s is not None and owner[s] == -1:
            claim(s, t)
            heapq.heappush(towns, (got[t] / quotas[t], t))
    jump = set() if jump is None else {int(t) for t in jump}
    while True:
        stuck = []
        while towns:
            _, t = heapq.heappop(towns)
            if got[t] >= quotas[t]:
                continue
            f = front[t]
            while f:
                j = heapq.heappop(f)[-1]
                if owner[j] != -1:
                    continue
                if dense[j] or any(owner[k] == -1 and dense[k] for k in side(j)):
                    claim(j, t)
                    heapq.heappush(towns, (got[t] / quotas[t], t))
                    break
            else:
                stuck.append(t)
        # A town in jump that ran out of dense cells beside it while still short of its
        # count goes on from the free dense cell nearest its start: its limits take in
        # suburbs apart from its first cluster (Lahore MCorp is all of Raiwind tehsil, in
        # four clusters). Only once every town has stopped, so none takes a smaller
        # town's cells.
        moved = False
        for t in stuck:
            if t not in jump or t not in home:
                continue
            cand = np.nonzero((owner == -1) & dense)[0]
            if not len(cand):
                break
            r0, c0 = home[t]
            claim(int(cand[np.argmin(np.hypot(rs[cand] - r0, cs[cand] - c0))]), t)
            heapq.heappush(towns, (got[t] / quotas[t], t))
            moved = True
        if not moved:
            return owner


def pick_seed(cells, xy, free, near_m):
    """Densest free cell within near_m of xy, else the nearest free cell with people."""
    if not free.any():
        return None
    d = np.hypot(cells.x.values - xy[0], cells.y.values - xy[1])
    ok = free & (d <= near_m) & (cells.w.values > 0)
    if ok.any():
        return int(np.argmax(np.where(ok, cells.w.values, -1)))
    ok = free & (cells.w.values > 0)
    if not ok.any():
        return None
    return int(np.argmin(np.where(ok, d, np.inf)))


# ---- one unit ----------------------------------------------------------------------------

def split_unit(code, poly, uname, pops, cu_rows, vil, towns, src):
    p26 = straight(pops, SPLIT_YEAR)
    g26 = p26 / pops[2023]
    rural23 = int((cu_rows.pop23 - cu_rows.urban23).sum())
    if not len(cu_rows):
        # Azad Kashmir and Gilgit-Baltistan: not in PBS's tables, so no localities;
        # the unit's count is spread by GHSL alone
        rural23 = pops[2023]
    shapely.prepare(poly)
    inner = poly.buffer(-50)
    inner = inner if not inner.is_empty else poly
    cells = ghsl_cells(src, poly)
    scale = pops[2023] / max(cells.w.sum(), 1)
    centre = poly.centroid
    atoms = []

    def add(kind, name, pop23, pts, **kw):
        pts = np.asarray(pts, float).reshape(-1, 2)
        xy = pts.mean(0) if len(pts) else np.array([centre.x, centre.y])
        atoms.append(dict(kind=kind, name=name, pop23=float(pop23), pts=pts, xy=xy,
                          p26=float(pop23) * g26, **kw))

    # --- towns: seeds, then grow
    towns = towns.sort_values("pop23", ascending=False).reset_index(drop=True)
    free = np.ones(len(cells), bool)
    seeds = []
    for t in towns.itertuples():
        if pd.notna(t.lon):
            p = pull_in(poly, inner, to_xy([t.lon], [t.lat]))[0]
            s = pick_seed(cells, p, free, SEED_M)
        else:
            s = pick_seed(cells, (centre.x, centre.y), free, 1e9)
            if s is not None:     # the densest free cell anywhere in the unit
                cand = free & (cells.w.values > 0)
                s = int(np.argmax(np.where(cand, cells.w.values, -1)))
        if s is not None:
            free[s] = False
        seeds.append(s)
    vil = vil.copy()
    vsum = vil.pop23.sum()
    f = rural23 / vsum if vsum > 0 else 0
    placed = vil[vil.lon.notna()]
    vxy = pull_in(poly, inner, to_xy(placed.lon.values, placed.lat.values)) if len(placed) \
        else np.zeros((0, 2))
    # In a unit that is all towns (Raiwind, Karachi's districts), every built-up cell is some
    # town's, so a town cut into GHSL pieces may jump to another cluster when the one it
    # started in runs out. Where there are villages, dense cells away from a town are more
    # likely villages (Jhang MC jumped 25 km east onto a cluster of them). A smaller town is
    # a single atom and stays in one piece.
    split = np.nonzero(towns.pop23.values * g26 > TOWN_SPLIT)[0] \
        if rural23 < ALL_TOWN * pops[2023] else []
    owner = grow_towns(cells, seeds, towns.pop23.values, scale, jump=split) if len(towns) \
        else np.full(len(cells), -1)
    # then big villages, on what the towns left
    big = np.nonzero(placed.pop23.values * f >= BIG_VILLAGE)[0]
    grown = {b: len(towns) + n for n, b in enumerate(big)}
    if len(big):
        free = owner == -1
        vseeds = []
        for b in big:
            s = pick_seed(cells, vxy[b], free, SEED_M)
            if s is not None:
                free[s] = False
            vseeds.append(s)
        quotas = np.concatenate([towns.pop23.values, placed.pop23.values[big] * f])
        owner = grow_towns(cells, [None] * len(towns) + vseeds, quotas, scale, owner)
    stem = re.sub(r"\s+(Tehsil|Taluka|Sub-division|Sub-tehsil)$", "", uname, flags=re.I)
    for k, t in enumerate(towns.itertuples()):
        mine = cells[owner == k]
        label = town_label(t.name)
        if len(cu_rows) == 1 and label.lower().endswith(" in " + stem.lower()):
            label = label[:-len(" in " + stem)]        # "Lahore MCorp in Lahore City"
        if t.pop23 * g26 > TOWN_SPLIT and len(mine) > 1:
            x = cap_density(mine.w.values, mine.km2.values, t.pop23)
            for (cx, cy), n in zip(mine[["x", "y"]].values, x):
                add("tpart", label, n, [(cx, cy)], town=k, pop17=None)
            continue
        pts = mine[["x", "y"]].values if len(mine) else (
            [to_xy([t.lon], [t.lat])[0]] if pd.notna(t.lon) else [(centre.x, centre.y)])
        add("town", label, t.pop23, pts, town=k, pop17=t.pop17)
    # --- villages
    if len(placed):
        t = src.transform
        town_cell = {(r, c) for r, c, o in zip(cells.r.values, cells.c.values, owner) if o != -1}
        for n, (p, v) in enumerate(zip(vxy, placed.itertuples())):
            if n in grown:
                mine = cells[owner == grown[n]]
                add("village", title(v.name), v.pop23 * f,
                    mine[["x", "y"]].values if len(mine) else [p], in_town=False)
                continue
            rc = (int((t.f - p[1]) // -t.e), int((p[0] - t.c) // t.a))
            add("village", title(v.name), v.pop23 * f, [p], in_town=rc in town_cell)
    spread = rural23 - (placed.pop23.sum() * f if len(placed) else 0)
    if spread > 0.5:
        rest = cells[(owner == -1) & (cells.w > 0)]
        if not len(rest):
            rest = cells[cells.w > 0]
        if len(rest):
            share = apportion(rest.w.values, int(round(spread)))
            for (cx, cy), n in zip(rest[["x", "y"]].values, share):
                if n > 0:
                    add("spread", "", n, [(cx, cy)])

    # --- grouping, only ever joining atoms whose land touches
    regions, adj, host = atom_regions(poly, atoms)
    guests = {}
    for a in atoms:
        a["w26"] = a["p26"]
    for i, h in enumerate(host):
        if h is not None:
            atoms[h]["w26"] += atoms[i]["p26"]
            guests.setdefault(h, []).append(i)
    groups = []
    for k in sorted({a["town"] for a in atoms if a["kind"] == "tpart"}):
        ti = [i for i, a in enumerate(atoms) if a["kind"] == "tpart" and a["town"] == k]
        tname = atoms[ti[0]]["name"]
        tc = np.average([atoms[i]["xy"] for i in ti], axis=0,
                        weights=[max(atoms[i]["pop23"], 1) for i in ti])
        seen = {}
        for idx in split_connected(atoms, ti, adj, PART_MAX):
            xy = np.average([atoms[i]["xy"] for i in idx], axis=0,
                            weights=[max(atoms[i]["pop23"], 1) for i in idx])
            lab = f"{tname} {compass(xy[0] - tc[0], xy[1] - tc[1])}"
            seen[lab] = seen.get(lab, 0) + 1
            groups.append([lab, idx, seen[lab]])
        for gp in groups:
            if gp[0] in seen and seen[gp[0]] > 1:
                gp[0] = f"{gp[0]} {gp[2]}"
    groups = [(lab, idx) for lab, idx, *_ in groups]
    rest = []
    for i, a in enumerate(atoms):
        if a["kind"] == "tpart" or host[i] is not None:
            continue
        if a["kind"] == "town" and a["p26"] >= TOWN_PART:
            groups.append((a["name"], [i]))
        else:
            rest.append(i)
    if rest:
        rg = split_connected(atoms, rest, adj, PART_MAX)
        # directions from where the rest's people are, not the outline's centre (Liaquat
        # Pur's centre is out in the Cholistan desert)
        mid = np.average([atoms[i]["xy"] for i in rest], axis=0,
                         weights=[max(atoms[i]["pop23"], 1) for i in rest])
        for idx in rg:
            nv = sum(atoms[j]["kind"] == "village" for i in idx for j in [i] + guests.get(i, []))
            tw = sorted((atoms[i] for i in idx if atoms[i]["kind"] == "town"),
                        key=lambda a: -a["pop23"])
            xy = np.average([atoms[i]["xy"] for i in idx], axis=0,
                            weights=[max(atoms[i]["pop23"], 1) for i in idx])
            where = compass(xy[0] - mid[0], xy[1] - mid[1]) if len(rg) > 1 else ""
            more = (f" and {len(tw) - 1} more town{'s' if len(tw) > 2 else ''}"
                    if len(tw) > 1 else "")
            if nv:
                lab = f"{uname} {nv} village{'s' if nv != 1 else ''} {where}"
                if tw:
                    lab += f", with {tw[0]['name']}{more}"
            elif tw:
                lab = f"{tw[0]['name']}{more}"
            else:                      # GHSL only (Azad Kashmir)
                lab = f"{uname} {where}"
            groups.append((re.sub(r"\s+,", ",", re.sub(r"\s+", " ", lab)).strip(), idx))

    def gpop(idx):
        return sum(atoms[i]["w26"] for i in idx)

    def gxy(idx):
        return np.average([atoms[i]["xy"] for i in idx], axis=0,
                          weights=[max(atoms[i]["pop23"], 1) for i in idx])
    while len(groups) > 1:
        small = min(range(len(groups)), key=lambda k: gpop(groups[k][1]))
        if gpop(groups[small][1]) >= MERGE_UNDER:
            break
        lab, idx = groups.pop(small)
        c = gxy(idx)
        mine = {j for i in idx for j in adj[i]}
        touch = [k for k in range(len(groups)) if mine.intersection(groups[k][1])]
        near = min(touch or range(len(groups)), key=lambda k: np.hypot(*(gxy(groups[k][1]) - c)))
        nl, ni = groups[near]
        groups[near] = (nl if lab.startswith(uname) else f"{nl}, with {lab}", ni + idx)
    # villages inside a town's cells go with their host
    where = {i: k for k, (_, idx) in enumerate(groups) for i in idx}
    for i, h in enumerate(host):
        if h is not None:
            groups[where[h]][1].append(i)
    if len(groups) == 1:
        return None, atoms, groups, None
    # two parts with one name get numbers
    count = {}
    for lab, _ in groups:
        count[lab] = count.get(lab, 0) + 1
    seen = {}
    for k, (lab, idx) in enumerate(groups):
        if count[lab] > 1:
            seen[lab] = seen.get(lab, 0) + 1
            groups[k] = (f"{lab} {seen[lab]}", idx)
    part_of = {i: k for k, (lab, idx) in enumerate(groups) for i in idx}
    geoms = {}
    for k, (_, idx) in enumerate(groups):
        land = [regions[i] for i in idx if regions[i] is not None]
        if land:
            geoms[k] = shapely.union_all(land)
    geoms = tidy_pieces(geoms)

    # --- years
    # A town's own 2017 count is used where its 2017-23 growth is plausible; Table 2's
    # 2017 column is on the 2017 limits for some (Rawalpindi MCorp doubles, 12% a year;
    # Faisal Cantonment falls by half), and those share the rest's rate instead.
    p23 = np.array([sum(atoms[i]["pop23"] for i in idx) for _, idx in groups])
    a23 = np.array([a["pop23"] for a in atoms])
    ok17 = {}
    for k, t in enumerate(towns.itertuples()):
        if pd.notna(t.pop17) and t.pop17 > 0:
            rate = (t.pop23 / t.pop17) ** (1 / 6) - 1
            if TOWN_RATE[0] <= rate <= TOWN_RATE[1]:
                ok17[k] = t.pop17
    known = np.array([a["kind"] in ("town", "tpart") and a["town"] in ok17 for a in atoms])
    t23 = {k: a23[[i for i, a in enumerate(atoms) if a.get("town") == k]].sum() for k in ok17}
    rural17 = pops[2017] - sum(ok17.values())
    pool23 = a23[~known].sum()
    a17 = np.zeros(len(atoms))
    for i, a in enumerate(atoms):
        if known[i]:
            a17[i] = ok17[a["town"]] * a["pop23"] / max(t23[a["town"]], 1)
        elif pool23 > 0:
            a17[i] = max(rural17, 0) * a["pop23"] / pool23
    ratio = rural17 / pool23 if pool23 > 0 else 1.0
    if rural17 < 0 or not 0.5 <= ratio <= 1.3:
        log(f"{code}: 2017 split by 2023 shares (2017 rest {rural17:,.0f} on 2023's "
            f"{pool23:,.0f})")
        a17 = a23.copy()
    p17 = np.array([a17[idx].sum() for _, idx in groups])
    per_year = {2023: apportion(p23, pops[2023]), 2017: apportion(p17, pops[2017])}
    return geoms, atoms, groups, per_year


def write_gpkg(g, path):
    tmp = path + ".part.gpkg"
    if os.path.exists(tmp):
        os.remove(tmp)
    g.to_file(tmp, driver="GPKG")
    os.replace(tmp, path)


def build(l3_rows):
    """l3_rows: [(code, 3, year, pop)]. Writes OUT_GPKG and OUT_PARTS; returns level-4 rows."""
    import rasterio
    need = [os.path.join(DATA, f) for f in ("rural_points.csv", "urban_points.csv")]
    if not all(os.path.exists(p) for p in need) or not os.path.exists(GHSL):
        log("inputs missing (run localities.py and geocode.py) - skipped")
        return []
    pops = {}
    for code, _, year, pop in l3_rows:
        pops.setdefault(code, {})[year] = pop
    cu, r, u, g = inputs()
    gp = g.to_crs(CRS)
    big = sorted(c for c, p in pops.items() if straight(p, SPLIT_YEAR) > SPLIT_OVER)
    recs, rows, lines, split = [], [], [], {}
    with rasterio.open(GHSL) as src:
        for code in big:
            poly = shapely.make_valid(gp.loc[code].geometry)
            uname = unit_label(g.loc[code, "name"])
            geoms, atoms, groups, per_year = split_unit(
                code, poly, uname, pops[code], cu[cu.adm3 == code], r[r.adm3 == code],
                u[u.adm3 == code], src)
            if geoms is None:
                log(f"{code} {uname}: one part only, carried whole")
                continue
            split[code] = True
            for k, (lab, idx) in enumerate(groups):
                pc = f"{code}-{k + 1:02d}"
                recs.append(dict(code=pc, name=lab, parent=code, group=g.loc[code, "group"],
                                 geometry=geoms.get(k)))
                for y in (2017, 2023):
                    rows.append((pc, 4, y, int(per_year[y][k])))
                for i in idx:
                    a = atoms[i]
                    lines.append(dict(part=pc, part_name=lab, kind=a["kind"], name=a["name"],
                                      pop2023=round(a["pop23"], 1)))
            s26 = sorted(straight({y: per_year[y][k] for y in (2017, 2023)}, SPLIT_YEAR)
                         for k in range(len(groups)))
            log(f"{code} {uname}: {len(groups)} parts, {s26[0] / 1e6:.2f}-{s26[-1] / 1e6:.2f}M "
                f"in {SPLIT_YEAR}")
    for code, row in gp.iterrows():
        if code in split:
            continue
        recs.append(dict(code=f"{code}-00", name=row["name"], parent=code, group=row["group"],
                         geometry=row.geometry))
        for y, p in sorted(pops.get(code, {}).items()):
            rows.append((f"{code}-00", 4, y, p))
    out = gpd.GeoDataFrame(recs, geometry="geometry", crs=CRS)
    empty = out[out.geometry.isna() | out.geometry.is_empty]
    if len(empty):
        log(f"WARNING {len(empty)} level-4 units with no outline: {list(empty.code)[:10]}")
    write_gpkg(out.to_crs(4326), OUT_GPKG)
    pd.DataFrame(lines).to_csv(OUT_PARTS, index=False, encoding="utf-8")
    log(f"{len(out)} units ({len(split)} tehsils split) -> {os.path.basename(OUT_GPKG)}")
    return rows


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    path = os.path.join(DATA, "population.csv")
    df = pd.read_csv(path, dtype={"code": str})
    l3 = [(c, 3, int(y), int(p)) for c, y, p in
          df[df.level == 3][["code", "year", "pop"]].itertuples(index=False)]
    rows = build(l3)
    if rows:
        new = pd.DataFrame(rows, columns=["code", "level", "year", "pop"])
        out = pd.concat([df[df.level != 4], new]).sort_values(["level", "code", "year"])
        tmp = path + ".tmp"
        out.to_csv(tmp, index=False)
        os.replace(tmp, path)
        for y in (2017, 2023):
            a = new[new.year == y]["pop"].sum()
            b = df[(df.level == 3) & (df.year == y)]["pop"].sum()
            print(f"  level 4 {y}: {a:,} (level 3 {b:,})")
        print(f"wrote {path}")
