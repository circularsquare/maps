"""Iran level 4: the districts (level 3) with every district over 700,000 in 2024 split into parts.

    C:\\Python39\\python.exe helper1m\\scripts\\iran\\city_regions.py   OSM regions -> city_regions.gpkg
    C:\\Python39\\python.exe helper1m\\scripts\\iran\\level4.py         this; rewrites level 4 in
                                                                   population.csv
    C:\\Python39\\python.exe helper1m\\scripts\\build_country.py iran

fetch.py runs this too, after levels 1-3. Writes
  data/iran/level4.gpkg         one polygon per level-4 unit (code, name, name_cn, parent, group)
  data/iran/level4_parts.csv    every atom behind each part (region, town, GHSL cell) and its count
and returns the level-4 population rows. SPLITTING.md has the method this follows.

Units and codes
  A district at or under SPLIT_OVER in 2024 is carried whole, code = level-3 code + "-00". Each
  one over is replaced by parts, code + "-01", "-02", ..., parent = the level-3 code. 700,000 is
  her number (2026-11-29). The 15 over are each one big city and its surroundings.

What a part is made of (atoms), counts from the 1395 (2016) census
  City regions: the census counts every zoned city by zone (mantaqe), and the zones are the
      municipal regions with the same numbers. Outlines: OpenStreetMap admin_level 9 polygons
      (city_regions.py), the regions mostly inside the city's OSM polygon. Tehran (22), Mashhad
      (13, with Samen), Isfahan (15), Qom (8) and Kermanshah (8): one outline per census zone,
      same numbers. Shiraz: 11 regions in OSM against the census's 10 zones (region 11 was cut
      from 1, 3, 6 and 7 later); OSM's population tags on the 11 are the 1395 count re-tabulated
      on them (they sum to the census city total within 2 people), so those are used. Karaj: OSM
      has regions 1-10, the census zones 1, 2 and 4-12; the regions with a zone of their number
      take its count, and zones 11 and 12 (169,809) go on OSM's region 3 (it has no zone).
      A region reaching outside the district (Isfahan's 13: OSM's 2026 district lines cut it)
      keeps its whole count on the part inside, since the census puts all of it here.
  A region over SPLIT_OVER on its own (Tehran 2, 4, 5) is cut into its sub-regions (nahiye,
      admin_level 10) where OSM has them, else GHSL cells, its count shared by GHSL 2025.
  A city with no region outlines in OSM (Tabriz, Ahvaz, Urmia, Shahriar, Rasht, Yazd,
      Zahedan, Bandar Abbas) is cut into GHSL 2025 1 km cells inside its OSM city polygon, its
      census count shared by GHSL (at most GHSL_CAP people per km2). Their zone counts are
      known but have nowhere to go.
  Other towns in the district: their OSM city polygon (admin_level 7/8, matched by name) with
      their census count.
  The rest of the district (villages, towns with no OSM polygon such as Sadra, the nomads'
      share): its people, district total minus the above, spread over the rest of the land by
      GHSL, in 1 km cells.
Grouping (as Pakistan's level4.py, only ever joining atoms whose land touches)
  The atoms of a region that is split are grouped among themselves. The whole regions, towns
  and city cells are bisected at the population median across their longer axis, each half
  flooded through touching atoms, until a group is at most PART_MAX in 2024. Regions and towns
  are never cut. Then the rest cells go to the nearest group through touching land, so each
  part takes the countryside beside it (bisecting the countryside with the city cut Tabriz into
  north-south strips across the hills); a group that this puts over PART_MAX is bisected again.
  Groups under MERGE_UNDER join the touching group with the fewest people. A piece of a part
  still apart goes to the part it shares the longest edge with (land only, people stay).
Years
  Each part's share is its 2016 count (census zones and towns, GHSL shares for cells), and the
  district's own figure in 2011, 2016 and 2024 is apportioned by those shares (largest
  remainder). So parts sum exactly to their district in every year, and every part of a
  district moves at the district's rate; nothing below the district has its own 2011 or 2024.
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import census  # noqa: E402
from census import fold  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DATA = os.path.join(REPO, "helper1m", "data", "iran")
GHSL = os.path.join(REPO, "trainworld", "data", "raw", "worldplan",
                    "GHS_POP_E2025_GLOBE_R2023A_54009_1000_V1_0.tif")
REGIONS = os.path.join(DATA, "city_regions.gpkg")
OUT_GPKG = os.path.join(DATA, "level4.gpkg")
OUT_PARTS = os.path.join(DATA, "level4_parts.csv")
OUT_REGIONS = os.path.join(DATA, "level4_regions.csv")   # each region: count against GHSL
CRS = "ESRI:54009"          # GHSL's Mollweide, metres, equal-area

SPLIT_OVER = 700_000        # a district over this in SPLIT_YEAR is split
SPLIT_YEAR = 2024
PART_MAX = 650_000          # bisect a group again while it is over this (SPLIT_YEAR); under
                            # the 700,000 line so a part stays under it for a few years more
MERGE_UNDER = 120_000       # a group smaller than this joins a touching group
GHSL_CAP = 100_000          # people per km2, at most, in a city cell (as India, Pakistan)
RURAL_NAMED = 0.15          # a part with this share of rest-of-district people says "villages"

DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
FA_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")

# The big city of each split district, in English (the 1395 census name in Persian)
CITY_EN = {
    "تهران": "Tehran", "مشهد": "Mashhad", "اصفهان": "Isfahan", "کرج": "Karaj",
    "شیراز": "Shiraz", "تبریز": "Tabriz", "قم": "Qom", "اهواز": "Ahvaz",
    "کرمانشاه": "Kermanshah", "ارومیه": "Urmia", "شهریار": "Shahriar", "رشت": "Rasht",
    "یزد": "Yazd", "زاهدان": "Zahedan", "بندرعباس": "Bandar Abbas",
}
# Other towns in those districts (census name, folded) in English
TOWN_EN = {
    "قهجاورستان": "Qahjavarestan", "بهارستان": "Baharestan", "زیار": "Ziar",
    "ماهدشت": "Mahdasht", "کمالشهر": "Kamalshahr", "محمدشهر": "Mohammadshahr",
    "گرمدره": "Garmdareh", "شهرصدرا": "Sadra", "داریان": "Darian", "باسمنج": "Basmenj",
    "سردرود": "Sardrud", "قنوات": "Qanavat", "الهایی": "Elahiyeh", "صباشهر": "Sabashahr",
    "وحیدیه": "Vahidiyeh", "شاهدشهر": "Shahedshahr", "فردوسیه": "Ferdowsiyeh",
    "باغستان": "Baghestan", "اندیشه": "Andisheh", "شاهدیه": "Shahediyeh", "حمیدیا": "Hamidiya",
    "تازیانپایین": "Tazian-e Pain",
}
REGION_WORD_EN = {"ثامن": "Samen"}


def log(*a):
    print("  level 4:", *a)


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
    the others in proportion; the total is always kept."""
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
            x += spare * x / x.sum()
            break
        x[free] += spare * x[free] / x[free].sum()
    return x


def compass(dx, dy, near=1500):
    if dx * dx + dy * dy < near * near:
        return "central"
    a = (np.degrees(np.arctan2(dx, dy)) + 360) % 360
    return ["north", "northeast", "east", "southeast", "south", "southwest", "west",
            "northwest"][int((a + 22.5) // 45) % 8]


def zone_key(name, city):
    """A census zone's region key: its number ('1'..'22'), or the word left once the city's
    name is taken off ('ثامن' for Mashhad's Samen region)."""
    s = fold(name).translate(DIGITS)
    m = re.search(r"(\d+)$", s.rstrip("-"))
    if m:
        return str(int(m.group(1)))
    return s.replace(fold(city), "", 1) or s


def region_key(name):
    """An OSM region's key from its name ('منطقه ۴ شهر تهران' -> '4', 'منطقه ثامن' -> 'ثامن')."""
    s = str(name).translate(DIGITS)
    m = re.search(r"منطقه\s*(\d+)", s)
    if m:
        return str(int(m.group(1)))
    m = re.search(r"منطقه\s*(\S+)", s)
    return fold(m.group(1)) if m else None


# ---- connected grouping (as Pakistan's level4.py) ---------------------------------------

def components(idx, adj):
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
    """Recursive bisection of the connected atoms idx by population across the longer axis,
    until each group is at most limit (or one atom). One half is flooded from the low end of
    the axis through touching atoms until it holds half the people; bits of the other half
    cut off from its main piece join the first."""
    pop = {i: atoms[i]["w"] for i in idx}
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
            break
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


def adjacency(geoms):
    """adj[i]: atoms whose land shares a line (over 1 m) with i's. Pieces touching nothing
    are tied to the nearest atom so the graph is connected."""
    n = len(geoms)
    adj = [set() for _ in range(n)]
    arr = np.array(geoms, dtype=object)
    tree = shapely.STRtree(arr)
    pa, pb = tree.query(arr, predicate="intersects")
    keep = pa < pb
    pa, pb = pa[keep], pb[keep]
    if len(pa):
        shared = shapely.length(shapely.intersection(shapely.boundary(arr[pa]),
                                                     shapely.boundary(arr[pb])))
        for a, b, s in zip(pa, pb, shared):
            if s > 1:
                adj[a].add(int(b))
                adj[b].add(int(a))
    comps = components(range(n), adj)
    while len(comps) > 1:
        comps.sort(key=len)
        c = comps.pop(0)
        others = [i for k in comps for i in k]
        d = shapely.distance(arr[c][:, None], arr[others][None, :])
        a, b = np.unravel_index(int(np.argmin(d)), d.shape)
        adj[c[a]].add(others[b])
        adj[others[b]].add(c[a])
        comps = components(range(n), adj)
    return adj


def tidy_pieces(geoms, people):
    """A part still in pieces keeps the piece with the most people (people[k]: (x, y, n) of its
    atoms); every other piece goes to the part it shares the longest edge with (land only,
    people stay). A piece touching no other part (a bit of a district in pieces) stays.
    Keeping the largest piece instead gave Mashhad Region 4's land away and kept an empty
    exclave of the district tied to it."""
    for k in list(geoms):
        pts = people.get(k, [])

        def held(p):
            return sum(n for x, y, n in pts if p.covers(shapely.Point(x, y)))
        pieces = [p for p in getattr(geoms[k], "geoms", [geoms[k]]) if p.geom_type == "Polygon"]
        pieces = sorted(pieces, key=lambda p: (-held(p), -p.area)) if len(pieces) > 1 else pieces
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


def close_gaps(g, m=3.0, hole=50_000):
    """Hairline gaps where OSM region lines, town lines and GHSL cells nearly meet drew as
    stray strokes inside a part: close gaps under 2*m wide and drop holes under `hole` m2."""
    g = shapely.make_valid(g.buffer(m, join_style="mitre").buffer(-m, join_style="mitre"))
    out = []
    for p in polys(g):
        out.append(shapely.Polygon(p.exterior, [r for r in p.interiors
                                                if shapely.Polygon(r).area >= hole]))
    return shapely.union_all(out) if out else g


# ---- inputs ------------------------------------------------------------------------------

def ghsl_cells(src, poly):
    """GHSL cells meeting poly: GeoDataFrame-like DataFrame with geometry (the part of the cell
    inside poly), w (GHSL people in that part) and km2."""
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
    d = pd.DataFrame(dict(geometry=inside, w=arr[rr[keep], cc[keep]] * frac, km2=frac))
    return d[d.km2 > 1e-4].reset_index(drop=True)


def ghsl_sum(src, geoms):
    """GHSL people on each geometry (cells shared by area)."""
    return np.array([ghsl_cells(src, g).w.sum() if not g.is_empty else 0.0 for g in geoms])


def polys(g):
    """Polygon pieces of a geometry, dropping lines and points left by an overlay."""
    out = []
    for p in getattr(g, "geoms", [g]):
        if p.geom_type == "Polygon" and p.area > 1:
            out.append(p)
        elif p.geom_type in ("MultiPolygon", "GeometryCollection"):
            out += polys(p)
    return out


def clean(g):
    ps = polys(shapely.make_valid(g)) if g is not None and not g.is_empty else []
    return shapely.union_all(ps) if ps else shapely.Polygon()


def inputs():
    g = gpd.read_file(os.path.join(DATA, "boundaries", "adm3.gpkg")).set_index("code")
    units = pd.read_csv(os.path.join(DATA, "bakhsh_units.csv"), dtype=str).set_index("code")
    admin = gpd.read_file(os.path.join(DATA, "osm_admin.gpkg"))
    admin = admin[admin.admin_level.isin(["7", "8"])].copy()
    admin["key"] = admin["name"].fillna("").map(lambda s: fold(re.sub(r"^شهر\s+", "", s)))
    regs = gpd.read_file(REGIONS)
    return g, units, admin.to_crs(CRS), regs.to_crs(CRS)


# ---- one district ------------------------------------------------------------------------

def split_district(code, poly, pops, sci, rows95, admin, regs, src):
    """Returns (geoms {k: geometry}, groups [(name, name_cn, [atom idx])], atoms, shares,
    notes) for one district."""
    g24 = pops[SPLIT_YEAR] / pops[2016]
    cities = [r for r in rows95 if r["kind"] == "city"]
    zones = [r for r in rows95 if r["kind"] == "zone"]
    settled = sum(r["pop"] or 0 for r in rows95 if r["kind"] in ("city", "dehestan"))
    main = max(cities, key=lambda r: r["pop"])
    city_fa = main["name"]
    city = {fold(k): v for k, v in CITY_EN.items()}.get(fold(city_fa))
    if city is None:
        raise ValueError(f"{code}: no English name for {city_fa}")
    zone_pop = {zone_key(z["name"], city_fa): z["pop"] for z in zones if z["zone"] == main["unit"]}
    shapely.prepare(poly)
    atoms = []
    claimed = shapely.Polygon()
    notes = {"city": city, "city_fa": city_fa}

    def add(kind, geom, pop16, **kw):
        geom = clean(geom.intersection(poly).difference(claimed))
        if geom.is_empty:
            return None
        c = geom.representative_point() if kw.get("ghsl_xy") is None else kw.pop("ghsl_xy")
        atoms.append(dict(kind=kind, geom=geom, pop16=float(pop16),
                          xy=np.array([c.x, c.y]), **kw))
        return geom

    # --- the city's regions
    city_poly = admin[(admin.key == fold(city_fa)) & admin.intersects(poly)]
    city_poly = shapely.union_all(city_poly.geometry.values) if len(city_poly) else None
    cand = regs[(regs.admin_level == "9") & regs["name"].fillna("").str.contains("منطقه")]
    if city_poly is not None:
        # regions of this city: mostly inside its city polygon. A region may reach outside the
        # district (Isfahan's 13: OSM's district lines of 2026 cut it), and its whole count
        # goes on the part inside: the census puts all its people in this district.
        cand = cand[cand.intersects(city_poly) & cand.intersects(poly)]
        cand = cand[cand.geometry.intersection(city_poly.buffer(500)).area > 0.5 * cand.area].copy()
    else:
        cand = cand.iloc[:0].copy()
    cand["key"] = cand["name"].map(region_key)
    cand = cand[cand.key.notna() & ~cand.key.duplicated(keep=False)]
    city_pop = main["pop"]
    source = None
    unplaced = 0            # census zone people with no region outline: to the rest
    both = set(cand.key) & set(zone_pop)
    if len(cand) and set(cand.key) == set(zone_pop):
        cand["count"] = cand.key.map(zone_pop)
        source = "census zones"
    elif len(cand) >= 2 and cand.population.notna().all() and pd.to_numeric(
            cand.population.str.replace(",", ""), errors="coerce").notna().all() and abs(
            pd.to_numeric(cand.population.str.replace(",", "")).sum() - city_pop) \
            <= 0.005 * city_pop:
        # Shiraz: 11 regions against 10 census zones, OSM's tags the 1395 count on the 11
        cand["count"] = pd.to_numeric(cand.population.str.replace(",", "")).values
        source = "OSM population tags (1395 count on today's regions)"
    elif len(cand) >= 2 and len(both) >= 0.6 * len(cand):
        # most numbers agree (Karaj: OSM 1-10, census 1, 2, 4-12): those regions take their
        # zone's count; the zones with no outline are shared by GHSL over the regions with
        # no zone, or go to the rest of the district if there are none
        gh = ghsl_sum(src, cand.geometry.values)
        cand["count"] = cand.key.map(zone_pop).astype(float)
        spare = sum(v for k, v in zone_pop.items() if k not in both)
        free = cand.key.map(lambda k: k not in both).values
        if free.any():
            cand.loc[free, "count"] = apportion(gh[free], spare)
        else:
            unplaced = spare
        source = (f"census zones for {len(both)} regions; zones "
                  f"{sorted(set(zone_pop) - both, key=str)} ({spare:,}) by GHSL over regions "
                  f"{sorted(set(cand.key) - both, key=str)}")
    if source is None and len(cand) >= 2:
        cov = shapely.union_all(cand.geometry.values).intersection(city_poly).area / city_poly.area
        if cov > 0.9:
            gh = ghsl_sum(src, cand.geometry.values)
            cand["count"] = apportion(gh, city_pop)
            source = (f"GHSL on {len(cand)} OSM regions (census has {len(zone_pop)} zones, "
                      "numbers differ)")
    notes["regions"] = source
    notes["n_regions"] = len(cand) if source else 0
    notes["n_zones"] = len(zone_pop)
    notes["region_rows"] = []
    if source:
        gh_in = ghsl_sum(src, [clean(x.intersection(poly)) for x in cand.geometry])
        gh_all = ghsl_sum(src, cand.geometry.values)
        scale = cand["count"].sum() / max(gh_all.sum(), 1)
        for r, a, b in zip(cand.itertuples(), gh_in, gh_all):
            notes["region_rows"].append(dict(
                key=r.key, osm_id=r.osm_id, km2=round(r.geometry.area / 1e6, 2),
                count2016=int(r.count), ghsl_scaled=round(b * scale),
                ratio=round(r.count / max(b * scale, 1), 2),
                ghsl_in_district=round(a / max(b, 1), 2)))
        cand = cand.sort_values("key", key=lambda s: s.map(lambda k: (0, int(k)) if k.isdigit()
                                                            else (1, k)))
        sub = regs[regs.admin_level == "10"]
        for r in cand.itertuples():
            if r.count * g24 > SPLIT_OVER:
                # a region over the line on its own: its nahiye, sharing its count by GHSL
                inner = sub[sub.intersects(r.geometry)]
                inner = inner[inner.geometry.intersection(r.geometry).area > 0.5 * inner.area]
                pieces = [clean(x.intersection(r.geometry)) for x in inner.geometry]
                cover = shapely.union_all(pieces).area / r.geometry.area if pieces else 0
                if cover > 0.95:
                    names = list(inner["name"])
                    rest = clean(r.geometry.difference(shapely.union_all(pieces)))
                else:
                    cells = ghsl_cells(src, clean(r.geometry.intersection(poly)))
                    pieces, names, rest = list(cells.geometry), [""] * len(cells), None
                gh = ghsl_sum(src, pieces)
                share = cap_density(gh, [p.area / 1e6 for p in pieces], r.count)
                for p, n, s in zip(pieces, names, share):
                    add("sub", p, s, region=r.key, sub=n, ghsl_xy=None)
                if rest is not None and not rest.is_empty and len(atoms):
                    atoms[-1]["geom"] = clean(shapely.union_all([atoms[-1]["geom"],
                                                                 rest.intersection(poly)]))
                notes.setdefault("subs", []).append(
                    (r.key, "nahiye" if cover > 0.95 else "GHSL cells", len(pieces)))
            else:
                add("region", r.geometry, r.count, region=r.key)
            claimed = shapely.union_all([claimed, r.geometry])
    matched = city_pop - unplaced if source else 0
    # --- other towns, on their OSM city polygons
    towns_en = []
    for c in sorted(cities, key=lambda r: -r["pop"]):
        if c is main:
            continue
        hit = admin[(admin.key == fold(c["name"])) & admin.intersects(poly)]
        if not len(hit):
            continue
        tp = shapely.union_all(hit.geometry.values)
        en = TOWN_EN.get(fold(c["name"]), c["name"])
        if add("town", tp, c["pop"], name=en) is not None:
            claimed = shapely.union_all([claimed, tp])
            matched += c["pop"]
            towns_en.append(en)
    # --- the city cut into GHSL cells where it has no regions
    if not source:
        if city_poly is None:
            raise ValueError(f"{code}: {city_fa} has no OSM polygon")
        land = clean(city_poly.intersection(poly).difference(claimed))
        cells = ghsl_cells(src, land)
        share = cap_density(cells.w.values, cells.km2.values, city_pop)
        for p, s in zip(cells.geometry, share):
            add("ccell", p, s)
        claimed = shapely.union_all([claimed, land])
        matched += city_pop
    # --- the rest of the district, by GHSL
    rest_pop = settled - matched
    if rest_pop < 0:
        log(f"{code}: towns and regions hold {-rest_pop:,} more than the district; rest 0")
        rest_pop = 0
    land = clean(poly.difference(claimed))
    if not land.is_empty:
        cells = ghsl_cells(src, land)
        pieces, w = [], []
        for p, x in zip(cells.geometry, cells.w.values):
            ps = polys(p)
            tot = sum(q.area for q in ps)
            for q in ps:
                pieces.append(q)
                w.append(x * q.area / tot if tot else 0)
        share = apportion(w, rest_pop) if sum(w) > 0 else apportion([q.area for q in pieces],
                                                                     rest_pop)
        for q, s in zip(pieces, share):
            add("rest", q, s)
    notes["rest"] = rest_pop
    notes["settled"] = settled
    for a in atoms:
        a["w"] = a["pop16"] * g24

    # --- grouping
    geoms_ = [a["geom"] for a in atoms]
    adj = adjacency(geoms_)
    groups = []
    for key in sorted({a["region"] for a in atoms if a["kind"] == "sub"}, key=str):
        idx = [i for i, a in enumerate(atoms) if a["kind"] == "sub" and a["region"] == key]
        for part in split_connected(atoms, idx, adj, PART_MAX):
            groups.append(part)
    # The city and its towns are grouped first; the rest of the district's land then goes to
    # the nearest group through touching land, so each part gets the wedge of countryside
    # beside it. (Bisecting the rest together with the city cut Tabriz into north-south
    # strips running out over the empty hills.)
    core = [i for i, a in enumerate(atoms) if a["kind"] not in ("sub", "rest")]
    groups += split_connected(atoms, core, adj, PART_MAX) if core else []
    rest = [i for i, a in enumerate(atoms) if a["kind"] == "rest"]
    if rest and groups:
        label = {i: k for k, idx in enumerate(groups) for i in idx}
        dist = {i: 0.0 for i in label}
        heap = [(0.0, i) for i in label]
        heapq.heapify(heap)
        while heap:
            d, i = heapq.heappop(heap)
            if d > dist.get(i, np.inf):
                continue
            for j in adj[i]:
                if atoms[j]["kind"] != "rest":
                    continue
                nd = d + float(np.hypot(*(atoms[i]["xy"] - atoms[j]["xy"])))
                if nd < dist.get(j, np.inf):
                    dist[j] = nd
                    label[j] = label[i]
                    heapq.heappush(heap, (nd, j))
        for i in rest:
            groups[label[i]].append(i)
        # a group the countryside took over the line is bisected again, rest and all
        over = [k for k, idx in enumerate(groups) if sum(atoms[i]["w"] for i in idx) > PART_MAX
                and any(atoms[i]["kind"] == "rest" for i in idx)
                and any(atoms[i]["kind"] != "rest" for i in idx) and len(idx) > 1]
        for k in sorted(over, reverse=True):
            idx = groups.pop(k)
            groups += split_connected(atoms, idx, adj, PART_MAX)
    elif rest:
        groups += split_connected(atoms, rest, adj, PART_MAX)

    def gpop(idx):
        return sum(atoms[i]["w"] for i in idx)
    while len(groups) > 1:
        small = min(range(len(groups)), key=lambda k: gpop(groups[k]))
        if gpop(groups[small]) >= MERGE_UNDER:
            break
        idx = groups.pop(small)
        mine = {j for i in idx for j in adj[i]}
        touch = [k for k in range(len(groups)) if mine.intersection(groups[k])]
        if touch:
            # the touching group with the fewest people, so no group goes far over the line
            k = min(touch, key=lambda k: gpop(groups[k]))
        else:
            # land apart from everything (an exclave of the district): the nearest group
            here = shapely.union_all([atoms[i]["geom"] for i in idx])
            k = min(range(len(groups)), key=lambda k: shapely.distance(
                here, shapely.union_all([atoms[i]["geom"] for i in groups[k]])))
        groups[k] = groups[k] + idx
    geoms = {k: shapely.union_all([atoms[i]["geom"] for i in idx]) for k, idx in enumerate(groups)}
    people = {k: [(*atoms[i]["geom"].representative_point().coords[0], atoms[i]["pop16"])
                  for i in idx] for k, idx in enumerate(groups)}
    geoms = tidy_pieces(geoms, people)
    geoms = {k: close_gaps(g) for k, g in geoms.items()}
    named = name_groups(atoms, groups, city, city_fa, poly)
    shares = np.array([sum(atoms[i]["pop16"] for i in idx) for idx in groups])
    return geoms, named, atoms, shares, notes


def join_list(xs):
    xs = list(xs)
    if len(xs) == 1:
        return xs[0]
    return ", ".join(xs[:-1]) + " and " + xs[-1]


def name_groups(atoms, groups, city, city_fa, poly):
    """Plain names: 'Tehran Region 5', 'Tehran Regions 9 and 10', 'Tehran Region 4 north',
    'Rasht north', 'Andisheh and Baghestan', 'Villages around Mashhad north', with ', with
    X' for towns and villages joined to a city part."""
    def centre(idx):
        w = np.array([max(atoms[i]["pop16"], 1) for i in idx])
        return np.average([atoms[i]["xy"] for i in idx], axis=0, weights=w)
    allc = [i for i, a in enumerate(atoms) if a["kind"] == "ccell"]
    cc = centre(allc) if allc else None
    ccell_groups = sum(any(atoms[i]["kind"] == "ccell" for i in idx) for idx in groups)
    # direction of each city-cell group from the city's centre; two groups to the same side
    # are told apart by where they lie from each other ('east' twice -> northeast, southeast)
    cdir = {}
    for gi, idx in enumerate(groups):
        mine = [i for i in idx if atoms[i]["kind"] == "ccell"]
        if mine and ccell_groups > 1:
            d = centre(mine) - cc
            cdir[gi] = [compass(d[0], d[1], near=800 if ccell_groups > 3 else 0), centre(mine)]
    for lab in set(v[0] for v in cdir.values()):
        same = [gi for gi, v in cdir.items() if v[0] == lab]
        if len(same) != 2 or lab not in ("north", "south", "east", "west"):
            continue
        a, b = (cdir[gi][1] for gi in same)
        if lab in ("east", "west"):
            hi = same[0] if a[1] > b[1] else same[1]
            for gi in same:
                cdir[gi][0] = ("north" if gi == hi else "south") + lab
        else:
            hi = same[0] if a[0] > b[0] else same[1]
            for gi in same:
                cdir[gi][0] = lab + ("east" if gi == hi else "west")
    rural_groups = []
    out = []
    for gi, idx in enumerate(groups):
        kinds = [atoms[i]["kind"] for i in idx]
        pop = sum(atoms[i]["pop16"] for i in idx)
        regs = sorted({atoms[i]["region"] for i in idx if atoms[i]["kind"] == "region"},
                      key=lambda k: (0, int(k)) if k.isdigit() else (1, k))
        subs = sorted({atoms[i]["region"] for i in idx if atoms[i]["kind"] == "sub"}, key=str)
        towns = [atoms[i]["name"] for i in sorted(
            (i for i in idx if atoms[i]["kind"] == "town"), key=lambda i: -atoms[i]["pop16"])]
        rural = sum(atoms[i]["pop16"] for i in idx if atoms[i]["kind"] == "rest")
        head, head_cn = [], []
        if regs:
            labs = [REGION_WORD_EN.get(k, k) for k in regs]
            head.append(f"{city} Region{'s' if len(labs) > 1 else ''} {join_list(labs)}")
            head_cn.append(f"{city_fa} منطقه {' و '.join(regs)}")
        for key in subs:
            sidx = [i for i, a in enumerate(atoms) if a["kind"] == "sub" and a["region"] == key]
            mine = [i for i in idx if atoms[i]["kind"] == "sub" and atoms[i]["region"] == key]
            d = centre(mine) - centre(sidx)
            head.append(f"{city} Region {key} {compass(d[0], d[1])}")
            head_cn.append(f"{city_fa} منطقه {key}")
        if "ccell" in kinds:
            if ccell_groups > 1:
                # with two or three parts every one is to one side; from four, one may be central
                head.append(f"{city} {cdir[gi][0]}")
            else:
                head.append(city)
            head_cn.append(city_fa)
        extra = list(towns) if len(towns) <= 3 else towns[:2] + [f"{len(towns) - 2} more towns"]
        if head and rural >= RURAL_NAMED * pop:
            extra.append("nearby villages")
        if not head and towns:
            head, extra = [join_list(towns)], (["nearby villages"]
                                               if rural >= RURAL_NAMED * pop else [])
        if not head:
            rural_groups.append(len(out))
            head = [f"Villages around {city}"]
            extra = []
        name = " and ".join(head) if len(head) <= 2 else ", ".join(head)
        if extra:
            name += f", with {join_list(extra)}"
        cn = ("، ".join(head_cn) or f"روستاهای اطراف {city_fa}").translate(FA_DIGITS)
        out.append([name, cn, idx])
    if len(rural_groups) > 1:
        allr = [i for k in rural_groups for i in out[k][2]]
        rc = centre(allr)
        for k in rural_groups:
            d = centre(out[k][2]) - rc
            out[k][0] += f" {compass(d[0], d[1], near=3000)}"
    # one name twice gets numbers
    seen, count = {}, {}
    for o in out:
        count[o[0]] = count.get(o[0], 0) + 1
    for o in out:
        if count[o[0]] > 1:
            seen[o[0]] = seen.get(o[0], 0) + 1
            o[0] = f"{o[0]} {seen[o[0]]}"
    return [tuple(o) for o in out]


def write_gpkg(g, path):
    tmp = path + ".part.gpkg"
    if os.path.exists(tmp):
        os.remove(tmp)
    g.to_file(tmp, driver="GPKG")
    os.replace(tmp, path)


def build(l3_rows):
    """l3_rows: [(code, 3, year, pop)]. Writes OUT_GPKG and OUT_PARTS; returns level-4 rows."""
    import rasterio
    if not os.path.exists(REGIONS) or not os.path.exists(GHSL):
        log("inputs missing (run city_regions.py; GHSL) - skipped")
        return []
    pops = {}
    for code, _, year, pop in l3_rows:
        pops.setdefault(code, {})[year] = pop
    g, units, admin, regs = inputs()
    gp = g.to_crs(CRS)
    big = sorted(c for c, p in pops.items() if p[SPLIT_YEAR] > SPLIT_OVER)
    read = {}
    recs, rows, lines, split, report, region_lines = [], [], [], {}, [], []
    with rasterio.open(GHSL) as src:
        for code in big:
            sci = [s.strip() for s in str(units.loc[code, "sci_districts"]).split(";")]
            nn = sci[0][:2]
            if nn not in read:
                read[nn] = census.read95(nn, zones=True)
            rows95 = [r for r in read[nn] if f"{r['ost']}{r['cty']}{r['bkh']}" in sci]
            poly = shapely.make_valid(gp.loc[code].geometry)
            geoms, named, atoms, shares, notes = split_district(
                code, poly, pops[code], sci, rows95, admin, regs, src)
            split[code] = True
            per_year = {y: apportion(shares, pops[code][y]) for y in pops[code]}
            for y in pops[code]:
                assert per_year[y].sum() == pops[code][y]
            for k, (lab, lab_cn, idx) in enumerate(named):
                pc = f"{code}-{k + 1:02d}"
                recs.append(dict(code=pc, name=lab, name_cn=lab_cn, parent=code,
                                 group=g.loc[code, "group"], geometry=geoms.get(k)))
                for y in sorted(pops[code]):
                    rows.append((pc, 4, y, int(per_year[y][k])))
                for i in idx:
                    a = atoms[i]
                    lines.append(dict(part=pc, part_name=lab, kind=a["kind"],
                                      region=a.get("region", ""), name=a.get("name", a.get("sub", "")),
                                      pop2016=round(a["pop16"], 1),
                                      km2=round(a["geom"].area / 1e6, 3)))
            s24 = sorted(per_year[SPLIT_YEAR])
            report.append((code, notes, len(named), s24))
            for rr in notes["region_rows"]:
                region_lines.append(dict(district=code, city=notes["city"], **rr))
            log(f"{code} {notes['city']}: {len(named)} parts, {s24[0] / 1e6:.2f}-"
                f"{s24[-1] / 1e6:.2f}M in {SPLIT_YEAR}; regions: {notes['regions']} "
                f"({notes['n_regions']} outlines, {notes['n_zones']} census zones); "
                f"split regions {notes.get('subs', [])}; rest {notes['rest']:,} of "
                f"{notes['settled']:,}")
    for code, row in gp.iterrows():
        if code in split:
            continue
        recs.append(dict(code=f"{code}-00", name=row["name"], name_cn=row["name_cn"], parent=code,
                         group=row["group"], geometry=row.geometry))
        for y, p in sorted(pops.get(code, {}).items()):
            rows.append((f"{code}-00", 4, y, p))
    out = gpd.GeoDataFrame(recs, geometry="geometry", crs=CRS)
    empty = out[out.geometry.isna() | out.geometry.is_empty]
    if len(empty):
        log(f"WARNING {len(empty)} level-4 units with no outline: {list(empty.code)[:10]}")
    write_gpkg(out.to_crs(4326), OUT_GPKG)
    pd.DataFrame(lines).to_csv(OUT_PARTS, index=False, encoding="utf-8")
    pd.DataFrame(region_lines).to_csv(OUT_REGIONS, index=False, encoding="utf-8")
    log(f"{len(out)} units ({len(split)} districts split) -> {os.path.basename(OUT_GPKG)}")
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
        for y in sorted(new.year.unique()):
            a = new[new.year == y]["pop"].sum()
            b = df[(df.level == 3) & (df.year == y)]["pop"].sum()
            print(f"  level 4 {y}: {a:,} (level 3 {b:,})")
        print(f"wrote {path}")
