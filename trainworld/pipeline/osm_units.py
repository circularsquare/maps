"""T-537, pipeline stage 5: a planned city's outline from OSM admin boundaries, for any country
(nigeria.py's method made generic). The rules are docs/world-run.md "A planned city".

Each of the world plan row's units (geoBoundaries, NUTS-3 or ITL3, as the plan chose) takes the OSM
boundary=administrative relation, at any admin level, that overlaps it best, or the several relations
(level 8 or coarser, mostly inside it) that overlap it better together, when that overlap is
at least MATCH of the two areas' union, both taken on land less inland water; any part of a unit
the relations leave uncovered keeps the unit's own polygon when that is at least REST_MIN of it
(or at least REST_MIN_KM2 on a large unit), or when it touches land already filled that way
(fill_strips; a NUTS-3 unit, whose geometry may not ship, uses geoBoundaries' units mostly inside
it instead: T-925). Units are clipped to land by the OSM coastline, holes filled (but for other
plan rows' units in them), REST_MIN or REST_MIN_KM2 of another plan row's unit — plus touching
strips of the same row and any piece stranded off the row's own units — left out (held_land), a unit's
small detached part inside another row's land left to that row (stray_parts), cut along every existing pack, and pieces under MIN_PART_KM2 or with nobody in them (GHSL 100 m) dropped. OSM's names are kept per unit.

    python pipeline/osm_units.py <id> [plan.json]     write the units and outline, print the matches

The extract's admin relations are read once into data/raw/osm/<extract>.admin.fgb (beside
osm_features' caches); the units and outline go to data/work/<id>.units.geojson and .outline.geojson.
"""
import json
import os
import sys
import unicodedata

import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import mapping, shape

# T-5609: every two-shape predicate here goes through `holds`, which retries on a grid. STRtree predicate queries need
# no retry: they prepare the query shape, and GEOS's prepared intersects never builds the graph that raises
from geom import clip, holds, overlay, poly_parts, polygonal, unite
import build_city as b
import row_caches

MATCH = 0.5            # overlap / union an OSM relation needs to stand for a plan unit
INSIDE = 0.5           # share of an OSM relation that must lie inside a plan unit to be one of its several
# a territory whole (no geoBoundaries) is Natural Earth's 1:10m outline, which misses reclaimed land and
# islets, and has no sibling unit a relation could belong to instead (T-1144: Kwai Tsing, 0.44 inside)
TERRITORY = "Natural Earth admin 0"
TERRITORY_INSIDE = 0.25
# T-7495: the unit source of guests.csv's countries: the geoBoundaries file without gb_units' fill from Natural Earth,
# whose Monaco (19 km2) lies mostly on French towns
AS_DRAWN = "geoBoundaries as drawn"
REST_MIN = 0.1         # share of a plan unit OSM leaves uncovered at which the unit's own polygon fills it
# cap the 10% threshold on huge desert/rural units (> 2,000 km2) so a neighbour holding hundreds of km2
# (kuw 491 km2 of Bar Jahra at 7%; ksg 753 km2 and yrk 485 km2 of Akto/Peyziwat at 3-6%) is still cut & filled (T-3033)
REST_MIN_KM2 = 200.0
# T-3033: a unit's detached part this small, wholly inside another row's land, is that row's (`stray_parts`); Dagestan's
# biggest such piece is 18 km2
ENCLOSED_KM2 = 25.0
ENCLOSED_SLACK_M = 100.0  # how far an owner's OSM part may run past the land its host keeps and still move (`leave_enclosed`)
# the owner rows `stray_parts` applies to (Dagestan's pieces inside khy, and krb's inside mak) until the worldwide rule,
# which needs a way to keep an owner rebuilt before its host from leaving the land in no zone. Gated on the owner, not
# the country: an owner left out keeps its pieces, so no rebuild of it can drop land its host has not yet taken in
ENCLOSED_ROWS = {"boy", "krb", "mak", "urb"}
STRIP_TOUCH_DEG = 2e-5  # about 2 m: bridges floating-point and grid-snap gaps between adjacent plan units (T-5060)
MULTI_LEVEL = 8        # finest admin level that may combine into one plan unit
SEA_PAD = 0.25         # degrees around the plan's box over which the OSM sea is read
# inland water smaller than this is left out of the match's water: it cannot move an overlap much,
# and Rotterdam's 66,000 ditches and canals (2.3M vertices) stalled the match for over 20 minutes
WET_MIN_KM2 = 0.1
MIN_PART_KM2 = 0.05  # outline pieces smaller than this are slivers left by the coastline clip
# T-3375: a piece with nobody in it stays when it holds this much GHSL built surface (all buildings, 2020, 100 m):
# Singapore's Jurong Island (refineries, 3.65 km2 built) and Sentosa (resorts, 0.65 km2; GHSL counts most of it
# residential, 0.07 km2 non-residential) have no residents but are city; its empty islets (Southern Group 0.02
# km2, Changi Bay's reclaimed strips 0.11) and nature reserves have next to none.
BUILT_KEEP_M2 = 200_000
# T-3428: land the units never covered because it was sea when their polygons were drawn (Shenzhen's Houhai and
# Shenzhen Bay Port reclamation: 6 km2 in no zone, so no demand there). A piece of land that lies within
# RECLAIM_KM of the units, is closed in by units and sea (at most RECLAIM_OPEN of its edge on other land),
# and is RECLAIM_MIN_KM2 to RECLAIM_MAX_KM2 joins the unit it shares the longest edge with. An island across a strait
# of up to RECLAIM_STRAIT_KM counts as beside them (T-2869: Jakarta's port islands lie 130-230 m off Tanjung Priok and
# Kamal Muara, and a unit's own polygon stops at the shore), and joins the unit it lies nearest.
RECLAIM_KM = 3.0
RECLAIM_STRAIT_KM = 0.5
RECLAIM_REACH_KM = 2.5   # a piece reaching past this may be cut by the search edge, so it may run on inland
RECLAIM_OPEN = 0.1
RECLAIM_MIN_KM2 = 0.1
RECLAIM_MAX_KM2 = 50.0
RECLAIM_FOREIGN = 0.5    # share of a piece in another country's land (Natural Earth) at which the whole piece is dropped
OSM = os.path.join(b.RAW, "osm")
# the real packs, which a new outline is cut along: from this file, not b.ROOT, which a scratch
# tree's redirect has already moved by the time this module loads (world_run's Redirect.KEEP)
PACKS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "packs")
# each PACKS outline file's box, keyed by its name, size and time (T-963): cut_packs reads only the
# outlines whose box meets the new one; in data/work, not beside the packs, so a scratch build writes its own
BOXES = os.path.join(b.WORK, "pack_boxes.json")


def latin(s):
    return bool(s) and all(not c.isalpha() or "LATIN" in unicodedata.name(c, "") for c in s)


def admin_path(extract):
    return os.path.join(OSM, extract.replace("/", "_") + ".admin.fgb")


def admin_areas(extract):
    """Every boundary=administrative multipolygon of the extract (admin_level 3-11): osm_id, name,
    name_en, admin_level, geometry. Cached."""
    import pyogrio
    import routes
    out = admin_path(extract)
    if not os.path.exists(out):
        pbf = routes.download(extract)
        # a broken relation (a 2-point ring, Brazil's sudeste 2026-11-05, T-2437) comes back as no geometry
        df = pyogrio.read_dataframe(pbf, layer="multipolygons", columns=["osm_id", "name", "admin_level", "other_tags"],
                                    where="boundary = 'administrative' AND admin_level IN ('3','4','5','6','7','8','9','10','11')",
                                    on_invalid="ignore")
        df["name_en"] = [routes.tag(t, "name:en") for t in df.other_tags]
        df = df.drop(columns=["other_tags"])
        df = df[df.geometry.notna()]
        pyogrio.write_dataframe(df, out + ".part.fgb", driver="FlatGeobuf")
        os.replace(out + ".part.fgb", out)
        print(f"  {extract}: {len(df):,} admin relations cached", flush=True)
    return pyogrio.read_dataframe(out)


def gb_source(iso, sources, st=None):
    """[(unit id, name, Mollweide geometry)] of a geoBoundaries country's plan units: the plan state's
    where its zone rule says `plan_units` (the units it zoned on, T-1239), else the files read afresh."""
    import world_plan as wp
    if wp.ZONE_RULES.get(iso, {}).get("plan_units"):
        have = wp.units_of_state(st, iso) if st is not None else wp.state_units(iso)
    else:
        meta = wp.europe_isos()[1]
        have = [u for adm in sources[iso]["urls"] for u in wp.gb_units(meta, iso, adm)]
    return [(uid, name, polygonal(g)) for uid, name, g in have]


def _country_units(iso, sources, st=None):
    """[(unit id, name, Mollweide geometry)] of a country's plan units, from the files the plan read."""
    import world_plan as wp
    src = sources[iso]
    if src["kind"] == "geoBoundaries":
        return gb_source(iso, sources, st=st)
    if src["kind"] == AS_DRAWN:
        import plan_sources
        return [u for adm, url in src["urls"].items() for u in plan_sources.gb_file_units(iso, adm, url=url)]
    if src["kind"] == "NUTS3":
        return wp.load_nuts({iso})[iso]
    if src["kind"] == "ITL3":
        gj = json.loads(wp.ITL3.read_text(encoding="utf-8"))
        return [(f["properties"]["ITL325CD"], f["properties"]["ITL325NM"], wp.to_moll(shape(f["geometry"])))
                for f in gj["features"]]
    if src["kind"] == "Census counties":
        import pyogrio
        df = pyogrio.read_dataframe(f"zip://{wp.COUNTIES}")
        return [(r.GEOID, f"{r.NAMELSAD}, {r.STUSPS}", polygonal(wp.to_moll(r.geometry)))
                for r in df.itertuples() if wp.COUNTY_ISO.get(r.STATEFP, "USA") == iso]
    return wp.territory_units(iso)  # the territory whole (Hong Kong, Macau)


def plan_units(row, sources):
    """[(plan unit id, name, lon/lat geometry, source kind)] of the row's units, from the files the
    plan read."""
    import world_plan as wp
    out = []
    for iso, ids in row["units"].items():
        src, want = sources[iso], set(ids)
        have = _country_units(iso, sources)
        got = [(uid, name, polygonal(wp.to_ll(g)), src["kind"]) for uid, name, g in have if uid in want]
        missing = want - {u[0] for u in got}
        if missing:
            raise SystemExit(f"{row['id']}: plan units {sorted(missing)[:5]} not in {src['kind']} for {iso}")
        out += got
    return out


def row_extents(rows, sources, skip=()):
    """{row id: lon/lat outline} computed from each row's plan units less existing packs (skipping the row's
    own pack and any pack ids in `skip`), reading each country's units and state.pkl at most once (T-5725)."""
    import glob
    import world_plan as wp
    rows = [r for r in rows if r.get("units")]
    if not rows:
        return {}
    want_by_iso = {}
    for r in rows:
        for iso, ids in r["units"].items():
            want_by_iso.setdefault(iso, set()).update(ids)
    need_state = any(sources[iso]["kind"] == "geoBoundaries" and wp.ZONE_RULES.get(iso, {}).get("plan_units")
                     for iso in want_by_iso)
    st = wp.load_state() if need_state else None
    by_iso = {}
    for iso, want in want_by_iso.items():
        have = _country_units(iso, sources, st=st)
        by_iso[iso] = {uid: polygonal(wp.to_ll(g)) for uid, _, g in have if uid in want}
    boxes = pack_boxes(glob.glob(os.path.join(PACKS, "*.boundary.geojson")))
    skip_set = set(skip)
    out = {}
    for r in rows:
        parts = []
        for iso, ids in r["units"].items():
            have = by_iso[iso]
            missing = [uid for uid in ids if uid not in have]
            if missing:
                raise SystemExit(f"{r['id']}: plan units {sorted(missing)[:5]} not in {sources[iso]['kind']} for {iso}")
            parts.extend(have[uid] for uid in ids)
        g = polygonal(unite(parts))
        out[r["id"]] = polygonal(cut_packs(g, skip_set | {r["id"]}, boxes=boxes))
    return out


# T-925: geoBoundaries licences that can sit in the ODbL packs (attribution or none; no NC, ND or SA
# but ODbL itself). NUTS geometry is non-commercial and non-transferable, so a NUTS-3 unit's uncovered
# part is filled from geoBoundaries instead.
FILL_LICENCES = ("CC0", "Public Domain", "Open Database License", "Data license Germany - Attribution",
                 "Open Government Licence")
FILL_PART_KM2 = 1.0
_gb_ll = {}


def fill_licence_ok(lic):
    if any(k in lic for k in FILL_LICENCES):
        return True
    return "Creative Commons Attribution" in lic and not any(k in lic for k in ("NonCommercial", "NoDerivatives", "ShareAlike", "-NC", "-ND", "-SA"))


def gb_ll(iso, adm):
    """[lon/lat geometry] of a geoBoundaries level's units, read raw (no de facto cut or gap fill)."""
    import world_plan as wp
    if (iso, adm) not in _gb_ll:
        r = wp.gb_level(wp.europe_isos()[1], iso, adm)
        path = wp.fetch(f"{iso}_{adm}.geojson", r["simplifiedGeometryGeoJSON"], "geoboundaries")
        gj = json.loads(path.read_text(encoding="utf-8"))
        _gb_ll[iso, adm] = [polygonal(shape(f["geometry"])) for f in gj["features"] if f["geometry"]]
    return _gb_ll[iso, adm]


def gb_fill(iso, g, lat0):
    """(lon/lat polygon, source label) for a NUTS-3 unit g: the units of the finest geoBoundaries level
    with a FILL_LICENCES licence that has the most of g covered by units lying mostly inside g. Empty
    when no level has any."""
    import world_plan as wp
    meta = wp.europe_isos()[1]
    levels = sorted({r["boundaryType"] for r in meta if r["boundaryISO"] == iso and r["boundaryType"] != "ADM0"
                     and fill_licence_ok(r["boundaryLicense"])}, reverse=True)
    gl = _local(g, lat0)
    best = (0.0, shapely.Polygon(), "")
    for adm in levels:
        units = gb_ll(iso, adm)
        tree = STRtree(units)
        pick = []
        for i in tree.query(g, predicate="intersects"):
            u = units[int(i)]
            if overlay(_local(u, lat0), "intersection", gl).area >= 0.5 * _local(u, lat0).area:
                pick.append(u)
        if not pick:
            continue
        fill = unite(pick)
        cov = overlay(_local(fill, lat0), "intersection", gl).area / gl.area
        if cov > best[0] + 0.01:
            r = wp.gb_level(meta, iso, adm)
            best = (cov, fill, f"geoBoundaries {iso} {adm} ({r['boundaryLicense']})")
    return best[1], best[2]


def _local(g, lat0):
    k = np.cos(np.radians(lat0))
    return polygonal(shapely.transform(g, lambda a: a * [k, 1.0]))


def match(units, admin, lat0):
    """For each plan unit, ([OSM row indexes], overlap / union), the list empty when nothing matches.
    A unit is one OSM relation, or several when together they overlap it better (a NUTS-3 unit is
    often two or three districts: T-610)."""
    loc = [_local(g, lat0) for g in admin.geometry]
    tree = STRtree(loc)
    levels = [int(x) for x in admin.admin_level]
    out = []
    for _, _, g, kind in units:
        gl = _local(g, lat0)
        share = TERRITORY_INSIDE if kind == TERRITORY else INSIDE
        best = (None, 0.0)
        near = [int(i) for i in tree.query(gl, predicate="intersects")]
        over = {}
        for i in near:
            inter = over[i] = overlay(gl, "intersection", loc[i]).area
            iou = inter / (gl.area + loc[i].area - inter)
            if iou > best[1]:
                best = (i, iou)
        # coarsest levels first, a relation only when mostly inside the unit and not mostly under
        # one already taken
        inside = sorted((i for i in near if levels[i] <= MULTI_LEVEL and over[i] >= share * loc[i].area),
                        key=lambda i: (levels[i], -loc[i].area))
        taken, cover = [], shapely.Polygon()
        for i in inside:
            if overlay(loc[i], "intersection", cover).area < INSIDE * loc[i].area:
                taken.append(i)
                cover = overlay(cover, "union", loc[i])
        # each level alone too: a coarse relation mostly inside the unit can shadow the finer ones
        # that fit it (Region Syddanmark, 71% inside Sydjylland, hid its kommuner and took in Fyn: T-788)
        cands = [(taken, cover)] if len(taken) > 1 else []
        for lv in sorted({levels[i] for i in inside}):
            idx = [i for i in inside if levels[i] == lv]
            if len(idx) > 1:
                cands.append((idx, unite([loc[i] for i in idx])))
        multi, multi_idx = 0.0, []
        for idx, cov in cands:
            inter = overlay(gl, "intersection", cov).area
            iou = inter / (gl.area + cov.area - inter)
            if iou > multi:
                multi, multi_idx = iou, idx
        if multi > best[1] and multi >= MATCH:
            out.append((multi_idx, multi))
        elif best[1] >= MATCH:
            out.append(([best[0]], best[1]))
        else:
            out.append(([], best[1]))
    return out


def _people_many(parts, kind="pop"):
    """GHSL people (2020, 100 m) in each lon/lat polygon, or another of tier0's GHSL products (`kind`,
    such as "tot_s", built surface in m2): the pixels of the window ghsl_window would give its bounds,
    centres inside it. One read for all (T-888: a read per part, the whole tile unzipped each time, took
    4-15 minutes over an archipelago's islets)."""
    import math
    import tier0
    if not parts:
        return []
    fwd, inv = tier0._moll()
    P = tier0.PIX_M
    wins = []
    for p in parts:  # ghsl_window's own window arithmetic, per part
        w, s, e, n = p.bounds
        xs, ys = tier0.moll_corners(fwd, w, s, e, n)
        X0 = tier0.MOLL_X0 + math.floor((min(xs) - tier0.MOLL_X0) / P) * P
        Y0 = tier0.MOLL_Y0 - math.floor((tier0.MOLL_Y0 - max(ys)) / P) * P
        wins.append((X0, Y0, math.ceil((max(xs) - X0) / P), math.ceil((Y0 - min(ys)) / P)))
    b4 = np.array([p.bounds for p in parts])
    arr, BX, BY = tier0.ghsl_window(kind, (b4[:, 0].min(), b4[:, 1].min(), b4[:, 2].max(), b4[:, 3].max()), pad_m=2 * P)
    iy, ix = np.nonzero(arr > 0)  # row-major, so each part's pixels sum in ghsl_window's order
    val = arr[iy, ix]
    lon, lat = inv.transform(BX + (ix + 0.5) * P, BY - (iy + 0.5) * P)
    lon, lat = np.asarray(lon), np.asarray(lat)
    out = []
    for p, (X0, Y0, W, H) in zip(parts, wins):
        r0, c0 = int(round((BY - Y0) / P)), int(round((X0 - BX) / P))
        assert r0 >= 0 and c0 >= 0 and r0 + H <= arr.shape[0] and c0 + W <= arr.shape[1], "window outside the read"
        a, z = np.searchsorted(iy, r0), np.searchsorted(iy, r0 + H)
        sel = np.arange(a, z)[(ix[a:z] >= c0) & (ix[a:z] < c0 + W)]
        if not len(sel):
            out.append(0.0)
            continue
        shapely.prepare(p)
        out.append(float(val[sel][shapely.contains_xy(p, lon[sel], lat[sel])].sum()))
    return out


def without_islets(sea, lat0):
    """The sea with its holes under MIN_PART_KM2 filled: every outline piece such an islet could
    give is that small and dropped anyway, and an archipelago's tens of thousands of them made each
    cut of the sea take minutes (T-888)."""
    polys = []
    for p in shapely.get_parts(sea):
        if p.geom_type != "Polygon":
            continue
        holes = [r for r in p.interiors if km2(shapely.Polygon(r), lat0) >= MIN_PART_KM2]
        polys.append(shapely.Polygon(p.exterior, holes) if len(holes) < len(p.interiors) else p)
    out = shapely.MultiPolygon(polys) if len(polys) != 1 else polys[0]
    return out if out.is_valid else unite(polys)  # sea inside a filled islet's lagoon


def sea_union(bounds, lat0):
    """OSM coastline sea polygons over `bounds` padded by SEA_PAD, dissolved with islets under MIN_PART_KM2 filled."""
    import osm_water
    w, s, e, n = bounds
    box = (w - SEA_PAD, s - SEA_PAD, e + SEA_PAD, n + SEA_PAD)
    # the pieces first, which makes their union quick; then islets on a piece's edge, now inside
    return without_islets(unite([without_islets(p, lat0) for p in osm_water.sea(box)]), lat0)


def reclaim_box(bounds, lat0):
    """`bounds` padded to the reach of `reclaimed` (RECLAIM_KM + 0.05 deg), for clipping `foreign_land`."""
    x0, y0, x1, y1 = bounds
    d = RECLAIM_KM / 111.0 + 0.05
    dx = d / max(np.cos(np.radians(lat0)), 0.2)
    return (x0 - dx, y0 - d, x1 + dx, y1 + d)


def km2(g, lat0):
    return g.area * np.cos(np.radians(lat0)) * 111.32 * 110.57  # `_local`'s scale; an area needs no scaled copy


def build(cid, row, sources):
    """Write data/work/<cid>.units.geojson and .outline.geojson; the outline's path."""
    import pandas as pd
    import osm_water
    units = plan_units(row, sources)
    w, s, e, n = row["bbox"]
    lat0 = (s + n) / 2
    pad = 0.05
    frames = []
    for ex in row["extracts"]:
        a = admin_areas(ex)
        frames.append(a.cx[w - pad:e + pad, s - pad:n + pad])
    admin = pd.concat(frames, ignore_index=True).drop_duplicates("osm_id").reset_index(drop=True)
    # only relations meeting a unit can match one; the rest of the box (Manner-Suomi beside Åland)
    # would only be cut from the sea for nothing (T-888)
    admin["geometry"] = [polygonal(g) for g in admin.geometry]
    meets = STRtree([u[2] for u in units]).query(admin.geometry.to_numpy(), predicate="intersects")[0]
    admin = admin.iloc[sorted(set(meets.tolist()))].reset_index(drop=True)
    # units are clipped to land by the coastline; they are compared on land less inland water too,
    # since OSM relations often run out over lagoons and lakes where geoBoundaries' stop at the shore
    # (Lagos Island's relation is 161 km2, its land about 9)
    box = (w - SEA_PAD, s - SEA_PAD, e + SEA_PAD, n + SEA_PAD)
    sea = sea_union((w, s, e, n), lat0)
    lakes = [g for g in osm_water.inland(row["extracts"], box) if km2(g, lat0) >= WET_MIN_KM2]
    wet = unite(lakes) if lakes else shapely.Polygon()  # the sea is cut from every shape below (`landed`), so only inland water is left to dry
    shapely.prepare(sea)

    def once(f):  # relations often repeat a shape at two levels (Åland 3 and 4): cut it once
        memo = {}

        def cached(g):
            k = g.wkb
            if k not in memo:
                memo[k] = f(g)
            return memo[k]
        return cached

    @once
    def landed(g):  # the sea within the shape's box only: a difference with a whole archipelago's coast never ends (Stockholm)
        if g.is_empty:
            return g
        return overlay(g, "difference", clip(sea, *g.bounds)).buffer(0)
    admin["geometry"] = [landed(g) for g in admin.geometry]
    units = [(uid, name, landed(g), kind) for uid, name, g, kind in units]

    @once
    def dried(g):  # the water within the shape's box only: a difference with all of it is slow
        if g.is_empty:
            return g
        return overlay(g, "difference", clip(wet, *g.bounds))
    dry = admin.copy()
    dry["geometry"] = [dried(g) for g in admin.geometry]
    picks = foreign(row, sources, units, admin, match([(u[0], u[1], dried(u[2]), u[3]) for u in units], dry, lat0))
    feats, geoms, chosen = [], [], {}

    def take(i, uid, gname, iou):
        r = admin.iloc[i]
        local = r["name"] if isinstance(r["name"], str) else ""
        shown = local if latin(local) else (r.name_en if latin(r.name_en) else gname)
        chosen[i] = len(geoms)
        geoms.append(r.geometry)
        feats.append({"name": shown, "local": local, "plan_unit": uid, "source": f"OSM r{r.osm_id}",
                      "admin_level": r.admin_level, "match": round(iou, 3)})
    for (uid, gname, _, _), (idx, iou) in zip(units, picks):
        for i in idx:
            if i not in chosen:
                take(i, uid, gname, iou)
    # whatever of a unit no OSM relation covers (a relation cut off at an extract's edge, or none
    # matching) keeps the plan's own polygon there, when it is a real part of the unit (T-610: a
    # unit left out silently halved Cardiff)
    have = unite(geoms) if geoms else shapely.Polygon()
    iso_of = {u: iso for iso, ids in row["units"].items() for u in ids}
    filled_geoms, strip_cands = [], []
    for (uid, gname, g, kind), (idx, iou) in zip(units, picks):
        rest = overlay(g, "difference", have)
        unit_km2 = km2(g, lat0)
        rest_km2 = km2(rest, lat0)
        share = rest_km2 / unit_km2 if unit_km2 > 0 else 0.0
        src, fill_it = kind, _needs_fill(rest_km2, unit_km2)
        if fill_it and kind == "NUTS3":
            # the NUTS unit says a fill is needed; geoBoundaries' pieces of FILL_PART_KM2 or more make
            # it (smaller ones are slivers along OSM's lines; T-925: Heidenheim's 13 km2 hole was 9.9%)
            fill, src = gb_fill(iso_of[uid], g, lat0)
            rest = overlay(landed(fill), "difference", have) if not fill.is_empty else fill
            parts = [p for p in shapely.get_parts(rest) if p.geom_type == "Polygon" and km2(p, lat0) >= FILL_PART_KM2]
            rest = unite(parts) if parts else shapely.Polygon()
            share = km2(rest, lat0) / unit_km2 if parts and unit_km2 > 0 else 0.0
            fill_it = bool(parts)
            if not parts:
                print(f"  {cid}: {uid} {gname}: geoBoundaries leaves no piece of {FILL_PART_KM2} km2 uncovered by OSM; no fill", flush=True)
        if fill_it:
            geoms.append(rest)
            filled_geoms.append(rest)
            feats.append({"name": gname, "local": "", "plan_unit": uid, "source": src, "match": round(iou, 3)})
            print(f"  {cid}: {uid} {gname}: {share:.0%} of its land from {src} "
                  f"({len(idx)} OSM relations, overlap {iou:.2f})", flush=True)
        elif share > 0 and kind != "NUTS3":
            strip_cands.append((uid, gname, g, kind, idx, iou, rest))
    if filled_geoms and strip_cands:
        for i, strip in fill_strips([(i, c[6]) for i, c in enumerate(strip_cands)], unite(filled_geoms)):
            uid, gname, g, kind, idx, iou, _ = strip_cands[i]
            g_area = _local(g, lat0).area
            share = _local(strip, lat0).area / g_area if g_area > 0 else 0.0
            geoms.append(strip)
            feats.append({"name": gname, "local": "", "plan_unit": uid, "source": kind, "match": round(iou, 3)})
            print(f"  {cid}: {uid} {gname}: {share:.1%} of its land from {kind} "
                  f"(touches filled land; {len(idx)} OSM relations, overlap {iou:.2f})", flush=True)
    abroad = foreign_land(set(row["units"]), reclaim_box(unite(geoms).bounds, lat0)) if geoms else None
    for j, piece in reclaimed(geoms, sea, lat0, abroad):
        print(f"  {cid}: {feats[j]['name']} takes {km2(piece, lat0):.1f} km2 of reclaimed land at "
              f"{piece.centroid.x:.3f}, {piece.centroid.y:.3f}", flush=True)
        geoms[j] = overlay(geoms[j], "union", piece)
    out_units = [{"type": "Feature", "properties": props, "geometry": mapping(g)} for props, g in zip(feats, geoms)]
    whole = unite([shape(f["geometry"]) for f in out_units]).buffer(0)
    filled = without_holes(whole)  # holes are water or enclaves; cut below if packs
    enc = enclaves(row, sources, overlay(filled, "difference", whole))
    whole = overlay(filled, "difference", enc) if not enc.is_empty else filled
    import world_plan as wp
    # the box's meridian edges curve in Mollweide: segmentized so no unit near them is missed
    others = [(f"{name} ({', '.join(rids)})", polygonal(wp.to_ll(g)), tuple(rids)) for _, name, g, rids in
              other_units(row, sources, polygonal(wp.to_moll(shapely.segmentize(shapely.box(*whole.bounds).buffer(0.01), 0.1))))]
    whole, held = held_land(whole, [(n, landed(g), rids) for n, g, rids in others if holds(g, "intersects", whole)],
                            unite([u[2] for u in units]), lat0)
    if held:
        # those rows take the land back only when built again after this one: until then it is in no zone
        print(f"  {cid}: other rows' units left out ({REST_MIN:.0%} or {REST_MIN_KM2:.0f} km2, plus touching or stranded strips), "
              "for their rows' next build: " + ", ".join(f"{n} {a:,.0f} km2" for n, a in held), flush=True)
    whole = line_cut(row, whole, units)
    whole = cut_packs(whole, {cid, row.get("test_of")})
    # after the packs: OSM's exclave can run well past geoBoundaries' piece into land the host's pack already holds
    # (Gumbetovsky's 24 km2 part over a 1 km2 piece), and only what is left moves
    whole = leave_enclosed(cid, whole, enclosed_strays(row, sources), lat0)
    parts = sorted([p for p in shapely.get_parts(whole) if p.geom_type == "Polygon"], key=lambda p: -p.area)
    big = [p for p in parts[1:] if km2(p, lat0) >= MIN_PART_KM2]
    people = _people_many(big)
    empty = [p for p, n in zip(big, people) if n < 1]
    built = dict(zip(map(id, empty), _people_many(empty, "tot_s")))
    keep, dropped, by_built = parts[:1], [], []
    for p in parts[1:]:
        if id(p) in built and built[id(p)] >= BUILT_KEEP_M2:
            by_built.append(p)
            keep.append(p)
        elif km2(p, lat0) >= MIN_PART_KM2 and id(p) not in built:
            keep.append(p)
        else:
            dropped.append(p)
    whole = shapely.MultiPolygon(keep)
    for p in by_built:
        c = p.representative_point()
        print(f"  {cid}: kept a piece with nobody in it, {km2(p, lat0):.1f} km2, {built[id(p)] / 1e6:.2f} km2 built "
              f"(at {c.x:.3f}, {c.y:.3f})", flush=True)
    print(f"{cid}: {len(units)} plan units, {sum(1 for i, _ in picks if i)} matched to OSM; {len(chosen)} OSM units, "
          f"{len(geoms) - len(chosen)} plan polygons; outline "
          f"{len(keep)} parts ({len(by_built)} of them built-up with nobody in them; {len(dropped)} dropped, "
          f"{sum(km2(p, lat0) for p in dropped):.2f} km2), {km2(whole, lat0):,.0f} km2", flush=True)
    units_path, outline_path = (os.path.join(b.WORK, n.format(cid)) for n in (row_caches.UNITS, row_caches.OUTLINE))
    os.makedirs(b.WORK, exist_ok=True)
    write_features(units_path, out_units)
    return write_features(outline_path, [{"type": "Feature", "properties": {"city": cid}, "geometry": mapping(whole)}])


def write_features(path, features):
    with open(path + ".part", "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f, ensure_ascii=False)
    os.replace(path + ".part", path)
    return path


def without_holes(g, fill=lambda hole: True):
    """g with its holes filled: all, or those `fill` (hole polygon -> bool) picks."""
    shells = shapely.MultiPolygon([shapely.Polygon(p.exterior, [r for r in p.interiors if not fill(shapely.Polygon(r))])
                                   for p in poly_parts(g)])
    # a part inside another's hole: the shells overlap (Daegu, T-1262)
    return shells if shells.is_valid else unite(shapely.get_parts(shells))


def guest_outline(cid, guests):
    """T-7495: tier0's `boundary_file` for a row whose country module draws its own outline: that outline with the
    row's guests' units and the gaps between the two sources' lines (the joined outline's holes that a guest borders),
    cut to the coast and by the other packs. Built if missing. It reads no admin relations, which world_run does not
    fetch for such a row."""
    path = os.path.join(b.WORK, row_caches.OUTLINE.format(cid))
    if os.path.exists(path):
        return path
    own, land = guests.module_land, unite([g for _, _, g in guests.units])
    lat0 = (land.bounds[1] + land.bounds[3]) / 2
    filled = without_holes(overlay(own, "union", land), lambda hole: shapely.dwithin(hole, land, STRIP_TOUCH_DEG))
    added = overlay(overlay(filled, "difference", own), "difference", sea_union(land.bounds, lat0))
    added = cut_packs(added, {cid, guests.row.get("test_of")})
    # the last union can leave rings of no area where the cut edges are rejoined
    whole = without_holes(overlay(own, "union", added), lambda hole: km2(hole, lat0) < 1e-6)
    print(f"{cid}: {len(guests.units)} guest units, {km2(land, lat0):.2f} km2; the outline grows by "
          f"{km2(added, lat0):.2f} km2", flush=True)
    os.makedirs(b.WORK, exist_ok=True)
    return write_features(path, [{"type": "Feature", "properties": {"city": cid}, "geometry": mapping(whole)}])


def reclaimed(geoms, sea, lat0, foreign=None):
    """T-3428: [(index into geoms, piece)] for coastal land no geometry covers, to be added to that geometry.
    Pieces are land beside the geometries, or an island across a strait of RECLAIM_STRAIT_KM, closed in by them and the
    sea (a strip of inland land next to another country, or a pack, is open along its far edge and stays out). `foreign` (lon/lat, see foreign_land) is other
    countries' land, which no piece may take (T-3529)."""
    if not geoms or sea is None or sea.is_empty:
        return []
    k = np.cos(np.radians(lat0))
    deg = RECLAIM_KM / 111.0
    loc = [_local(g, lat0) for g in geoms]
    cov = unite(loc)
    zone = cov.buffer(deg)
    water = _local(clip(sea, *shapely.transform(zone, lambda a: a / [k, 1.0]).bounds), lat0)
    gap = overlay(overlay(zone, "difference", cov), "difference", water)
    near = cov.buffer(RECLAIM_REACH_KM / 111.0)
    tol = 0.0005
    closed = overlay(cov, "union", water).buffer(tol)
    # once, not per part: Mokpo's island coast has so many gap parts that buffering cov for each ran past the
    # 90-minute step limit
    cov_t = cov.buffer(tol)
    cov_s = cov.buffer(RECLAIM_STRAIT_KM / 111.0)
    shapely.prepare(cov_t)
    shapely.prepare(cov_s)
    shapely.prepare(near)
    zone_edge = zone.boundary
    shapely.prepare(zone_edge)
    loc_t = [None] * len(loc)
    loc_b = [g.bounds for g in loc]
    out = []
    for p in shapely.get_parts(gap):
        # the size first, which is cheap and leaves out most parts (Saga: 4,278 slivers); the prepared shape asks
        # each predicate, since only the first shape's preparation is used (unprepared, these took 41 of Saga's 55 s)
        a = p.area * 111.32 * 110.57
        if p.geom_type != "Polygon" or a < RECLAIM_MIN_KM2 or a > RECLAIM_MAX_KM2 or not holds(cov_s, "intersects", p):
            continue
        # an island is whole when the search edge misses it, so it may reach out as far as the search does
        whole_isle = not holds(cov_t, "intersects", p) and not holds(zone_edge, "intersects", p)
        if not (whole_isle or holds(near, "contains", p)):
            continue
        edge = p.exterior
        # the edge's own box (padded past tol, so no box side meets it) clipped from the outline first: each part then
        # costs its neighbourhood, not the whole outline (Nagasaki: 311 parts against 778k vertices took 2 hours)
        x0, y0, x1, y1 = edge.bounds
        x0, y0, x1, y1 = x0 - 2 * tol, y0 - 2 * tol, x1 + 2 * tol, y1 + 2 * tol
        if overlay(edge, "difference", clip(closed, x0, y0, x1, y1)).length / edge.length > RECLAIM_OPEN:
            continue
        share = []
        for i, g in enumerate(loc):
            gx0, gy0, gx1, gy1 = loc_b[i]
            if gx0 - tol > x1 or gx1 + tol < x0 or gy0 - tol > y1 or gy1 + tol < y0:
                share.append(0.0)
                continue
            if loc_t[i] is None:
                loc_t[i] = g.buffer(tol)
            share.append(overlay(edge, "intersection", clip(loc_t[i], x0, y0, x1, y1)).length)
        j = int(np.argmax(share)) if max(share) > 0 else int(np.argmin([p.distance(g) for g in loc]))  # an island touches none
        piece = shapely.transform(p, lambda c: c / [k, 1.0])
        if not piece.is_valid:
            # the scale back to lon/lat can leave a vertex a hair across an edge (Kuantan, Chennai): the union
            # with its unit then fails with a GEOS TopologyException
            fixed = polygonal(piece)
            if abs(fixed.area - piece.area) > 1e-6 * max(piece.area, 1e-12):
                print(f"  reclaimed: a piece at {p.centroid.x / k:.3f}, {p.centroid.y:.3f} made valid, area "
                      f"{piece.area * 111.32 * 110.57 * k:.4f} to {fixed.area * 111.32 * 110.57 * k:.4f} km2", flush=True)
            if fixed.is_empty:
                continue
            piece = fixed
        if foreign is not None and not foreign.is_empty and holds(piece, "intersects", foreign):
            # Natural Earth's 1:10m line is coarse and misses reclaimed land, so land it calls sea beside a foreign
            # coast is usually that coast's too (Monaco's Larvotto): a piece mostly abroad goes whole, else the
            # foreign part is cut off and the rest stays if still a piece worth having (RECLAIM_MIN_KM2)
            if overlay(piece, "intersection", foreign).area >= RECLAIM_FOREIGN * piece.area:
                continue
            rest = overlay(piece, "difference", foreign)
            for q in shapely.get_parts(rest):
                if q.geom_type == "Polygon" and km2(q, lat0) >= RECLAIM_MIN_KM2:
                    out.append((j, q))
            continue
        out.append((j, piece))
    return out


_NE_COUNTRIES = []


def foreign_land(own, bounds):
    """Natural Earth admin 0 land (lon/lat, clipped to bounds) of every country whose alpha-3 is not in own (the keys
    of a plan row's units): where
    `reclaimed` must not reach (T-3529)."""
    import pyogrio
    import world_plan as wp
    if not _NE_COUNTRIES:
        df = pyogrio.read_dataframe(f"zip://{wp.NE}!ne_10m_admin_0_countries.shp", columns=["ISO_A3_EH", "ADM0_A3"])
        _NE_COUNTRIES.extend(wp.ne_replace([(wp.NE_FIX.get(adm, wp.NE_FIX.get(code, code)), polygonal(g)) for code, adm, g in
                                            zip(df["ISO_A3_EH"], df["ADM0_A3"], df.geometry)]))  # Macau's newer outline (T-4364)
    own = set(own) | {wp.NE_INSIDE[c][0] for c in own if c in wp.NE_INSIDE}  # Guadeloupe's land is France's there (T-3762)
    box = shapely.box(*bounds)
    parts = [clip(g, *bounds) for cc, g in _NE_COUNTRIES if cc not in own and holds(g, "intersects", box)]
    return unite(parts) if parts else shapely.Polygon()


_LINES = {}


def line_cut(row, whole, units):
    """The outline kept to world_plan.LINES' line for each of the row's countries that has one: "out" loses the
    file's land, "in" keeps only it, with the row's own units of that country (lon/lat, landed) added first, since the
    relations matched there may leave parts of them out (T-2964: East Jerusalem in no Palestinian relation)."""
    import world_plan as wp
    for iso in row["units"]:
        if iso not in wp.LINES:
            continue
        path, side = wp.LINES[iso]
        if path not in _LINES:
            gj = json.loads(path.read_text(encoding="utf-8"))
            _LINES[path] = unite([polygonal(shape(f["geometry"])) for f in gj["features"] if f["geometry"]])
        line = _LINES[path]
        if side == "out":
            whole = overlay(whole, "difference", line)
        else:
            own = [g for uid, _, g, _ in units if uid in set(row["units"][iso])]
            whole = overlay(unite([whole] + own), "intersection", line)
        print(f"  {row['id']}: kept {side}side {path.name} ({iso}, world_plan.LINES)", flush=True)
    return whole


def other_units(row, sources, near):
    """[(unit id, name, Mollweide geometry, [their row ids])] of the geoBoundaries units of the row's countries that
    other plan rows hold (any status) and that meet near (Mollweide). Only geoBoundaries: a NUTS-3 or ITL3 line may not
    ship."""
    import plan_config
    plan = plan_config.load()[0]
    mine = {u for ids in row["units"].values() for u in ids}
    out = []
    for iso in row["units"]:
        if sources[iso]["kind"] != "geoBoundaries":
            continue
        held = {}
        for r in plan:
            if r.get("id") != row["id"]:
                for u in (r.get("units") or {}).get(iso, []):
                    if u not in mine:
                        held.setdefault(u, []).append(r["id"])
        out += [(uid, name, g, held[uid]) for uid, name, g in gb_source(iso, sources) if uid in held and holds(g, "intersects", near)]
    return out


def _needs_fill(area_km2, unit_km2):
    """Whether an uncovered or held piece of a plan unit is big enough for its own build to fill from
    the plan polygon (and for another row's outline to leave out): at least REST_MIN of the unit, or
    at least REST_MIN_KM2 on huge units where 10% exceeds hundreds of km2 (T-3033)."""
    return unit_km2 > 0 and (area_km2 >= REST_MIN * unit_km2 or area_km2 >= REST_MIN_KM2)


def stray_parts(unit):
    """The parts of a plan unit (Mollweide) other than its biggest, each under ENCLOSED_KM2. The row that encloses one
    (`host_of`) takes it in (`enclaves`) and the unit's own row leaves it out (`leave_enclosed`): both ask of the same
    geoBoundaries unit, so the two builds agree (T-3033)."""
    parts = sorted(poly_parts(unit), key=lambda p: -p.area)
    return [p for p in parts[1:] if p.area / 1e6 < ENCLOSED_KM2]


def row_gb_units(row, sources):
    """[Mollweide geometry] of the row's own geoBoundaries units (`gb_source`)."""
    return [g for iso, ids in row["units"].items() if sources[iso]["kind"] == "geoBoundaries"
            for uid, _, g in gb_source(iso, sources) if uid in set(ids)]


def row_shell(row, sources):
    """The row's geoBoundaries units united, holes filled (Mollweide): all of them, so a ring of units the build's box
    would cut is closed."""
    return without_holes(unite(row_gb_units(row, sources)))


def host_of(part, near, exclude, shell_of):
    """The row the part (Mollweide) is enclosed by: of the rows whose units in `near` ([(id, name, Mollweide geometry,
    row ids)]) meet it, less `exclude` (its own rows), the one whose shell (`shell_of(row id)`, a `row_shell`) is the
    smallest holding it, since a row can lie in another's holes; None when none holds it. Owner and host builds both
    ask it of the same unit's part, so they name the same row."""
    rows = sorted({r for _, _, g, rids in near if holds(g, "intersects", part) for r in rids} - set(exclude))
    inside = [(shell_of(r).area, r) for r in rows if holds(part, "within", shell_of(r))]
    return min(inside)[1] if inside else None


class Shells:
    """Each plan row's `row_shell` by row id, worked out once: `host_of`'s shell_of. `row` (with its sources) stands
    in for the plan's row of its id: the row being built."""
    def __init__(self, row=None, sources=None):
        import plan_config
        rows, self.sources = plan_config.load()
        self.row = {r["id"]: r for r in rows}
        self._memo = {row["id"]: row_shell(row, sources)} if row else {}

    def __call__(self, rid):
        if rid not in self._memo:
            self._memo[rid] = row_shell(self.row[rid], self.sources)
        return self._memo[rid]


def enclosed_strays(row, sources):
    """{other row id: ([Mollweide parts], that row's land)}: the `stray_parts` of the row's own units that another row
    encloses (`host_of`), with the land that row's build keeps there (its units and these parts), when the row (or the
    row a test row stands for) is in ENCLOSED_ROWS."""
    owner = row.get("test_of") or row["id"]
    if owner not in ENCLOSED_ROWS:
        return {}
    small = [p for g in row_gb_units(row, sources) for p in stray_parts(g)]
    if not small:
        return {}
    near, shells, got = other_units(row, sources, unite(small)), Shells(), {}
    for p in small:
        rid = host_of(p, near, {owner, row["id"]}, shells)
        if rid:
            got.setdefault(rid, []).append(p)
    return {rid: (ps, unite(row_gb_units(shells.row[rid], shells.sources) + ps)) for rid, ps in sorted(got.items())}


def leave_enclosed(cid, whole, strays, lat0):
    """whole (lon/lat) less its parts, but the biggest, under ENCLOSED_KM2 that meet a row's `enclosed_strays` and lie
    within the land that row keeps there, give or take ENCLOSED_SLACK_M (OSM's line and geoBoundaries' differ): that
    row's build takes them in, and until then they are in no zone. A part reaching past that land stays, so none of it
    is lost to both zones."""
    if not strays:
        return whole
    import world_plan as wp
    hosts = {rid: (unite(ps), land.buffer(ENCLOSED_SLACK_M)) for rid, (ps, land) in strays.items()}
    parts = sorted(poly_parts(whole), key=lambda p: -p.area)
    keep, left = parts[:1], {}
    for p in parts[1:]:
        rid = None
        if km2(p, lat0) < ENCLOSED_KM2:
            pm = polygonal(wp.to_moll(p))
            rid = next((r for r, (s, land) in hosts.items() if holds(pm, "within", land) and holds(pm, "intersects", s)
                        and overlay(pm, "intersection", s).area > 0), None)
        if rid:
            left.setdefault(rid, []).append(p)
        else:
            keep.append(p)
    for rid, ps in left.items():
        print(f"  {cid}: {len(ps)} enclosed pieces, {sum(km2(p, lat0) for p in ps):.1f} km2, "
              f"{sum(_people_many(ps)):,.0f} people, left to {rid} (for its next build)", flush=True)
    return unite(keep) if left else whole


def fill_strips(candidates, filled):
    """[(key, polygon)] of uncovered parts of a row's own units (each below `_needs_fill`) that touch land
    the row already fills from its plan polygons, iterated so a chain of touching strips fills too (T-5060).
    candidates: [(key, uncovered geometry)]; filled: union of the land already filled."""
    if not candidates or filled.is_empty:
        return []
    rem = [(key, poly_parts(rest)) for key, rest in candidates]
    taken = {key: [] for key, _ in rem}
    grow = filled
    while True:
        added = []
        shapely.prepare(grow)
        for key, parts in rem:
            keep = []
            for p in parts:
                if shapely.dwithin(p, grow, STRIP_TOUCH_DEG):
                    taken[key].append(p)
                    added.append(p)
                else:
                    keep.append(p)
            parts[:] = keep
        if not added:
            break
        grow = unite([grow] + added)
    return [(key, unite(taken[key])) for key, _ in rem if taken[key]]


def held_land(whole, others, own, lat0):
    """(whole less the land it holds of other plan rows' units, [(unit name, km2 cut)]). others: [(name, lon/lat
    polygon clipped to land[, row ids])]; own: the row's own units. A unit is cut where whole holds enough of it
    outside own (`_needs_fill`: REST_MIN of the unit or REST_MIN_KM2 on huge units) that its row's own build fills
    from the plan polygon (`build`), so the land stays in a zone and that row is not split by it (T-3033). A thinner
    overlap along a shared border stays (OSM's line), unless it touches land already cut for the same row (which that
    row's build fills too, `fill_strips`) or is left stranded off own by those cuts (T-5060)."""
    cuts, names = [], []
    cut_by_row, small = {}, []
    shapely.prepare(whole)
    for item in others:
        name, g = item[0], item[1]
        rids = item[2] if len(item) > 2 else ()
        if isinstance(rids, str):
            rids = (rids,)
        if g.is_empty or not holds(whole, "intersects", g):
            continue
        piece = overlay(overlay(g, "intersection", whole), "difference", own)
        a = km2(piece, lat0)
        if a <= 0:
            continue
        if _needs_fill(a, km2(g, lat0)):
            cuts.append(piece)
            names.append((name, a))
            for rid in rids:
                cut_by_row.setdefault(rid, []).append(piece)
        else:
            small.append((name, rids, piece))
    if not cuts:
        return whole, []
    extra = {i: [] for i in range(len(small))}
    if small and cut_by_row:
        rem = [(i, rids, poly_parts(piece)) for i, (_, rids, piece) in enumerate(small) if rids]
        row_geom = {rid: unite(ps) for rid, ps in cut_by_row.items()}
        while True:
            added_by_row = {}
            for rg in row_geom.values():
                shapely.prepare(rg)
            for i, rids, parts in rem:
                rgs = [row_geom[r] for r in rids if r in row_geom]
                if not rgs:
                    continue
                keep = []
                for p in parts:
                    if any(shapely.dwithin(p, rg, STRIP_TOUCH_DEG) for rg in rgs):
                        extra[i].append(p)
                        cuts.append(p)
                        for r in rids:
                            added_by_row.setdefault(r, []).append(p)
                    else:
                        keep.append(p)
                parts[:] = keep
            if not added_by_row:
                break
            for r, ps in added_by_row.items():
                row_geom[r] = unite(([row_geom[r]] if r in row_geom else []) + ps)
    cut_union = unite(cuts)
    rest = overlay(whole, "difference", cut_union)
    if not own.is_empty:
        shapely.prepare(cut_union)
        shapely.prepare(own)
        stranded = [q for q in poly_parts(rest)
                    if shapely.dwithin(q, cut_union, STRIP_TOUCH_DEG)
                    and not (holds(own, "intersects", q) and overlay(q, "intersection", own).area > 1e-12)]
        if stranded:
            stranded_u = unite(stranded)
            rest = overlay(rest, "difference", stranded_u)
            shapely.prepare(stranded_u)
            for i, (_, _, piece) in enumerate(small):
                if holds(stranded_u, "intersects", piece):
                    hit = overlay(piece, "intersection", stranded_u)
                    if not hit.is_empty:
                        extra[i].append(hit)
    for i, (name, _, _) in enumerate(small):
        if extra[i]:
            a = km2(unite(extra[i]), lat0)
            if a > 0:
                names.append((name, a))
    return rest, names


def foreign(row, sources, units, admin, picks):
    """Drop from each several-relation pick the relations that hold half or more of another plan
    row's unit: geoBoundaries draws some city districts far smaller than OSM, so OSM's district lies
    mostly inside the neighbouring county and joined it, taking the city's centre (T-897: Yingkou's
    Zhanqian into Dashiqiao's zone, Qitaihe's Xinxing into Bin's). A unit left uncovered keeps its own
    polygon there (REST_MIN), as any unit does."""
    multi = sorted({i for idx, _ in picks if len(idx) > 1 for i in idx})
    if not multi:
        return picks
    import world_plan as wp
    rel = {i: polygonal(wp.to_moll(admin.geometry.iloc[i])) for i in multi}
    held = {}
    for uid, name, g, _ in other_units(row, sources, unite(list(rel.values())).envelope):
        for i, rg in rel.items():
            if g.area > 0 and overlay(g, "intersection", rg).area >= 0.5 * g.area:
                held.setdefault(i, []).append(name)
    if not held:
        return picks
    out = []
    for (uid, gname, _, _), (idx, iou) in zip(units, picks):
        keep = [i for i in idx if i not in held] if len(idx) > 1 else idx
        if keep and len(keep) < len(idx):
            for i in idx:
                if i in held:
                    print(f"  {row['id']}: {gname} leaves out OSM r{admin.osm_id.iloc[i]} {admin['name'].iloc[i]}, "
                          f"which holds most of another row's {', '.join(held[i])}", flush=True)
            out.append((keep, iou))
        else:
            out.append((idx, iou))
    return out


def enclaves(row, sources, holes):
    """Of the outline's holes, what other plan rows' units cover (a city's districts ringed by the
    counties of a zone built before them took them in: Hengyang inside Hengnan, T-897), but for the `stray_parts` of
    an ENCLOSED_ROWS row's unit that this row encloses (`host_of`), which it takes in. Lon/lat."""
    if holes.is_empty:
        return shapely.Polygon()
    import world_plan as wp
    hm = polygonal(wp.to_moll(holes))
    others = other_units(row, sources, hm)
    small = {i: stray_parts(g) for i, (_, _, g, rids) in enumerate(others) if ENCLOSED_ROWS & set(rids)}
    if any(small.values()):
        # the units meeting each part, as the owner's build finds them (`enclosed_strays`), this row's own among them
        near = other_units(row, sources, unite([p for ps in small.values() for p in ps])) + [
            (row["id"], row.get("name", ""), unite(row_gb_units(row, sources)), (row["id"],))]
        shells = Shells(row, sources)
    out, taken = [], {}
    for i, (_, _, g, rids) in enumerate(others):
        if small.get(i):
            stray = [p for p in small[i] if host_of(p, near, rids, shells) == row["id"]]
            if stray:
                for rid in ENCLOSED_ROWS & set(rids):
                    taken[rid] = taken.get(rid, 0) + sum(1 for p in stray if overlay(p, "intersection", hm).area > 0)
                g = overlay(g, "difference", unite(stray))
        out.append(polygonal(wp.to_ll(overlay(g, "intersection", hm))))
    taken = {r: n for r, n in sorted(taken.items()) if n}
    if taken:
        print(f"  {row['id']}: {sum(taken.values())} enclosed pieces of other rows' units taken in ("
              + ", ".join(f"{r} {n}" for r, n in taken.items()) + ")", flush=True)
    got = unite(out) if out else shapely.Polygon()
    if not got.is_empty:
        print(f"  {row['id']}: {km2(got, (row['bbox'][1] + row['bbox'][3]) / 2):,.0f} km2 of other rows' units "
              "inside its outline left out", flush=True)
    return got


def pack_boxes(paths):
    """{path: the outline file's bounding box}, from BOXES where its size and time match the file's,
    else read (and BOXES rewritten)."""
    import shared_lock
    try:
        old = shared_lock.read_json(BOXES)
    except (OSError, ValueError):
        old = {}
    out, fresh = {}, 0
    for path in paths:
        name, st = os.path.basename(path), os.stat(path)
        e = old.get(name)
        if e and e[0] == st.st_size and e[1] == st.st_mtime_ns:
            out[path] = e[2]
            continue
        with open(path, encoding="utf-8") as f:
            fc = json.load(f)
        e = [st.st_size, st.st_mtime_ns, shapely.total_bounds([shape(ft["geometry"]) for ft in fc["features"]]).tolist()]
        old[name], out[path], fresh = e, e[2], fresh + 1
    gone = set(old) - {os.path.basename(p) for p in paths}
    if fresh or gone:
        for k in gone:
            del old[k]
        try:
            os.makedirs(os.path.dirname(BOXES), exist_ok=True)
            shared_lock.write_atomic(BOXES, json.dumps(old))
        except OSError:
            pass  # another build is writing it; the next build writes it again
    return out


def cut_packs(g, skip, boxes=None):
    """g less every existing pack's outline it meets (packs never overlap). Only outlines whose box
    meets g's are read (T-963). Each shape is cut on its own through `overlay`, never unioned first, so
    an invalid or not-noded neighbour (T-5606: Sharof Rashidov) can't stop a build."""
    import glob
    if g.is_empty:
        return g
    gb = g.bounds
    if boxes is None:
        boxes = pack_boxes(glob.glob(os.path.join(PACKS, "*.boundary.geojson")))
    for path, (w, s, e, n) in boxes.items():
        if os.path.basename(path).split(".")[0] in skip:
            continue
        if w > gb[2] or e < gb[0] or s > gb[3] or n < gb[1]:
            continue
        with open(path, encoding="utf-8") as f:
            fc = json.load(f)
        for ft in fc["features"]:
            q = polygonal(shape(ft["geometry"]))
            if holds(q, "intersects", g):
                g = overlay(g, "difference", q)
    return g


def boundary_file(cid, row, sources):
    """tier0's `boundary_file`: the outline's path, built if missing."""
    path = os.path.join(b.WORK, f"{cid}.outline.geojson")
    return path if os.path.exists(path) else build(cid, row, sources)


def latin_names(cid):
    """True when most of the units' OSM names are not in Latin script (places.py then shows
    name:en and the like); None when no unit has an OSM name (places.py then reads the places')."""
    with open(os.path.join(b.WORK, f"{cid}.units.geojson"), encoding="utf-8") as f:
        names = [ft["properties"]["local"] for ft in json.load(f)["features"] if ft["properties"]["local"]]
    if not names:
        return None
    return sum(not latin(x) for x in names) > len(names) / 2


if __name__ == "__main__":
    import plan_config
    cid = sys.argv[1]
    rows, sources = plan_config.load(sys.argv[2] if len(sys.argv) > 2 else plan_config.PLAN)
    row = next(r for r in rows if r["id"] == cid)
    path = build(cid, row, sources)
    with open(os.path.join(b.WORK, f"{cid}.units.geojson"), encoding="utf-8") as f:
        for ft in json.load(f)["features"]:
            p = ft["properties"]
            print(f"  {p['name']}: {p['source']}, level {p.get('admin_level', '-')}, match {p['match']}")
