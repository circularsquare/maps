"""New zones map: one image of all the ground a release adds, for the release post.

    venv\\Scripts\\python.exe trainworld/tools/release/new_zones_map.py --version v0.4.0

Run from the maps root. Writes artifacts/trainworld/review/<version>-new-zones.png (2400x1350).

  --channel live (default) or beta. Compare with the outlines.json this channel's page loads now (a download).
  --before  a local outlines.json to compare with instead.
  --after   the outlines.json about to ship. Default trainworld/data/packs/outlines.json.
  --title   the heading. Default "new zones in <version>".
  --grid    four equal panels in a 2x2 grid (the biggest cluster and the next three), not one big map and insets.
  --world   one map of the world without names, small places ringed (ring_small): for a release that adds in many places.
  --out     the png. Default as above, or the worker's scratch folder in a worker run.

New means ground no zone covered in --before, whatever the zones' ids (new_ground); everything else is drawn as
already in the game. It prints the new land by country and what it dropped as slivers. The new places are grouped into
clusters (single linkage, about 1000 km); the biggest cluster gets the main map and up to three more clusters, by new
area, get insets named after the countries holding their new land (largest first). Each map is a Lambert
azimuthal equal-area projection centred on its cluster.
A cluster under 1.5% of the new area, or already inside the main map, gets no inset. With nothing new
the script says so and writes nothing. Reads data only; nothing in data/packs or data/raw changes.
"""

import argparse
import gzip
import json
import math
import os
import re
import sys
import textwrap
import urllib.request
import warnings
from itertools import combinations
from pathlib import Path

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.patches import Circle, Rectangle
from pyproj import CRS, Transformer
from shapely import STRtree, box, get_parts, make_valid
from shapely.geometry import Point, Polygon
from shapely.ops import transform, unary_union

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
TW = os.path.dirname(os.path.dirname(HERE))
MAPS = os.path.dirname(TW)
sys.path.insert(0, os.path.join(TW, "pipeline"))
sys.path.insert(0, os.path.join(TW, "tools"))
import freeze  # noqa: E402
import twpaths  # noqa: E402
import world_water  # noqa: E402

RAW = os.path.join(TW, "data", "raw", "world_field")

W, H = 2400, 1350
BG, LAND, MUTED, NEW, EDGE, INK = "#dfe9f1", "#f3f0e8", "#a9bccf", "#ee4b2b", "#ffffff", "#3a4350"
NEW_EDGE = "#c23a1e"
SLIVER_KM = 2  # new land narrower than this is a redrawn coast or border
NEW_MIN_KM2 = 25  # and so is a scrap of new land smaller than this
LINK_DEG = 9.0  # clusters join when their boxes are closer than this (about 1000 km)
INSET_MIN_SHARE = 0.015
WORLD = "+proj=eqearth +lon_0=0 +datum=WGS84 +units=m +no_defs"
ISLAND_MIN_KM2 = 50  # with its sea: a zone takes 5 km round it (zone_water.REACH_M), so an islet makes about 80
ISLAND_GAP_DEG = 0.005  # clear of an old zone by more than the outlines' 300 m simplification
ISLAND_LINK_DEG = 2.0  # islands closer than this are one group
RING_PX = 12  # on the world map, new land smaller than this gets a ring (ring_small)
RING_MIN_KM2 = 800
NEW_COUNTRY_SHARE = 0.5
FONTS = [os.path.expanduser("~/AppData/Local/Microsoft/Windows/Fonts/Nunito-Regular.ttf"),
         "C:/Windows/Fonts/Nunito-Regular.ttf"]


def fetch(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=120) as r:
        return r.read()


def served_outlines(channel):
    """The address of the outlines.json the channel's page loads. A build's or a freeze's own copy can hold other
    zones than the game people play, whatever its version says."""
    page = f"https://anita.garden/{freeze.CHANNELS[channel]}/"
    tag = re.search(r'name="tw-data"\s+content="([^"]+)"', fetch(page).decode("utf-8"))
    if not tag:
        sys.exit(f"{page} names no data folder (tw-data). Pass --before <outlines.json>.")
    return tag[1].rstrip("/") + "/outlines.json"


def load_zones(source):
    """{zone id: its outline} from a path or address; the format is at the top of pipeline/zone_outlines.py."""
    b = fetch(source) if str(source).startswith("https://") else Path(source).read_bytes()
    d = json.loads(gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b)
    zones = {}
    for z, rings in d["zones"].items():
        pts = [np.array(r, dtype=float).reshape(-1, 2).cumsum(axis=0) / d["q"] for r in rings]
        zones[z] = unary_union([make_valid(Polygon(p)) for p in pts if len(p) >= 3])
    return zones


def laea(lon, lat):
    return CRS.from_proj4(f"+proj=laea +lat_0={lat:.4f} +lon_0={lon:.4f} +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs")


def project(geom, crs):
    t = Transformer.from_crs(4326, crs, always_xy=True).transform
    return transform(t, geom)


def cos_area(g):
    return g.area * math.cos(math.radians(g.centroid.y))


def km2(g):
    return project(g, 6933).area / 1e6


def polygons(g):
    return [p for p in get_parts(g) if p.geom_type == "Polygon" and p.area > 0]


def overlap(g, tree):
    """What of g the tree's shapes cover."""
    hit = tree.query(g, predicate="intersects")
    return g.intersection(unary_union(tree.geometries[hit])) if len(hit) else Polygon()


def wide(g):
    """The parts of g at least SLIVER_KM wide."""
    if g.is_empty:
        return g
    c, r = g.centroid, SLIVER_KM * 500
    crs = laea(c.x, c.y)
    back = Transformer.from_crs(crs, 4326, always_xy=True).transform
    return make_valid(transform(back, project(g, crs).buffer(-r).buffer(r))).intersection(make_valid(g))


def is_sliver(g):
    return km2(wide(g)) < NEW_MIN_KM2


def new_ground(before, after, land, lakes):
    """{zone: its new ground}, the new islands in it, and the pieces of new ground dropped as slivers.

    New ground is what the zones cover after and no zone covered before, whatever their ids. Lakes are no ground: a
    redraw that shares a lake out among its shore zones adds nothing. Narrow strips come off, and a connected piece
    of the rest counts when its land is no sliver; it then keeps the sea its zones take off its coast. An island clear
    of every old zone counts whole, however small: the countries file lacks many islets, so it is known by its sea."""
    old, water, dry = STRtree(list(before.values())), STRtree(lakes), STRtree(land)
    raw = {}
    for z, g in after.items():
        if z in before and g.equals(before[z]):
            continue
        d = g.difference(overlap(g, old))
        d = d.difference(overlap(d, water))
        if polygons(d):
            raw[z] = unary_union(polygons(d))
    kept, islands, dropped = [], [], []
    for p in polygons(unary_union(list(raw.values()))):
        if (km2(p) >= ISLAND_MIN_KM2 and not len(old.query(p, predicate="dwithin", distance=ISLAND_GAP_DEG))
                and not len(dry.query(p.boundary, predicate="intersects"))):
            islands.append(p)
            continue
        good = [q for q in polygons(wide(p)) if not is_sliver(overlap(q, dry))]
        kept += good
        dropped += polygons(p.difference(unary_union(good)))
    if not kept + islands:
        return {}, [], dropped
    tree = STRtree(kept + islands)
    new = {z: polygons(overlap(g, tree)) for z, g in raw.items()}
    return {z: unary_union(g) for z, g in new.items() if g}, islands, dropped


def cluster(pieces, link=LINK_DEG):
    """Single linkage on bounding boxes in lon-scaled degrees."""
    n = len(pieces)
    bb = np.array([p.bounds for p in pieces])
    lat = np.clip((bb[:, 1] + bb[:, 3]) / 2, -80, 80)
    sc = np.cos(np.radians(lat))
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        s = (sc[i] + sc[i:]) / 2
        dx = np.maximum(0, np.maximum(bb[i, 0] - bb[i:, 2], bb[i:, 0] - bb[i, 2]))
        dx = np.minimum(dx, 360 - dx) * s
        dy = np.maximum(0, np.maximum(bb[i, 1] - bb[i:, 3], bb[i:, 1] - bb[i, 3]))
        for j in np.nonzero(np.hypot(dx, dy) < link)[0] + i:
            parent[find(j)] = find(i)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def circ_mean_lon(lons, w):
    a = np.radians(lons)
    return math.degrees(math.atan2(np.sum(w * np.sin(a)), np.sum(w * np.cos(a))))


def frame_for(geoms, aspect, pad=0.10, min_m=30000, crs=None):
    """Equal-area crs centred on the geoms unless one is given, and an (x0,y0,x1,y1) frame with the axes' aspect."""
    if crs is None:
        cs = [g.representative_point() for g in geoms]
        w = np.array([cos_area(g) for g in geoms])
        lon = circ_mean_lon(np.array([c.x for c in cs]), w)
        crs = laea(lon, float(np.average([c.y for c in cs], weights=w)))
    pg = [project(g, crs) for g in geoms]
    b = np.array([g.bounds for g in pg])  # bounds only: a union fails on invalid outlines
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bw, bh = max(x1 - x0, min_m), max(y1 - y0, min_m)
    bw, bh = bw * (1 + 2 * pad), bh * (1 + 2 * pad)
    if bw / bh < aspect:
        bw = bh * aspect
    else:
        bh = bw / aspect
    return crs, (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)


def frame_lonlat(crs, fr):
    """The frame as a lon/lat polygon (edges densified), for choosing what to draw."""
    x0, y0, x1, y1 = fr
    xs = np.linspace(x0, x1, 40)
    ys = np.linspace(y0, y1, 40)
    ring = [(x, y0) for x in xs] + [(x1, y) for y in ys] + [(x, y1) for x in xs[::-1]] + [(x0, y) for y in ys[::-1]]
    t = Transformer.from_crs(crs, 4326, always_xy=True).transform
    pts = [t(x, y) for x, y in ring]
    return Polygon(pts).buffer(0)


def main():
    ap = argparse.ArgumentParser(description="image of the zones a release adds")
    ap.add_argument("--version", required=True, help="e.g. v0.4.0 (title and file name)")
    ap.add_argument("--channel", choices=freeze.CHANNELS, default="live")
    ap.add_argument("--before", help="local outlines.json path (default: what the channel's page loads)")
    ap.add_argument("--after", default=os.path.join(TW, "data", "packs", "outlines.json"))
    ap.add_argument("--title", help='image title (default: "new zones in <version>")')
    layout = ap.add_mutually_exclusive_group()
    layout.add_argument("--grid", action="store_true", help="2x2 equal panels")
    layout.add_argument("--world", action="store_true", help="one world map, small places ringed")
    ap.add_argument("--out")
    a = ap.parse_args()
    folder = (twpaths.scratch(twpaths.worker_tree()) if twpaths.worker_run()
              else os.path.join(MAPS, "artifacts", "trainworld", "review"))
    out = a.out or os.path.join(folder, f"{a.version}-new-zones.png")

    before = a.before or served_outlines(a.channel)
    zb, za = load_zones(before), load_zones(a.after)
    print(f"before: {before}, {len(zb)} zones")
    cty = gpd.read_file("zip://" + os.path.join(RAW, "ne_10m_admin_0_countries.zip"))
    parts = country_parts(cty)
    lakes = make_valid(gpd.read_file(world_water.LAKES).geometry.values)
    new, islands, dropped = new_ground(zb, za, parts.geometry.values, lakes)
    new_ids = set(za) - set(zb)
    print(f"{len(za)} zones now, {len(zb)} before: {len(new)} with new ground; "
          f"{len(new_ids)} new ids, {len(new_ids - set(new))} of them with no new ground")
    pieces = list(new.values())
    added = {k: g for k, g in by_country(pieces, parts).items() if not is_sliver(g)}
    print("dropped as slivers, km2 of land: " + ", ".join(
        f"{k} {km2(v):,.1f}" + ("" if k in added else " (nothing kept there)")
        for k, v in by_country(dropped, parts).items() if km2(v) >= 1))
    if not new:
        print("no new ground; nothing written")
        return
    print("new land, km2:")
    for name, area in added.items():
        print(f"  {name}: {km2(area):,.0f}")

    groups = cluster(pieces)
    total = sum(cos_area(p) for p in pieces)
    clus = sorted(({"idx": g, "geoms": [pieces[i] for i in g], "area": sum(cos_area(pieces[i]) for i in g)} for g in groups),
                  key=lambda c: -c["area"])

    # layout: main left, insets stacked right
    def axes_aspect(pos):
        return pos[2] * W / (pos[3] * H)

    land = gpd.read_file("zip://" + os.path.join(RAW, "ne_10m_land.zip"))

    def pos_main(n_ins):
        return [0.015, 0.02, 0.66, 0.86] if n_ins else [0.015, 0.02, 0.97, 0.86]

    main = clus[0]
    mpos_wide = pos_main(1)
    main["crs"], main["frame"] = frame_for(main["geoms"], axes_aspect(mpos_wide))
    main["poly"] = frame_lonlat(main["crs"], main["frame"])
    insets = []
    for c in clus[1:]:
        if len(insets) == 3 or c["area"] < INSET_MIN_SHARE * total:
            continue
        if all(main["poly"].intersects(g) for g in c["geoms"]):
            continue
        insets.append(c)
    n = len(insets)
    mpos = pos_main(n)
    if n == 0:
        main["crs"], main["frame"] = frame_for(main["geoms"], axes_aspect(mpos))
        main["poly"] = frame_lonlat(main["crs"], main["frame"])
    gap = 0.02
    ih = (0.96 - gap * (n - 1)) / max(n, 1)
    for k, c in enumerate(insets):
        c["pos"] = [0.69, 0.98 - (k + 1) * ih - k * gap, 0.295, ih]
        c["crs"], c["frame"] = frame_for(c["geoms"], axes_aspect(c["pos"]), pad=0.12)
        c["poly"] = frame_lonlat(c["crs"], c["frame"])
        c["name"] = name_for(c, parts)
    main["pos"] = mpos
    if a.grid:
        insets = [c for c in clus[1:4] if c["area"] >= INSET_MIN_SHARE * total]
        gw, gh, x0g, y0g = 0.0075, 0.02, 0.015, 0.02
        pw, ph = (0.97 - gw) / 2, (0.86 - gh) / 2
        panels = [main] + insets
        for k, c in enumerate(panels):
            col, row = k % 2, k // 2
            c["pos"] = [x0g + col * (pw + gw), y0g + (1 - row) * (ph + gh), pw, ph]
            c["crs"], c["frame"] = frame_for(c["geoms"], axes_aspect(c["pos"]), pad=0.12)
            c["poly"] = frame_lonlat(c["crs"], c["frame"])
            c["name"] = name_for(c, parts)

    if a.world:
        insets = []
        main = {"idx": range(len(pieces)), "geoms": pieces, "pos": pos_main(0), "world": True}
        main["crs"], main["frame"] = frame_for(pieces, axes_aspect(main["pos"]), pad=0.04, crs=CRS.from_proj4(WORLD))
        main["poly"] = box(-180, -85, 180, 85)

    shown = {id(main)} | {id(c) for c in insets}
    for c in clus:
        if id(c) not in shown and not a.world:
            print(f"left out (small): {sum(1 for _ in c['idx'])} pieces, {100 * c['area'] / total:.1f}% of new area, "
                  f"near {name_for(c, parts)}")

    fontfile = next((f for f in FONTS if os.path.exists(f)), None)
    if fontfile:
        fm.fontManager.addfont(fontfile)
        plt.rcParams["font.family"] = "Nunito"
    else:
        print("Nunito not found; default font")

    fig = plt.figure(figsize=(W / 200, H / 200), dpi=200, facecolor="white")
    for spec, lw in [(main, 0.35)] + [(c, 0.45) for c in insets]:
        ax = fig.add_axes(spec["pos"])
        ax.set_facecolor(BG)
        crs, poly, world = spec["crs"], spec["poly"], "world" in spec
        gl = land[land.intersects(poly)].geometry.intersection(poly)
        gpd.GeoSeries(gl.values, crs=4326).to_crs(crs).plot(ax=ax, color=LAND, lw=0)
        cb = cty[cty.intersects(poly)].geometry.boundary.intersection(poly)
        gpd.GeoSeries(cb.values, crs=4326).to_crs(crs).plot(ax=ax, color="#d6d1c4", lw=0.4)
        zs = [g for g in za.values() if g.intersects(poly)]
        if zs:
            # at world scale zone edges would turn whole countries white, so only country borders are drawn there
            gpd.GeoSeries(zs, crs=4326).to_crs(crs).plot(ax=ax, color=MUTED, edgecolor=MUTED if world else EDGE, lw=lw)
            if world:
                gpd.GeoSeries(cb.values, crs=4326).to_crs(crs).plot(ax=ax, color=EDGE, lw=lw)
        # edges between two new zones are a thin darker red, the outline against the rest stays white
        nw = [g for g in pieces if g.intersects(poly)]
        if nw:
            pn = gpd.GeoSeries(nw, crs=4326).to_crs(crs)
            if world:
                pn.plot(ax=ax, color=NEW, edgecolor=NEW, lw=0.5, zorder=3)
                # a white line along a small piece would hide it, so over the red only the borders between two countries'
                # new land are drawn; 0.01 degrees closes the gaps the cuts leave between them
                meet = [x.boundary.intersection(y.buffer(0.01)) for x, y in combinations(added.values(), 2) if x.distance(y) < 0.01]
                if meet:
                    gpd.GeoSeries(meet, crs=4326).to_crs(crs).plot(ax=ax, color=EDGE, lw=0.6, zorder=4)
            else:
                pn.plot(ax=ax, color=NEW, edgecolor=NEW_EDGE, lw=0.2)
                pu = unary_union([g.buffer(0) for g in pn.values])
                gpd.GeoSeries([pu]).boundary.plot(ax=ax, color=EDGE, lw=lw)
        # zones cover lakes too; drawn as water, a lake reads as neither new nor already in the game
        wet = [g for g in lakes if g.intersects(poly)]
        if wet:
            gpd.GeoSeries(wet, crs=4326).to_crs(crs).plot(ax=ax, color=BG, lw=0)
        x0, y0, x1, y1 = spec["frame"]
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#9fb2c3")
            s.set_linewidth(0.8)
        if world:
            ring_small(ax, crs, added, islands, parts)
        if "name" in spec:
            ax.text(0.03, 0.04, spec["name"], transform=ax.transAxes, fontsize=9, color=INK, ha="left", va="bottom",
                    bbox=dict(fc="white", ec="none", alpha=0.8, pad=2))
    fig.text(0.02, 0.925, a.title or f"new zones in {a.version}", fontsize=24, color=INK, ha="left", va="center")
    for x, c, l in [(0.37, NEW, "new"), (0.44, MUTED, "already in the game")]:
        fig.patches.append(Rectangle((x, 0.913), 0.012, 0.024, transform=fig.transFigure, fc=c, ec="none"))
        fig.text(x + 0.017, 0.925, l, fontsize=12, color=INK, ha="left", va="center")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    if not a.world:
        print(f"main map: {name_for(main, parts)} ({len(main['idx'])} pieces)")
    for c in insets:
        print(f"inset: {c['name']} ({len(c['idx'])} pieces)")
    print(out)


COMMON = {"Lao PDR": "Laos", "Russian Federation": "Russia", "Republic of Korea": "South Korea",
          "Dem. Rep. Korea": "North Korea", "Brunei Darussalam": "Brunei", "Syrian Arab Republic": "Syria",
          "Viet Nam": "Vietnam", "Kyrgyz Republic": "Kyrgyzstan", "Slovak Republic": "Slovakia",
          "Republic of the Congo": "Congo", "Democratic Republic of the Congo": "DR Congo", "Cabo Verde": "Cape Verde"}
OVERSEAS = {"GF": "French Guiana", "MQ": "Martinique", "GP": "Guadeloupe", "RE": "Reunion", "YT": "Mayotte"}


def country_parts(cty):
    """One row per country part, with the common name (NAME_LONG: Dominican Republic). A part cut off from its
    country inside a multipolygon (French Guiana in France) is named from the populated places inside it:
    their own country row by ISO code, else OVERSEAS, else their region name."""
    pp = gpd.read_file("zip://" + os.path.join(RAW, "ne_10m_populated_places_simple.zip"))
    by_iso = dict(zip(cty["ISO_A2"], cty["NAME_LONG"]))
    ex = cty[["NAME", "NAME_LONG", "geometry"]].explode(index_parts=False).reset_index(drop=True)
    ex["name"] = ex["NAME_LONG"].replace(COMMON)
    ex["a"] = ex.geometry.area
    big = ex.groupby("NAME")["a"].transform("max")
    far = ex[ex["a"] < big]
    hit = gpd.sjoin(pp[["iso_a2", "adm1name", "geometry"]], far[["geometry"]], predicate="within")
    for idx, grp in hit.groupby("index_right"):
        iso = grp["iso_a2"].value_counts().index[0]
        nm = by_iso.get(iso) or OVERSEAS.get(iso) or (grp["adm1name"].dropna().iloc[0] if grp["adm1name"].notna().any() else None)
        if nm and nm != ex.at[idx, "NAME_LONG"]:
            ex.at[idx, "name"] = COMMON.get(nm, nm)
    return ex[["name", "geometry"]]


def by_country(geoms, parts):
    """{country: its land in the geoms}, largest first. Zones and countries come from sources whose borders differ by
    up to a few km, so each connected piece goes whole to the country holding most of it."""
    held = {}
    for p in [p for g in geoms for p in polygons(g)]:
        share = {}
        for i in parts.sindex.query(p, predicate="intersects"):
            row = parts.iloc[i]
            share.setdefault(row["name"], []).extend(polygons(p.intersection(row.geometry)))
        area = {k: sum(x.area for x in v) for k, v in share.items()}
        if any(area.values()):
            held.setdefault(max(area, key=area.get), []).extend(x for v in share.values() for x in v)
    land = {k: unary_union(v) for k, v in held.items()}
    size = {k: km2(g) for k, g in land.items()}
    return {k: land[k] for k in sorted(land, key=size.get, reverse=True)}


def name_for(c, parts):
    """Every country with new land in a cluster, largest first, lowercase."""
    names = [k.lower() for k, g in by_country(c["geoms"], parts).items() if not is_sliver(g)]
    return textwrap.fill(", ".join(names), 60)


def ring_small(ax, crs, added, islands, parts):
    """Rings round new land too small to notice: one round each group of new islands, and one round a country's largest
    other piece when that is RING_MIN_KM2 or the country is new to the game (NEW_COUNTRY_SHARE of it is new). What is
    left without one is mostly strips where a zone's edge moved, or lies against red that is large enough to see."""
    px = ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0]
    # red large enough to see draws the eye to what lies against it, so nothing there needs a ring
    red = polygons(unary_union([project(g, crs).buffer(0) for g in added.values()]))
    plain = [p for p in red if math.sqrt(p.area) * px >= RING_PX]

    def ring(geoms, label):
        shapes = [project(g, crs) for g in geoms]
        if math.sqrt(max(s.area for s in shapes)) * px >= RING_PX:
            return
        x0, y0, x1, y1 = unary_union([box(*s.bounds) for s in shapes]).bounds
        r = max(math.hypot(x1 - x0, y1 - y0) / 2 + 3 / px, 10 / px)
        if any(Point((x0 + x1) / 2, (y0 + y1) / 2).distance(p) < r for p in plain):
            return
        ax.add_patch(Circle(((x0 + x1) / 2, (y0 + y1) / 2), r, fc="none", ec=NEW_EDGE, lw=0.9, zorder=6))
        c = max(geoms, key=lambda g: g.area).representative_point()
        print(f"ring: {label}, {c.y:.1f} {c.x:.1f}, {sum(map(km2, geoms)):,.0f} km2 with sea")

    for group in cluster(islands, ISLAND_LINK_DEG) if islands else []:
        geoms = [islands[i] for i in group]
        near = parts.sindex.nearest(max(geoms, key=lambda g: g.area), return_all=False)[1][0]
        ring(geoms, f"new islands by {parts['name'].iloc[near]} ({len(geoms)} pieces)")
    sea = STRtree(islands)
    for name, g in added.items():
        rest = [p for p in polygons(g) if not len(sea.query(p, predicate="intersects"))]
        whole = sum(km2(p) for p in parts.geometry[parts["name"] == name])
        if rest:
            big = max(rest, key=km2)
            if km2(big) >= RING_MIN_KM2 or km2(g) >= NEW_COUNTRY_SHARE * whole:
                ring([big], name)


if __name__ == "__main__":
    main()
