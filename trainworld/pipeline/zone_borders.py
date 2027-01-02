"""Settle a run's outlines together before any pack reads one. docs/world-run.md, A planned city."""
import json
from functools import cache
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import mapping, shape

import osm_units as ou
import plan_config
import row_caches
from geom import clip, holds, overlay, polygonal, poly_parts, unite

PIECE_MAX_KM2 = 50
RECLAIM_MIN_KM2 = 0.1
REACH_KM = 2.5
EDGE = 0.90
TOUCH = 0.0009  # about 100 m, including the simplification of shipped lines
SHARED = 1e-9  # allow sub-millimetre rounding where a cut adds vertices to a shared line
ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with open(path, encoding="utf-8") as f:
        fc = json.load(f)
    return unite([polygonal(shape(ft["geometry"])) for ft in fc.get("features", [fc])])


def around(g, pad=0.08):
    w, s, e, n = g.bounds
    dx = pad / max(0.15, np.cos(np.radians((s + n) / 2)))
    return w - dx, s - pad, e + dx, n + pad


@cache
def mask(path):
    return read(path)


def own_side(iso, piece):
    """Never trace the boundary of excluded land, even for a piece partly on it."""
    import country_rules as rules
    for path, _ in rules.LEFT_OUT.values():
        if holds(mask(path), "intersects", piece):
            return shapely.Polygon()
    own = {iso}
    if iso in rules.LINES:
        path, side = rules.LINES[iso]
        own.update(c for c, (p, _) in rules.LINES.items() if p == path)
        piece = overlay(piece, "difference" if side == "out" else "intersection", mask(path))
        if piece.is_empty:
            return piece
    foreign = ou.foreign_land(own, around(piece, 0.001))
    return overlay(piece, "difference", foreign) if not foreign.is_empty else piece


def edge_of(p, lat):
    return shapely.transform(p.exterior, lambda a: a * [np.cos(np.radians(lat)), 1.0])


def border(edge, lands, water, tol):
    shares = {}
    open_edge = edge
    for i, land in lands.items():
        near = land.buffer(tol)
        length = overlay(edge, "intersection", near).length
        if length:
            shares[i] = length
            open_edge = overlay(open_edge, "difference", near)
    land_length = edge.length - open_edge.length
    coast = False
    if not water.is_empty:
        sea = water.buffer(tol)
        coast = holds(sea, "intersects", edge)
        open_edge = overlay(open_edge, "difference", sea)
    if open_edge.length > (1 - EDGE) * edge.length:
        return None
    # Reversing a ring or cutting it at a different vertex can change the last bits of a tied length.
    longest = max(shares.values(), default=0)
    host = next((i for i, length in shares.items() if longest - length <= SHARED), None)
    return host, land_length / edge.length, coast


def usable(p, coastal, lat):
    if coastal:
        return ou.km2(p, lat) >= RECLAIM_MIN_KM2
    # A shared line can appear after subtraction as a ring one floating-point step wide.
    return not shapely.set_precision(p, 1e-12).is_empty


def search_box(g, land=None):
    """Where a zone's gaps are looked for: its outline and its plan land. Packs are read by this box too, since land
    of a pack left unread would pass as a gap."""
    return shapely.box(*shapely.total_bounds([g, land]))


def reclaimed(geoms, sea, lat0, foreign=None, focus=None, planned=(), reach=None):
    """Find whole gaps before testing reach. A search window must never cut a long strip into pieces.

    `planned` is the plan units' land of each of geoms; `reach` is how far to look, when farther than focus."""
    if not geoms:
        return []
    if reach is None:
        reach = unite(geoms) if focus is None else focus
    bounds = around(reach)
    window = shapely.box(*bounds)
    gap = overlay(window, "difference", sea)
    for g in geoms:
        gap = polygonal(overlay(gap, "difference", g))
    shapely.prepare(sea)
    out = []
    for p in poly_parts(gap):
        # Use the same scale from either neighbour, including when two edge lengths nearly tie.
        lat = p.centroid.y
        area = ou.km2(p, lat)
        if holds(p, "intersects", window.boundary):
            continue
        coastal = holds(sea, "intersects", p.exterior)
        if not usable(p, coastal, lat):
            continue
        if not coastal and focus is not None and not shapely.dwithin(focus, p, SHARED):
            continue
        near = around(p, 0.001)
        held = {i: overlay(clip(h, *near), "intersection", p) for i, h in enumerate(planned)
                if not h.is_empty and shapely.dwithin(geoms[i], p, SHARED)}
        given = {i: ou.km2(h, lat) for i, h in held.items()}
        # Land no touching zone's units hold may be land the plan leaves out, so only a small piece of it is taken.
        # Units of two sources can overlap, so their union is what is held.
        nobodys = area - ou.km2(unite(list(held.values())), lat)
        if nobodys > PIECE_MAX_KM2:
            continue
        b = around(p, 0.03)
        local = ou._local(p, lat)
        land = {i: ou._local(clip(g, *b), lat) for i, g in enumerate(geoms) if holds(g, "intersects", shapely.box(*b))}
        if not land:
            continue
        # A coastal tolerance can span a whole inland sliver and give every neighbour the same length.
        result = border(edge_of(p, lat), land, ou._local(clip(sea, *b), lat), 0.0005 if coastal else SHARED)
        if not result:
            continue
        j, _, coast = result
        if given and max(given.values()) >= nobodys:
            j = max(given, key=given.get)
        if j is None:
            j = min(land, key=lambda i: local.distance(land[i]))
            if local.distance(land[j]) * 111 > ou.STRAIT_KM:
                continue
        elif coast and not holds(unite(list(land.values())).buffer(REACH_KM / 111), "covers", local):
            continue
        if foreign is not None:
            p = domestic(p, overlay(p, "difference", foreign))
            out.extend((j, q) for q in poly_parts(p) if usable(q, coastal, lat))
        else:
            out.append((j, p))
    return out


def domestic(piece, kept):
    # Natural Earth misses some reclaimed coast. A small remainder beyond a foreign shore belongs there too.
    return kept if kept.area > piece.area / 2 else shapely.Polygon()


def settle(outlines, countries, active=None, *, sea=None, reserved=(), loose=True, side=own_side, planned=None,
           reach=None):
    """In plan order. Fixed neighbours constrain both passes but can neither give nor receive land."""
    active = set(outlines if active is None else active)
    planned = planned or {}
    reach = reach or {i: search_box(outlines[i], planned.get(i)) for i in active
                      if i in outlines and not outlines[i].is_empty}
    waiting_gaps = {}
    zones = dict(outlines)
    keys = list(zones)
    order = {i: k for k, i in enumerate(keys)}
    index = shapely.STRtree(list(zones.values()))

    def neighbours(g):
        return [keys[j] for j in sorted(index.query(shapely.box(*around(g))))]

    def cut(i):
        g = zones[i]
        for j in neighbours(g):
            if j in active and order[j] >= order[i]:
                continue
            if holds(g, "intersects", zones[j]):
                g = polygonal(overlay(g, "difference", zones[j]))
        zones[i] = g

    for i in keys:
        if i in active and not zones[i].is_empty:
            cut(i)

    changes = []
    for i in keys:
        g = zones[i]
        if g.is_empty:
            continue
        parts = sorted(poly_parts(g), key=lambda p: -p.area)
        if len(parts) < 2:
            continue
        tree = shapely.STRtree(parts)
        for k, p in enumerate(parts[1:], 1):
            lat = p.centroid.y
            if ou.km2(p, lat) > PIECE_MAX_KM2:
                continue
            near = [j for j in neighbours(p) if j != i and countries[i] & countries[j]]
            if not near or (i not in active and active.isdisjoint(near)):
                continue
            b = around(p, 0.006)
            local = ou._local(p, lat)
            others = [ou._local(clip(parts[t], *b), lat) for t in tree.query(shapely.box(*b)) if t != k]
            if any(local.distance(q) * 111 <= 0.1 for q in others):
                continue
            neighbours_here = [j for j in near if holds(zones[j], "intersects", shapely.box(*b))]
            if not neighbours_here:
                continue
            # Water beyond the country masks may match more than one side. Never pool their edge lengths.
            sides = [c for c in sorted(countries[i]) if side(c, p).area >= p.area * (1 - 1e-8)]
            if len(sides) != 1:
                continue
            land = {j: ou._local(clip(zones[j], *b), lat) for j in neighbours_here if sides[0] in countries[j]}
            if not land:
                continue
            water = sea if sea is not None else ou.sea_union(p.bounds, lat)
            result = border(edge_of(p, lat), land, ou._local(clip(water, *b), lat), TOUCH)
            if not result:
                continue
            host, share, coast = result
            if host is None or share < 0.05 or (coast and any(local.distance(q) * 111 <= ou.STRAIT_KM for q in others)):
                continue
            changes.append((i, host, p))
            if i in active and host in active:
                zones[i] = polygonal(overlay(zones[i], "difference", p))
                zones[host] = polygonal(overlay(zones[host], "union", p))
    # Rejoining a cut ring can put vertices a fraction across its old edge. Keep plan priority there too.
    for a, b in sorted({tuple(sorted((a, b), key=order.get)) for a, b, _ in changes if a in active and b in active}):
        zones[b] = polygonal(overlay(zones[b], "difference", zones[a]))
    # Filling land can close another hole or put an islet within reach.
    revisit = active if loose else set()
    while revisit:
        changed = set()
        index = shapely.STRtree(list(zones.values()))
        for i in keys:
            if i not in revisit or zones[i].is_empty:
                continue
            g = zones[i]
            lat = g.centroid.y
            water = sea if sea is not None else ou.sea_union(reach[i].bounds, lat)
            ids = neighbours(reach[i])
            for j, p in reclaimed([zones[h] for h in ids], water, lat, focus=g, reach=reach[i],
                                  planned=[planned.get(h, shapely.Polygon()) for h in ids]):
                owner = ids[j]
                # Another zone of the run takes its own gaps on its turn.
                if owner != i and (owner in active or not shapely.dwithin(g, p, SHARED)):
                    continue
                if any(overlay(p, "intersection", q).area > 0 for q in reserved if holds(q, "intersects", p)):
                    continue
                kept = domestic(p, max((side(c, p) for c in countries[owner]), key=lambda q: q.area))
                for q in poly_parts(kept):
                    if not usable(q, holds(water, "intersects", p.exterior), p.centroid.y):
                        continue
                    if owner != i:
                        at = q.representative_point()
                        if (area := ou.km2(q, at.y)) >= RECLAIM_MIN_KM2:
                            waiting_gaps[owner, round(at.x, 3), round(at.y, 3)] = area
                        continue
                    changed.add(i)
                    changes.append((None, i, q))
                    zones[i] = polygonal(overlay(zones[i], "union", q))
        revisit = active & {j for i in changed for j in neighbours(zones[i])}
        # A union can add a vertex just over the line of a fixed or earlier neighbour.
        for i in keys:
            if i in revisit and not zones[i].is_empty:
                cut(i)
    for (owner, x, y), area in sorted(waiting_gaps.items()):
        print(f"Gap waits for {owner}, not in this run: {x}, {y}, {area:.1f} km2", flush=True)
    return zones, changes


@cache
def iso3s():
    import plan_sources
    return {v: k for k, v in plan_sources.iso2s().items()}


def borders(ids, drawn=None, fixed=(), *, loose=True, root=ROOT, fallback=None, test_of=None):
    rows, sources = plan_config.load(root / "pipeline/world_plan.json")
    by = {r["id"]: r for r in rows if r.get("id")}
    cities = {c["id"]: c for c in json.loads((root / "app/src/game/registry.json").read_text(encoding="utf-8"))["cities"]}
    active = set(ids)
    # A standalone one-row plan can live outside world_plan.json.
    replaced = {test_of} | {by[i].get("test_of") for i in active if i in by}
    packs = root / "data/packs"

    def pack(i):
        return read(packs / f"{i}.boundary.geojson")

    zones = dict(drawn) if drawn is not None else {i: pack(i) for i in cities if i in active}
    planned = ou.row_extents([by[i] for i in zones if i in by], sources, raw=True) if loose else {}
    reach = {i: search_box(g, planned.get(i)) for i, g in zones.items() if not g.is_empty}
    area = shapely.STRtree([shapely.box(*around(g)) for g in reach.values()])

    def nearby(box):
        return box and len(area.query(shapely.box(*box)))

    for i in fixed:
        if i not in zones and i not in replaced:
            zones[i] = pack(i)
    for i, c in cities.items():
        if i not in zones and i not in replaced and nearby(c["box"]):
            zones[i] = pack(i)
    ordered = {i: zones[i] for i in by if i in zones}
    ordered.update(zones)
    countries = {}
    for i in zones:
        r = by.get(i, {})
        code = (fallback or {}).get(i) or r.get("iso2") or cities.get(i, {}).get("country", "")
        countries[i] = set(r.get("units") or ()) or {iso3s().get(code.split("-")[0], code)}
    pending = [r for i, r in by.items() if i not in cities and i not in zones and r.get("units") and nearby(r.get("bbox"))]
    if loose:
        unread = [by[i] for i in zones if i in by and i not in planned]
        planned |= ou.row_extents(pending + unread, sources, raw=True)
    reserved = [planned[r["id"]] for r in pending if r["id"] in planned]
    # Guest units are more precise than Natural Earth for small countries on a coast.
    import guests
    guest_land = [(iso, g) for i in zones if len(countries[i]) > 1
                  if (group := guests.of(by[i], sources)) for iso, _, g in group.units]

    def country(iso, piece):
        kept = own_side(iso, piece)
        for other, g in guest_land:
            if other != iso and holds(g, "intersects", kept):
                kept = overlay(kept, "difference", g)
        return kept

    return settle(ordered, countries, active, reserved=reserved, loose=loose, side=country, planned=planned,
                  reach=reach)


def write(cid, g):
    path = Path(ou.b.WORK) / row_caches.SETTLED.format(cid)
    path.parent.mkdir(parents=True, exist_ok=True)
    return ou.write_features(str(path), [{"type": "Feature", "properties": {"city": cid}, "geometry": mapping(g)}])


def draw(cfg):
    path = cfg["boundary_file"]
    return read(path() if callable(path) else path)


def prepare(active, fixed):
    rows, sources = plan_config.load()
    drawn = {}
    ou.drawing = set(active)
    try:
        for r in rows:
            i = r.get("id")
            if i in ou.drawing:
                print(f"Drawing {i}", flush=True)
                drawn[i] = draw(plan_config.config(r, sources))
    finally:
        ou.drawing = frozenset()
    if set(drawn) != set(active):
        raise ValueError(f"missing rows {set(active) - set(drawn)}")
    zones, changes = borders(active, drawn, fixed)
    for i in active:
        write(i, zones[i])
    moves = []
    for owner, host, p in changes:
        if owner is None:
            continue
        if owner in drawn and host in drawn:
            moves.append({"from": owner, "to": host, "at": list(p.representative_point().coords[0])})
        else:
            print(f"Waiting for both {owner} and {host}", flush=True)
    return moves


def outline(cid, cfg):
    path = Path(ou.b.WORK) / row_caches.SETTLED.format(cid)
    if path.exists():
        return str(path)
    zones, _ = borders([cid], {cid: draw(cfg)}, fallback={cid: cfg.get("iso2")}, test_of=cfg.get("test_of"))
    return write(cid, zones[cid])


def missing(row):
    import osm_sweep
    files = []
    for ex in row["extracts"]:
        stem = ex.replace("/", "_")

        def have(ext):
            return (Path(ou.OSM) / (stem + ext)).exists()

        if not have(".osm.pbf") and not all(map(have, osm_sweep.CACHES)):
            files.append(stem + ".osm.pbf")
        if row.get("module") not in plan_config.MODULE_OUTLINES and not have(".admin.fgb"):
            files.append(stem + ".admin.fgb")
    return files


def has_cells(owner, piece):
    import h3
    from read_pack import load_pack
    _, arrays = load_pack(owner)
    ll = np.array([h3.cell_to_latlng(h3.int_to_str(int(c))) for c in arrays["h3"]])
    return bool(len(ll) and shapely.contains_xy(piece, ll[:, 1], ll[:, 0]).any())


def to_build(ids):
    ids = set(ids)
    rows = {r["id"]: r for r in plan_config.load()[0] if r.get("units")}
    _, changes = borders(ids)
    build, waiting, added = set(), {}, {}
    pairs = [(o, h, p) for o, h, p in changes if o and {o, h} <= ids]
    for owner, host, piece in changes:
        if not owner:
            added[host] = added.get(host, 0) + ou.km2(piece, piece.centroid.y)
    groups = [{i} for i, a in added.items() if a >= 1]
    groups.extend({o, h} for o, h, p in pairs if has_cells(o, p))
    for group in groups:
        if not group <= rows.keys():
            continue
        absent = {i: files for i in group if (files := missing(rows[i]))}
        if absent:
            waiting.update(absent)
        else:
            build.update(group)
    return {"build": sorted(build), "jobs": sorted(ids - build), "waiting": waiting}


def verify_moves(rows, registry, packs):
    shipped = {c["id"] for c in registry["cities"]}
    complete, faults = [], []
    by = {r["id"]: r for r in rows}

    @cache
    def border_of(i):
        return read(packs / f"{i}.boundary.geojson")

    for i, row in by.items():
        for m in row.get("run", {}).get("moves", []):
            a, b = m["from"], m["to"]
            if i != a:
                continue
            p = shapely.Point(m["at"])
            seen = [j for j in (a, b) if j in shipped and border_of(j).covers(p)]
            if len(seen) != 1:
                faults.append(f"{a} and {b} ({len(seen)} owners at {m['at']})")
            elif all(j in shipped and by[j]["status"] == "shipped" for j in (a, b)):
                complete.append(m)
    return complete, faults


def source(cid):
    return f"tier 0: {row_caches.SETTLED.format(cid)}"


def waiting(ids=None, root=ROOT):
    reg = json.loads((root / "app/src/game/registry.json").read_text(encoding="utf-8"))
    live = {c["id"] for c in reg["cities"]}
    selected = live if ids is None else live & set(ids)
    if not selected:
        return []
    rows = {r["id"]: r for r in plan_config.load(root / "pipeline/world_plan.json")[0]}
    @cache
    def marked(i):
        path = root / "data/packs" / f"{i}.boundary.geojson"
        with path.open(encoding="utf-8") as f:
            features = json.load(f)["features"]
        return bool(features) and all((ft.get("properties") or {}).get("source") == source(i) for ft in features)

    _, changes = borders(selected, loose=False, root=root)
    out = []
    for a, b, p in changes:
        dates = [rows.get(i, {}).get("run", {}).get("built", "") or "" for i in (a, b)]
        fault = marked(a) and marked(b)
        at = p.representative_point()
        out.append(dict(owner=a, host=b, built=dates, fault=fault, km2=round(ou.km2(p, at.y), 3), at=[at.y, at.x]))
    return out
