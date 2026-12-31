"""Cut the local OSM extract to a city or country for realnet.py.

For countries keep long-distance and high-speed routes and allow wider stop spacing. For cities:
The extract (`noritetsu/data/proc/<cc>/`, read only): every route relation (train, subway, light
rail, tram, monorail) with two or more stops in the pack's boundary (+1 km), less:
  - `service` high_speed, long_distance, night or tourism, `highspeed=yes`, a `state` of proposed,
    construction or disused;
  - routes whose ways are mostly high-speed track, or mostly preserved or tourist railway;
  - routes mostly outside the pack: under half their stops inside, unless 8 or more are;
  - routes whose stops inside lie over 15 km apart on average, except airport links inside the pack;
  - unopened routes, routes missing all their listed track, long-distance stubs, internal airport
    shuttles and museum, zoo or national park services (route_drop).
A route lists a station whatever role OSM gave it (`read_roles`), an unnamed stop takes a neighbour's name or
goes (`name_unnamed`, the extract's `unnamed_gone`), and its stops are put in the order they lie along its own
track (`route_line`). Train and subway lines gain the station their track ends at (`add_ends`) and stations it
passes (`add_stops`, notes/T-3782.md). The extract counts `reordered` (routes whose stop list changed) and
`stops_added`.
A stop's name is its place's: `place_names` takes a platform ending off where the stops are read
("Central, Platform 9" is "Central"; a bare number as in "Craigieburn 1" only where a route numbers
its platforms), and everything after compares names exactly. A station is the stops of one name
within 400 m (realnet's `osm` adapter: the extract keeps no stop areas). The extract's
`platform_names` counts the endings taken off and lists the names still ending in a number. Names in Latin letters: OSM's `name` where it is, else `name:en`, `int_name` or
`name:latin`, else Cyrillic transliterated and (China, Hong Kong, Taiwan) Han characters in pinyin
run together; else `name` (Japanese kana and kanji). A line is its route master's `ref` (if Latin
letters or digits), else that name. Each relation's ways, chained, are its shape: where the router
finds no real-network track (trams, light rail), the track follows them. Trains an hour from
`interval` tags, else realnet.OSM_TPH by kind, shared by a route master's patterns each way
(`split_tph`); a suburban train with no route master and no ref every SUBURBAN_INTERVAL minutes. A route
listed in `realauto.json`'s `tph` runs those trains instead, on its longest pattern each way.
Run times from the distance at realnet.OSM_KMH; train lengths realnet.OSM_TRAIN_M. A light-rail
route on main-line track (S-Bahn Berlin and Hamburg, OSM's `railway=light_rail` + `usage=main`;
HEAVY_*) runs commuter trains at commuter speed, through the extract's own `lines`. The extract
lists what it dropped, by reason (`dropped_routes`). Levels, shared
track, terminals and pacing as for the hand-made ones (realcorridors.py, reallevels.py, the
`realsave` bin).
"""
import json
import math
import os
import pickle
import re
import time
from collections import Counter, defaultdict

import shared_lock
from realconfig import KINDS, LIST, MOSTLY, NORI_PROC, OUT, entry, metres, region_of, registry, stated
from reallabels import ARROW, label_of, line_name, pick_name, pick_ref, place_names, unplatformed
from realstops import (ADD_KINDS, SKIPS_STOPS, UNOPENED, add_ends, add_stops, name_unnamed,
                       oriented, read_roles, route_line, track_stops, track_ways)

SKIP_STATE = {"proposed", "construction", "disused", "abandoned"}
INSIDE_SHARE, INSIDE_ENOUGH = 0.5, 8
MAX_SPACING_M = 15000.0
SUBURBAN_INTERVAL = "30"
# T-3265: a light-rail route on main-line track (Berlin's and Hamburg's S-Bahn, Copenhagen's S-tog:
# `railway=light_rail` with `usage` main or branch, or plain rail) with stops this far apart on
# average and this many inside runs commuter trains at commuter speed; it keeps light rail's own
# track and frequency. The stop count keeps out airport people movers that OSM tags usage=main,
# and track tagged unelectrified (Chongqing's Bishan SkyShuttle) does not count: S-Bahns are electric.
HEAVY_USAGE = {"main", "branch"}
HEAVY_SPACING_M = 1000.0
HEAVY_STOPS = 5


def relations_re(ids):
    """A `lines` row's regex for these relations."""
    return r"\| r(" + "|".join(str(r) for r in ids) + r")$"


def stated_rows(rates, refs, route_of, heavy):
    """`stated` as `lines` rows. `refs` is {relation id: ref} of the kept relations. A row's ref must be all of
    one route (a route's other relations would run their tags beside it) and none of the light rail's on main-line
    track (the first matching row wins, so it would lose its train length)."""
    rows = []
    for ref, tph in rates.items():
        ids = [r for r in refs if refs[r] == ref]
        routes = {route_of(r) for r in ids}
        if len(routes) != 1 or ids != [r for r in refs if route_of(r) in routes] or set(ids) & set(heavy):
            raise SystemExit(f"{LIST}: the stated trains of {ref!r} no longer fit: routes {sorted(routes)}, relations {ids}")
        rows.append([relations_re(ids), {"tph": tph}])
    return rows


def extract_region(pack, reg):
    cc = region_of(pack, reg)
    if not os.path.isdir(os.path.join(NORI_PROC, cc)):
        raise SystemExit(f"{pack}: no noritetsu extract for {cc}")
    return cc


def load_region(cc):
    p = os.path.join(NORI_PROC, cc)
    t0 = time.time()
    rels = pickle.load(open(os.path.join(p, "rels.pkl"), "rb"))
    stops = pickle.load(open(os.path.join(p, "stops.pkl"), "rb"))
    ways = pickle.load(open(os.path.join(p, "ways.pkl"), "rb"))
    print(f"{cc}: {len(rels):,} relations, {len(stops):,} stops, {len(ways):,} ways read in {time.time() - t0:.0f} s", flush=True)
    return rels, stops, ways


def coords(cc):
    """noritetsu's node coordinates (for stops missing from stops.pkl): sorted ids, lon, lat."""
    import numpy as np
    z = np.load(os.path.join(NORI_PROC, cc, "coords.npz"))
    ids, x, y = z["id"], z["x"], z["y"]
    o = np.argsort(ids)
    return ids[o], x[o] / 1e7, y[o] / 1e7


AIRPORT_M = 3300
NON_TRANSIT = re.compile(r"museum|\bzoo\b|national park", re.I)


def airports_near(bounds):
    from market_zones import scheduled_airports
    w, s, e, n = bounds
    dy = AIRPORT_M / 111195
    dx = dy / math.cos(math.radians(max(abs(s), abs(n))))
    ports = ((float(r["longitude_deg"]), float(r["latitude_deg"])) for r in scheduled_airports())
    return [(x, y) for x, y in ports if w - dx <= x <= e + dx and s - dy <= y <= n + dy]


def route_drop(tags, paths, tracks, ways, xy_of, inside, airports):
    listed = set().union(*tracks)
    found = {w for w in listed if w in ways}
    if listed and not found:
        return "no track in extract"
    if any(UNOPENED.search(t.get(key, "")) for t in tags for key in ("name", "name:en")):
        return "not running"
    kind = tags[0]["route"]
    if kind == "train" and found and all(sum(map(inside, p)) <= 3 for p in paths):
        def length(w):
            pts = [p for n in ways[w][1] if (p := xy_of(n)) is not None]
            return sum(metres(a, b) for a, b in zip(pts, pts[1:]))
        if len(found) < len(listed) / 2 or any(sum(length(w) for w in found & set(ws)) > 150000 for ws in tracks):
            return "long-distance stub"
    if any(NON_TRANSIT.search(t.get(key, "")) for t in tags for key in ("operator", "network")):
        return "non-transit operator"
    if kind != "tram" and any(all(metres(a, x) <= AIRPORT_M for p in paths for x in p) for a in airports):
        return "airport shuttle"


TRAIN_NUMBER = re.compile(r"\d{4}")


def route_name(tags, raw, row):
    names = [x["tags"]["name"] for x in row if x["tags"]["name"]]
    ends = f"{names[0]} - {names[-1]}" if names else ""
    if raw[0]["route"] == "train" and tags.get("service") != "high_speed" and TRAIN_NUMBER.search(tags["ref"]) and ends:
        tags.update(ref="", name=ends)
    if not tags["ref"] and not tags["name"]:
        english = next((t["name:en"] for t in [tags, *raw] if t.get("name:en")), "")
        tags["name"] = ARROW.sub(" - ", english) or ends
    return tags["ref"] or tags["name"]


def finish_routes(el, shapes, rels, ways, xy_of, inside, airports, drop, master, cc):
    """Join only after stop order, platform names and each relation's interval are settled."""
    import realnet
    nodes = {e["id"]: e for e in el if e["type"] == "node"}
    relations = {e["id"]: e for e in el if e["type"] == "relation"}
    groups = defaultdict(list)
    for i in relations:
        groups[master.get(i, i)].append(i)

    def stops(i):
        members = relations[i]["members"]
        return [nodes[m["ref"]] for m in members if m["role"].startswith("stop")] or [nodes[m["ref"]] for m in members]

    def near(a, b):
        return metres(a, b) <= realnet.NEAR_M

    def same(p, q):
        return (realnet.near_ends(p, q, near) and realnet.matches(p, q, near) >= realnet.SAME_STOPS * len(p)
                and realnet.matches(q, p, near) >= realnet.SAME_STOPS * len(q))

    candidates = defaultdict(list)
    joined = defaultdict(list)
    labels = {}
    for i, ids in sorted(groups.items()):
        if i in relations:
            tags = relations[i]["tags"]
        else:
            t = rels[i][0]
            tags = {**t, "name": line_name(t, cc), "ref": pick_ref(t)}
        rows = [stops(j) for j in ids]
        paths = [[(x["lon"], x["lat"]) for x in row] for row in rows]
        raw = [rels[j][0] if j in rels else relations[j]["tags"] for j in dict.fromkeys([*ids, i])]
        tracks = [track_ways(rels[j][1], ways) for j in ids if j in rels]
        reason = route_drop(raw, paths, tracks, ways, xy_of, inside, airports)
        if reason:
            drop(reason, tags)
            continue
        kind = raw[0]["route"]
        name = route_name(tags, raw, max(rows, key=len))
        labels[i] = tags
        path = max(paths, key=len)
        # High-speed patterns already match exactly. A near match could erase a distinct service.
        bucket = [] if tags.get("service") == "high_speed" else candidates[kind, min(name, " - ".join(reversed(name.split(" - "))))]
        first = next((j for j, p in bucket if len(path) >= 2 and same(p, path)), i)
        if first == i and name and len(path) >= 2:
            bucket.append((i, path))
        joined[first].append(i)

    keys = {}
    masters = []
    merged_shapes = defaultdict(list)
    next_id = min(0, min(groups, default=0), min(relations, default=0)) - 1
    for first, group in joined.items():
        ids = [j for i in group for j in groups[i]]
        key = f"r{first}"
        if first not in relations or len(group) > 1:
            mid = first
            if first in relations:
                mid = next_id
                next_id -= 1
            key = f"m{mid}"
            masters.append({"type": "relation", "id": mid, "tags": {**labels[first], "type": "route_master"},
                            "members": [{"type": "relation", "ref": j, "role": ""} for j in ids]})
        keys.update(dict.fromkeys(ids, key))
        for i in group:
            old = f"r{i}" if i in relations else f"m{i}"
            if old in shapes:
                merged_shapes[key].extend(shapes[old])
    shapes.clear()
    shapes.update(merged_shapes)
    el[:] = [e for e in el if e["type"] == "node" or e["id"] in keys] + masters
    return keys


def own_lines(rels, keep, master):
    """One shared ref is weak evidence (Kobe uses KB throughout), and distant cities reuse line numbers."""
    lines = defaultdict(set)
    candidates = defaultdict(lambda: defaultdict(list))
    for rid, stops in keep.items():
        tags = rels[rid][0]
        label = pick_ref(rels[master.get(rid, rid)][0])
        if label:
            lines[tags["route"], label].update(stops)
        elif (ref := pick_ref(tags)) and not TRAIN_NUMBER.search(ref):
            candidates[master[rid]][tags["route"], ref].append(rid)
    for groups in candidates.values():
        matched = [ids for key, ids in groups.items() if any(not keep[r].isdisjoint(lines[key]) for r in ids)]
        if len(matched) < 2:
            continue
        for ids in matched:
            first = min(ids)
            rels[-first] = {**rels[first][0], "type": "route_master"}, []
            master.update(dict.fromkeys(ids, -first))


def cut(pack, rels, stops, ways, xy_of):
    """The pack's route relations as Overpass JSON (what realnet's `osm` adapter reads), and why the
    rest were dropped."""
    import realcountry
    import realnet
    from shapely import prepared
    from shapely.geometry import Point
    cc = region_of(pack)
    cfg = entry(pack)
    country = cfg.get("country")
    patterns = defaultdict(list)
    boundary = realnet.boundary(pack)
    bnd = prepared.prep(boundary)
    w, s, e, n = boundary.bounds
    airports = airports_near(boundary.bounds)
    rels = read_roles(rels, stops)

    def in_pack(ll):
        return w <= ll[0] <= e and s <= ll[1] <= n and bnd.contains(Point(ll))
    k = math.cos(math.radians((s + n) / 2))
    parents = defaultdict(list)
    for rid, (t, ms) in rels.items():
        if t.get("type") == "route_master":
            for ty, r, _ in ms:
                if ty == "r":
                    parents[r].append(rid)
    master = {}

    def route_key(rid):
        return f"m{master[rid]}" if rid in master else f"r{rid}"
    why = Counter()
    gone = defaultdict(list)
    heavy = []

    def drop(reason, t):
        why[reason] += 1
        gone[reason].append(" ".join(x for x in (t.get("route", ""), t.get("ref", ""), pick_name(t, cc)) if x))
    leave_out = {int(i) for i in cfg.get("leave_out", ())}
    left = set()
    keep, nodes = {}, {}
    for rid, (t, ms) in rels.items():
        if t.get("type") != "route" or t.get("route") not in KINDS:
            continue
        pts = []
        for ty, r, role in ms:
            if ty != "n" or not role.startswith(("stop", "platform")):
                continue
            ll = (stops[r][1], stops[r][2]) if r in stops else xy_of(r)
            pts.append((r, role, ll))
        listed_stops = [q for q in pts if q[1].startswith("stop")] or pts
        st = [q for q in listed_stops if q[2] is not None] or [q for q in pts if q[2] is not None]
        inside = [q for q in st if in_pack(q[2])]
        if len(inside) < 2:
            continue
        if realcountry.refused_service(t, country):
            drop("service tag", t)
            continue
        if by_hand := leave_out & {rid, *parents.get(rid, ())}:
            left.update(by_hand)
            drop("left out by hand", t)
            continue
        fast = realcountry.high_speed_service(t)
        if t.get("state") in SKIP_STATE or any(t.get(f"{x}:route") for x in ("disused", "proposed")):
            drop("not running", t)
            continue
        wt = [ways[r][0] for r in track_ways(ms, ways) if r in ways]
        if wt and sum(x.get("highspeed") == "yes" for x in wt) > MOSTLY * len(wt):
            if not country:
                drop("high-speed track", t)
                continue
            fast = True
        if wt and sum(map(realcountry.heritage, wt)) > MOSTLY * len(wt):
            drop("heritage track", t)
            continue
        if len(inside) < INSIDE_SHARE * len(st) and len(inside) < INSIDE_ENOUGH:
            drop("mostly outside", t)
            continue
        gap = [math.hypot((a[2][0] - b[2][0]) * k, a[2][1] - b[2][1]) * 111195 for a, b in zip(inside, inside[1:])]
        if not country and sum(gap) / len(gap) > MAX_SPACING_M:
            if inside != listed_stops or not any(metres(a, end[2]) <= AIRPORT_M for a in airports for end in (st[0], st[-1])):
                drop("stops far apart", t)
                continue
        if t.get("route") == "light_rail" and wt and len(inside) >= HEAVY_STOPS and sum(gap) / len(gap) >= HEAVY_SPACING_M and \
                sum(x.get("railway") == "rail" or (x.get("usage") in HEAVY_USAGE and x.get("electrified") != "no") for x in wt) > MOSTLY * len(wt):
            heavy.append(rid)
        if fast:
            seq = tuple(stops.get(r, ({},))[0].get("name") or str(r) for r, _, _ in st)
            patterns[min(seq, seq[::-1])].append(rid)
        keep[rid] = {r for r, _, _ in inside}
        if parents.get(rid):
            master[rid] = max(parents[rid])
        for r, _, ll in st:
            nodes[r] = ll
    if leave_out != left:
        raise SystemExit(f"{LIST}: {pack} has no routes {sorted(leave_out - left)} to leave out")
    high_speed = realcountry.fast_patterns(patterns, rels, master)
    keep = {rid: ids for rid, ids in keep.items() if rid in rels}
    own_lines(rels, keep, master)
    masters = {rid: parents[rid] if mid in parents[rid] else [mid] for rid, mid in master.items()}
    routes = defaultdict(set)
    for rid, ids in keep.items():
        routes[route_key(rid)].update(ids)
    as_mapped = stops
    renamed = place_names(stops, routes, k)
    stops = {**stops, **renamed}
    named, going, nameless = name_unnamed(rels, keep, stops, nodes)
    stops = {**stops, **named}
    unnamed_gone = []
    for rid, ids in going.items():
        t, ms = rels[rid]
        unnamed_gone += [f"{t.get('route')} {label_of(t)} at {nodes[r][1]:.4f}, {nodes[r][0]:.4f}" for r in ids & nameless]
        rels = {**rels, rid: (t, [m for m in ms if not (m[0] == "n" and m[1] in ids)])}
    shapes = defaultdict(list)
    reordered, added = {}, Counter()

    import numpy as np
    stop_ids = np.array(sorted(stops), dtype=np.int64)
    stop_ll = np.array([stops[r][1:3] for r in stop_ids.tolist()], float).reshape(-1, 2)

    def stop_tags(r):
        return stops[r][0] if r in stops else {}
    pending = {}
    for rid in keep:
        t, ms = rels[rid]
        track = track_ways(ms, ways)
        wl = [ways[r][1] for r in track if r in ways]
        listed_stops = [(r, nodes[r]) for ty, r, role in ms if ty == "n" and r in nodes and role.startswith("stop")]
        platforms = [(r, nodes[r]) for ty, r, role in ms if ty == "n" and r in nodes and role.startswith("platform")]
        if country and not listed_stops:
            listed_stops = platforms
        q, order, ring, gaps = route_line(listed_stops, wl, len(wl) == len(track), xy_of, k, stop_tags)
        if len(q) >= 2:
            label = " ".join(str(x) for x in [t.get("name"), t.get("name:en"), t.get("ref"), t.get("service")] + [rels[m][0].get("name") for m in masters.get(rid, [])])
            cands, fixed, n_add, n_ends = [], None, 0, 0
            if not ring:  # a ring's order is its own; nothing is added to it
                if t.get("route") in ADD_KINDS and not SKIPS_STOPS.search(label):
                    cands = track_stops(t, masters.get(rid), rels, wl, stops, stop_ids)
                was = len(order)
                q, order = add_ends(t, [rels[m][0] for m in masters.get(rid, [])], q, wl, order, gaps, stops, stop_ids, stop_ll, k, in_pack, xy_of)
                n_ends = len(order) - was
                nodes.update({r: ll for r, ll in order if r not in nodes})
                fixed, n_add = add_stops(order, q, k, cands, stop_tags, in_pack, t.get("route") == "train")
            if not fixed and order != listed_stops:
                fixed = [r for r, _ in order]
            pending[rid] = (q, cands, order, fixed, n_add + n_ends)
            shapes[route_key(rid)].append([[round(float(a), 6), round(float(b), 6)] for a, b in oriented(q, order or platforms, k)])
    # the other direction of a route master was given a stop the relation lacks: this one gets it too
    # (JR Tokaido Main Line's two relations each miss different stations), with no count limit
    gave = defaultdict(set)
    for rid, (q, cands, listed_stops, fixed, n_add) in pending.items():
        if fixed and n_add:
            have = {x for x, _ in listed_stops}
            for m in masters.get(rid, []):
                gave[m] |= {stop_tags(x).get("name") for x in fixed if x not in have}
    for rid, (q, cands, listed_stops, fixed, n_add) in pending.items():
        t = rels[rid][0]
        names = set().union(*[gave[m] for m in masters.get(rid, [])]) if masters.get(rid) else set()
        base = [(r, nodes.get(r) or (stops[r][1], stops[r][2])) for r in fixed] if fixed else listed_stops
        have = {stop_tags(x).get("name") for x, _ in base}
        more = [c for c in cands if stop_tags(c[0]).get("name") in names - have]
        if more:
            f2, n2 = add_stops(base, q, k, more, stop_tags, in_pack, t.get("route") == "train", limit=False)
            if f2:
                fixed, n_add = f2, n_add + n2
        if fixed:
            reordered[rid] = fixed
            added[rid] = n_add
            for r in fixed:
                if r not in nodes:
                    nodes[r] = (stops[r][1], stops[r][2])
    el = []
    for rid in keep:
        t, ms = rels[rid]
        tags = {**t, "name": line_name(t, cc), "ref": pick_ref(t)}
        # a suburban train with no line of its own (no route master, no ref) is one of many
        # destinations out of a terminal (Russia's elektrichki): every half hour, not the
        # commuter default, which would fill the terminal's tracks many times over
        if not country and t.get("route") == "train" and not masters.get(rid) and not t.get("ref") and not realnet.osm_minutes(t.get("interval", "")):
            tags["interval"] = SUBURBAN_INTERVAL
        mem = [{"type": "node", "ref": r, "role": role} for ty, r, role in ms if ty == "n" and r in nodes and role.startswith(("stop", "platform"))]
        if rid in reordered:
            mem = [{"type": "node", "ref": r, "role": "stop"} for r in reordered[rid]]
        el.append({"type": "relation", "id": rid, "tags": tags, "members": mem})
    for r, (lon, lat) in nodes.items():
        tg = stops[r][0] if r in stops else {}
        el.append({"type": "node", "id": r, "lon": lon, "lat": lat, "tags": {"name": pick_name(tg, cc)}})
    # T-3935: lines OSM maps only as track, added where the city's entry says `tracks` (realtracks.py)
    import realtracks
    def add_lines(found):
        t_el, t_shapes, t_nodes = realtracks.elements(found, cc)
        el.extend(t_el)
        shapes.update(t_shapes)
        for r, ((lon, lat), nm) in t_nodes.items():
            if r not in nodes:
                el.append({"type": "node", "id": r, "lon": lon, "lat": lat, "tags": {"name": nm}})

    # City track lines go through route matching. Country gaps depend on the surviving routes.
    if not country:
        found, refused = realtracks.lines(cc, rels, stops, ways, xy_of, (w, s, e, n), in_pack, set(nodes))
        if cfg.get("tracks"):
            add_lines(found)
    keys = finish_routes(el, shapes, rels, ways, xy_of, in_pack, airports, drop, master, cc)
    if country:
        mapped = [r for r in el if r["type"] == "relation" and r["id"] in keys and r["id"] not in high_speed]
        shapeless = {r["id"] for r in mapped if r["tags"]["route"] == "train" and not shapes.get(keys[r["id"]])}
        found, local = realcountry.register_locals(cc, mapped, nodes, ways, stops, shapeless)
        realcountry.drop_unordered(el, keys, shapeless, found, nodes, drop)
        refused = []
        add_lines(found)
        keys.update({line["id"]: f"r{line['id']}" for line in found})
    track_lines = [{x: L[x] for x in ("line", "name", "route", "from", "to", "stops", "km", "covered", "source", "id", "names")} for L in found]
    keep = [r for r in keep if r in keys]
    heavy = [r for r in heavy if r in keys]
    kinds = Counter(rels[r][0].get("route") for r in keep)
    written = {x["id"]: x["tags"]["name"] for x in el if x["type"] == "node"}
    endings = Counter()
    for r in written.keys() & renamed.keys():
        was = as_mapped[r][0].get("name", "")
        if was != renamed[r][0].get("name", ""):
            endings["worded" if unplatformed(was) != was else "bare"] += 1
    platform_names = {"worded": endings["worded"], "bare": endings["bare"],
                      "left": sorted({n for n in written.values() if re.search(r"[0-9０-９]\s*[)）]?$", n)})}
    # realnet's osm adapter takes these as its `lines` (a regex on "name | name:en | ref | r<id>")
    extra = {}
    if country:
        extra["rates"] = realcountry.country_rates([r for r in el if r["type"] == "relation"], keys, high_speed, local, stated(pack))
        lines = []
    else:
        lines = stated_rows(stated(pack), {rid: pick_ref(rels[rid][0]) for rid in keep}, keys.get, heavy)
    if heavy:
        lines.append([relations_re(heavy), {"train_m": realnet.OSM_TRAIN_M["commuter"], "kmh": realnet.OSM_KMH["commuter"]}])
    return {**extra, "elements": el, "shapes": shapes, "lines": lines,
            "realauto": {"kept": len(keep), "kinds": dict(kinds), "platform_names": platform_names, "heavy_light_rail": len(heavy), "reordered": len(reordered), "stops_added": sum(added.values()), "dropped": dict(why),
                         "dropped_routes": {k: sorted(v) for k, v in gone.items()}, "unnamed_gone": sorted(unnamed_gone),
                         "track_lines": track_lines, "track_added": len(track_lines) if country or cfg.get("tracks") else 0,
                         "track_refused": Counter(x["why"] for x in refused), "track_refused_lines": refused,
                         "track_partly_covered": [x for x in refused if x["why"] == "routes run on it" and x["covered"] < 0.9]}}


def cmd_extract(ids):
    reg = registry()
    by_cc = defaultdict(list)
    for i in ids:
        by_cc[extract_region(i, reg)].append(i)
    os.makedirs(OUT, exist_ok=True)
    for cc, ps in by_cc.items():
        rels, stops, ways = load_region(cc)
        lookup = {}

        def xy_of(nid):
            import numpy as np
            if "c" not in lookup:
                lookup["c"] = coords(cc)
            a, x, y = lookup["c"]
            j = int(np.searchsorted(a, nid))
            return (float(x[j]), float(y[j])) if j < len(a) and a[j] == nid else None
        for p in ps:
            d = cut(p, rels, stops, ways, xy_of)
            path = os.path.join(OUT, f"osm_{p}.json")
            with open(path + ".part", "w", encoding="utf-8") as part:
                json.dump(d, part, ensure_ascii=False)
            shared_lock.replace_atomic(path + ".part", path)
            print(f"{p}: {d['realauto']['kept']} route relations {d['realauto']['kinds']}, dropped {d['realauto']['dropped']} -> {path}", flush=True)
