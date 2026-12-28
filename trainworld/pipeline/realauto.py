"""T-3225: real networks with no hand work, from noritetsu's local OSM extract (notes/T-3225.md).

    python pipeline/realauto.py extract [id ...]          # the extract cut to each city -> $REALNET_OUT/osm_<id>.json
    python pipeline/realauto.py build [id ...] [--jobs N] # extract, net, geom, corridors, realsave, gamesave; a report per city
    python pipeline/realauto.py report [id ...]           # the reports' table again
    python pipeline/realauto.py ship [id ...] [--force]   # realnet.py ship for the cities that passed and lose no route or station the shipped save serves, and the app's list
    python pipeline/realauto.py drop <id>                 # (a build step) the lines in auto_<id>_drop.json out of the network JSON
    python pipeline/realauto.py keep <id> <save> [label]  # the city's keep list from a save's lines (label: where the save is from)

The cities are `realauto.json` (a city pack id each, how they were picked in its "what"); with no ids a
command takes them all. Any registry city with a pack can be built: `build <id>` takes ids not in the
list too, and `ship`
ships only listed ones with "ship": true, so a city goes on the new game sheet by an entry there.
The side the trains keep to is measured from the two directions' own tracks (`running_side`); a city whose tracks
give no majority fails the build until its entry says `left` (which always wins; an entry needs no `ship`).
realnet.py makes each of these cities a `CITIES` entry with one `osm` source, so its own commands (net,
geom, corridors, gamesave, ship) run on these as on the hand-made seven.

The extract (`noritetsu/data/proc/<cc>/`, read only): every route relation (train, subway, light
rail, tram, monorail) with two or more stops in the pack's boundary (+1 km), less:
  - `service` high_speed, long_distance, night or tourism, `highspeed=yes`, a `state` of proposed,
    construction or disused;
  - routes whose ways are mostly high-speed track, or mostly preserved or tourist railway;
  - routes mostly outside the pack: under half their stops inside, unless 8 or more are;
  - routes whose stops inside lie over 15 km apart on average, except airport links inside the pack;
  - unopened routes, routes missing all their listed track, long-distance stubs, internal airport
    shuttles and museum, zoo or national park services (route_drop).
A relation's stops are put right by its own ways (`tidy_stops`: sorted along the track when listed out of order,
off-track and repeated stops out (and a train route's nameless end stop beside a named one), a shuttle's
out-and-back relation read as its first half, and for train and
subway routes a station the track passes that the relation leaves out added between its first and last stop,
see notes/T-3782.md); the extract counts `reordered` and `stops_added`.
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

`build` runs each city's steps as subprocesses, `--jobs` cities at once (default 2), each city's log
in $REALNET_OUT/auto_<id>.log. A city with a keep list (`realauto_keep/<id>.json`, written by `keep`
from a save: each line's name and stop names) is built from the lines it picks only (`kept`: each
listed line picks the line of its name sharing the most stop names), so it keeps the size it had
(T-3790: Moscow keeps v0.4.2's lines, not the extract's ~358). Lines the track model still cannot run go into auto_<id>_drop.json, `drop` takes them out of the network
JSON after `net` (with the lines the keep list does not pick), and the city is built again, until every line runs (at most BUILD_PASSES builds). The first build's network and
corridors are kept (`<id>_first_real.json`, `<id>_first_real_corridors.json`) when another follows. It writes
$REALNET_OUT/auto_<id>.json: stations, lines, the first build's lines (`lines_first`), those not running (`left_out`:
name, ends, reason, refused turnback), routes with none running (`routes_lost`), lines running, names in Latin letters,
track km off the real-network graph, high-demand holds against the free run, the network's price, the save's size, and
`pass`: the save was written, 2 or more lines, at least 90% of the first build's running and no route lost.
"""
import json
import math
import os
import pickle
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)  # a script run as `python -I` has no script folder on sys.path
import checkout  # noqa: E402

MAPS = str(checkout.MAPS)


def shared_path(*parts):
    """A path under the maps root; in a worktree (<maps>/.tw-trees/<name>), which has no untracked data, the main
    tree's when the tree has none (noritetsu's extract and model, N02: all read only)."""
    p = os.path.join(MAPS, *parts)
    if not os.path.exists(p) and os.path.basename(os.path.dirname(MAPS)) == ".tw-trees":
        return os.path.join(os.path.dirname(os.path.dirname(MAPS)), *parts)
    return p


NORI_PROC = shared_path("noritetsu", "data", "proc")
LIST = os.path.join(HERE, "realauto.json")
KEEP_DIR = os.path.join(HERE, "realauto_keep")
OUT = os.path.abspath(os.environ.get("REALNET_OUT", os.path.join(ROOT, "data", "work", "realnet")))
APP_LIST = os.path.join(ROOT, "app", "src", "game", "realNetworks.json")

KINDS = ("train", "subway", "light_rail", "tram", "monorail")
SKIP_SERVICE = {"high_speed", "long_distance", "night", "tourism"}
SKIP_STATE = {"proposed", "construction", "disused", "abandoned"}
INSIDE_SHARE, INSIDE_ENOUGH = 0.5, 8
MAX_SPACING_M = 15000.0
MOSTLY = 0.5
PASS_RUNNING = 0.9
SUBURBAN_INTERVAL = "30"
# stops of one name this close are one station
PLACE_M = 400.0
# a route numbers its platforms when this many of its places have two different bare numbers; airport terminals and
# numbered sectors reach 1
PLATFORMED = 2
# T-3790: leaving lines out changes the track model, so other lines can stop running (Saint Petersburg: 19 left out,
# then 9 more broken in the save); the city is built again until every line runs, at most this many times in all
BUILD_PASSES = 4
# T-3265: a light-rail route on main-line track (Berlin's and Hamburg's S-Bahn, Copenhagen's S-tog:
# `railway=light_rail` with `usage` main or branch, or plain rail) with stops this far apart on
# average and this many inside runs commuter trains at commuter speed; it keeps light rail's own
# track and frequency. The stop count keeps out airport people movers that OSM tags usage=main,
# and track tagged unelectrified (Chongqing's Bishan SkyShuttle) does not count: S-Bahns are electric.
HEAVY_USAGE = {"main", "branch"}
HEAVY_SPACING_M = 1000.0
HEAVY_STOPS = 5
# regions whose names in Han characters read as Mandarin (not Japan: kanji read otherwise)
HANZI_REGIONS = {"cn", "hk", "tw"}


def listed():
    return json.load(open(LIST, encoding="utf-8"))["cities"]


def stated(pack):
    """The city's routes whose trains an hour are given by hand, {ref: [peak, midday, first hour]}."""
    return json.load(open(LIST, encoding="utf-8"))["tph"].get(pack, {})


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


def registry():
    return {c["id"]: c for c in json.load(open(os.path.join(ROOT, "app", "src", "game", "registry.json"), encoding="utf-8"))["cities"]}


def region_of(pack, reg=None):
    """noritetsu's region code for a pack: its country, lower case (HK and TW are regions of their own)."""
    c = (reg or registry())[pack]
    cc = c["country"].lower()
    if not os.path.isdir(os.path.join(NORI_PROC, cc)):
        raise SystemExit(f"{pack}: no noritetsu extract for {cc}")
    return cc


def latin(s):
    """Every letter of `s` is a Latin one (digits, spaces and marks pass)."""
    letters = [ch for ch in s if ch.isalpha()]
    return bool(letters) and all("LATIN" in unicodedata.name(ch, "") for ch in letters)


CYR = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюяіїєґ",
               ["a", "b", "v", "g", "d", "e", "yo", "zh", "z", "i", "y", "k", "l", "m", "n", "o", "p", "r", "s", "t", "u", "f", "kh", "ts",
                "ch", "sh", "shch", "", "y", "", "e", "yu", "ya", "i", "yi", "ye", "g"]))


def translit(s):
    """Cyrillic in Latin letters (BGN/PCGN, simplified), other letters as they are."""
    out = []
    for ch in s:
        lo = ch.lower()
        if lo in CYR:
            v = CYR[lo]
            out.append(v[:1].upper() + v[1:] if ch != lo else v)
        else:
            out.append(ch)
    return "".join(out)


LATIN_TAGS = ("name:en", "int_name", "name:latin")
_NUMBER = r"(?:[0-9]{1,2}\s?[a-z]?|[a-z])"
# the words are those the shipped and trial cities' stop names use
PLATFORM = re.compile(
    r"[\s,(\[\-–]+(?:platforms?|platfrom|voie|v[ií]a|gleis|peron)(?:\.?\s+|\.?(?=[0-9]))" + _NUMBER +
    r"(?:\s*[&/,\-–・･]\s*" + _NUMBER + r")*\s*[)\]]?$"
    r"|[\s(（]*[0-9０-９]{1,2}(?:[・･][0-9０-９]{1,2})*\s*(?:番線|番のりば)[)）]?$", re.I)
# whitespace only, no comma or bracket: "проспект, 11" is a house number, "(Line 1)" a line
BARE = re.compile(r"^([^()（）]*[^\d\s,()（）])\s+([0-9]{1,2}[a-d]?)$", re.I)


def unplatformed(name):
    """`name` without an ending that says it is a platform ("Epping Station, Platform 1" is "Epping")."""
    m = PLATFORM.search(name)
    if not m or not m.start():
        return name
    return re.sub(r"(\s+railway)?\s+station$", "", name[:m.start()], flags=re.I)


def place_names(stops, routes, k):
    """The stops whose names end in a platform, as {id: (tags with the ending off each name, lon, lat)}. A worded
    ending always is one. A bare number is one only on evidence: a route (`routes`, {route key: its stop ids inside the
    pack}) has PLATFORMED places with two different numbers within PLACE_M; then every bare number on its stops is,
    and on any stop of the same name within PLACE_M of one. `k` is cos(latitude)."""
    def bare(r):
        name = stops[r][0].get("name", "").strip()
        return BARE.match(name) if unplatformed(name) == name else None  # "Atocha - Vía 1" says so itself

    def near(a, b):
        return math.hypot((a[1] - b[1]) * k, a[2] - b[2]) * 111195.0 < PLACE_M
    numbered = defaultdict(list)  # name without its number -> stops whose number is a platform's
    for ids in routes.values():
        ends = defaultdict(list)
        for r in ids:
            m = r in stops and bare(r)
            if m:
                ends[m[1]].append((m[2].lower(), stops[r]))
        if sum(any(a != b and near(x, y) for a, x in v for b, y in v) for v in ends.values()) >= PLATFORMED:
            for name, v in ends.items():
                numbered[name] += [s for _, s in v]
    out = {}
    for r, s in stops.items():
        tags = s[0]
        new = {t: unplatformed(tags[t]) for t in ("name", *LATIN_TAGS) if tags.get(t)}
        m = bare(r)
        if m and any(near(s, q) for q in numbered.get(m[1], ())):
            for t, v in new.items():
                n = BARE.match(v.strip())
                if n and n[2].lower() == m[2].lower():
                    new[t] = n[1]
        if any(v != tags[t] for t, v in new.items()):
            out[r] = ({**tags, **new}, *s[1:])
    return out


def pick_name(t, cc=""):
    n = t.get("name", "")
    if not n or latin(n):
        return n
    for k in LATIN_TAGS:
        v = t.get(k, "")
        if v and latin(v):
            return v
    v = translit(n)
    if latin(v):
        return v
    if cc in HANZI_REGIONS:
        # pinyin without tones, run together as OSM's own name:en mostly has it ("Xianxinlu")
        from unidecode import unidecode
        v = "".join(unidecode(n).split()).capitalize()
        if latin(v):
            return v
    return n


ARROW = re.compile(r"\s*(?:<?[=\-–—]>|<[=\-–—]|[←→↔⇄⇆⇒⇐⇔⟷])\s*")


def line_name(t, cc):
    """A route's or route master's name for a line with no usable ref: as `pick_name`, but Chinese in
    spaced pinyin (a line's long name run together is unreadable), and OSM's "Label: A => B"
    form shortened to the label when it holds a number ("Tramvay t2"), else to "A - B"."""
    n = pick_name(t, cc)
    own = t.get("name", "")
    if cc in HANZI_REGIONS and own and not latin(own) and not any(latin(t.get(k, "")) for k in LATIN_TAGS):
        from unidecode import unidecode
        n = " ".join(unidecode(own).split()).title()
    if ": " in n:
        label, rest = n.split(": ", 1)
        n = label if any(ch.isdigit() for ch in label) else rest
    return ARROW.sub(" - ", n)


def pick_ref(t):
    r = t.get("ref", "")
    return r if r and not ARROW.search(r) and (latin(r) or r.replace(" ", "").isdigit()) else ""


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


def metres(a, b):
    return math.hypot((a[0] - b[0]) * math.cos(math.radians(a[1])), a[1] - b[1]) * 111195


def airports_near(bounds):
    from market_zones import scheduled_airports
    w, s, e, n = bounds
    dy = AIRPORT_M / 111195
    dx = dy / math.cos(math.radians(max(abs(s), abs(n))))
    ports = ((float(r["longitude_deg"]), float(r["latitude_deg"])) for r in scheduled_airports())
    return [(x, y) for x, y in ports if w - dx <= x <= e + dx and s - dy <= y <= n + dy]


def track_ways(ms):
    return [r for ty, r, role in ms if ty == "w" and role in ("", "forward", "backward")]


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
    if kind in ("light_rail", "monorail") and any(all(metres(a, x) <= AIRPORT_M for p in paths for x in p) for a in airports):
        return "airport shuttle"


def route_name(tags, raw, row):
    names = [x["tags"]["name"] for x in row if x["tags"]["name"]]
    ends = f"{names[0]} - {names[-1]}" if names else ""
    if raw[0]["route"] == "train" and re.search(r"\d{4}", tags["ref"]) and ends:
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
        tracks = [track_ways(rels[j][1]) for j in ids if j in rels]
        reason = route_drop(raw, paths, tracks, ways, xy_of, inside, airports)
        if reason:
            drop(reason, tags)
            continue
        kind = raw[0]["route"]
        name = route_name(tags, raw, max(rows, key=len))
        labels[i] = tags
        path = max(paths, key=len)
        bucket = candidates[kind, min(name, " - ".join(reversed(name.split(" - "))))]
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


def cut(pack, rels, stops, ways, xy_of):
    """The pack's route relations as Overpass JSON (what realnet's `osm` adapter reads), and why the
    rest were dropped."""
    sys.path.insert(0, HERE)
    import realnet
    from shapely import prepared
    from shapely.geometry import Point
    cc = region_of(pack)
    boundary = realnet.boundary(pack)
    bnd = prepared.prep(boundary)
    w, s, e, n = boundary.bounds
    airports = airports_near(boundary.bounds)

    def in_pack(ll):
        return w <= ll[0] <= e and s <= ll[1] <= n and bnd.contains(Point(ll))
    k = math.cos(math.radians((s + n) / 2))
    masters = defaultdict(list)
    for rid, (t, ms) in rels.items():
        if t.get("type") == "route_master":
            for ty, r, _ in ms:
                if ty == "r":
                    masters[r].append(rid)
    master = {}

    def route_key(rid):
        return f"m{master[rid]}" if rid in master else f"r{rid}"
    why = Counter()
    gone = defaultdict(list)
    routes = defaultdict(set)
    heavy = []

    def drop(reason, t):
        why[reason] += 1
        gone[reason].append(" ".join(x for x in (t.get("route", ""), t.get("ref", ""), pick_name(t, cc)) if x))
    keep, nodes = [], {}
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
        if t.get("service") in SKIP_SERVICE or t.get("highspeed") == "yes":
            drop("service tag", t)
            continue
        if t.get("state") in SKIP_STATE or any(t.get(f"{x}:route") for x in ("disused", "proposed")):
            drop("not running", t)
            continue
        wt = [ways[r][0] for r in track_ways(ms) if r in ways]
        if wt and sum(x.get("highspeed") == "yes" for x in wt) > MOSTLY * len(wt):
            drop("high-speed track", t)
            continue
        if wt and sum(x.get("railway") == "preserved" or x.get("usage") == "tourism" for x in wt) > MOSTLY * len(wt):
            drop("heritage track", t)
            continue
        if len(inside) < INSIDE_SHARE * len(st) and len(inside) < INSIDE_ENOUGH:
            drop("mostly outside", t)
            continue
        gap = [math.hypot((a[2][0] - b[2][0]) * k, a[2][1] - b[2][1]) * 111195 for a, b in zip(inside, inside[1:])]
        if sum(gap) / len(gap) > MAX_SPACING_M:
            if inside != listed_stops or not any(metres(a, end[2]) <= AIRPORT_M for a in airports for end in (st[0], st[-1])):
                drop("stops far apart", t)
                continue
        if t.get("route") == "light_rail" and wt and len(inside) >= HEAVY_STOPS and sum(gap) / len(gap) >= HEAVY_SPACING_M and \
                sum(x.get("railway") == "rail" or (x.get("usage") in HEAVY_USAGE and x.get("electrified") != "no") for x in wt) > MOSTLY * len(wt):
            heavy.append(rid)
        keep.append(rid)
        if masters.get(rid):
            master[rid] = max(masters[rid])
        routes[route_key(rid)].update(r for r, _, _ in inside)
        for r, _, ll in st:
            nodes[r] = ll
    as_mapped = stops
    renamed = place_names(stops, routes, k)
    stops = {**stops, **renamed}
    shapes = defaultdict(list)
    reordered, added = {}, Counter()

    import numpy as np
    stop_ids = np.array(sorted(stops), dtype=np.int64)

    def stop_tags(r):
        return stops[r][0] if r in stops else {}
    pending = {}
    for rid in keep:
        t, ms = rels[rid]
        wl = [ways[r][1] for r in track_ways(ms) if r in ways]
        q = chain(wl, xy_of, k)
        if len(q) >= 2:
            label = " ".join(str(x) for x in [t.get("name"), t.get("name:en"), t.get("ref"), t.get("service")] + [rels[m][0].get("name") for m in masters.get(rid, [])])
            cands = [] if SKIPS_STOPS.search(label) or t.get("route") not in ADD_KINDS else track_stops(t, masters.get(rid), rels, wl, stops, stop_ids, nodes)
            listed_stops = [(r, nodes[r]) for ty, r, role in ms if ty == "n" and r in nodes and role.startswith("stop")]
            fixed, n_add = tidy_stops(listed_stops, q, k, cands, stop_tags=stop_tags, inside=in_pack, train=t.get("route") == "train")
            pending[rid] = (q, cands, listed_stops, fixed, n_add)
            platforms = [(r, nodes[r]) for ty, r, role in ms if ty == "n" and r in nodes and role.startswith("platform")]
            shapes[route_key(rid)].append([[round(a, 6), round(b, 6)] for a, b in oriented(q, listed_stops or platforms, k)])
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
            f2, n2 = tidy_stops(base, q, k, more, stop_tags=stop_tags, inside=in_pack, train=t.get("route") == "train", limit=False)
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
        if t.get("route") == "train" and not masters.get(rid) and not t.get("ref") and not realnet.osm_minutes(t.get("interval", "")):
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
    found, refused = realtracks.lines(cc, rels, stops, ways, xy_of, (w, s, e, n), in_pack, set(nodes))
    if any(c["id"] == pack and c.get("tracks") for c in listed()):
        t_el, t_shapes, t_nodes = realtracks.elements(found, cc)
        el += t_el
        shapes.update(t_shapes)
        for r, ((lon, lat), nm) in t_nodes.items():
            if r not in nodes:
                el.append({"type": "node", "id": r, "lon": lon, "lat": lat, "tags": {"name": nm}})
    track_lines = [{x: L[x] for x in ("line", "name", "route", "from", "to", "stops", "km", "covered", "source", "id")} | {"names": L["names"]} for L in found]
    keys = finish_routes(el, shapes, rels, ways, xy_of, in_pack, airports, drop, master, cc)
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
    lines = stated_rows(stated(pack), {rid: pick_ref(rels[rid][0]) for rid in keep}, keys.get, heavy)
    if heavy:
        lines.append([relations_re(heavy), {"train_m": realnet.OSM_TRAIN_M["commuter"], "kmh": realnet.OSM_KMH["commuter"]}])
    return {"elements": el, "shapes": shapes, "lines": lines,
            "realauto": {"kept": len(keep), "kinds": dict(kinds), "platform_names": platform_names, "heavy_light_rail": len(heavy), "reordered": len(reordered), "stops_added": sum(added.values()), "dropped": dict(why),
                         "dropped_routes": {k: sorted(v) for k, v in gone.items()},
                         "track_lines": track_lines, "track_added": len(track_lines) if any(c["id"] == pack and c.get("tracks") for c in listed()) else 0,
                         "track_refused": Counter(x["why"] for x in refused), "track_refused_lines": refused,
                         "track_partly_covered": [x for x in refused if x["why"] == "routes run on it" and x["covered"] < 0.9]}}


ORDER_RATIO = 1.1
ORDER_NEAR_M = 300.0
ADD_FRAC = 0.15
ADD_KINDS = ("train", "subway")
SKIPS_STOPS = re.compile(r"express|rapid|limited|semi|\bexp\b|liner|rapide|expres|\bRE\d|\bICE?\b|快|急|特|準|экспресс|ekspres", re.I)
ADD_TRAIN_SPACING_M = 5000.0
UNOPENED = re.compile(r"planned|opening soon|under construction|proposed|zaijian|future|closed|out of service|disused|abandoned|\bu/c\b", re.I)
_ONTRACK_KINDS = ("train", "subway", "light_rail", "tram", "monorail")


def _point_at(q, k, d):
    """The (lon, lat) `d` metres along chain `q`."""
    run = 0.0
    for a, b in zip(q, q[1:]):
        seg = math.hypot((b[0] - a[0]) * k, b[1] - a[1]) * 111195.0
        if run + seg >= d and seg > 0:
            f = (d - run) / seg
            return (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)
        run += seg
    return q[-1]


def retrace_half(q, k):
    """A relation that lists its ways out and back along the same track (a shuttle's one relation for
    both directions: Nishitetsu Kaizuka Line, JR Kagoshima Main Line's Hakata - Omuta relations) is its
    first half; None for any other chain. The chain's points a tenth to four tenths along it lie within
    200 m of the ones the same distance from its end."""
    if len(q) < 4:
        return None
    total = sum(math.hypot((b[0] - a[0]) * k, b[1] - a[1]) for a, b in zip(q, q[1:])) * 111195.0
    if total < 2000.0:
        return None
    for f in (0.1, 0.2, 0.3, 0.4):
        a, b = _point_at(q, k, f * total), _point_at(q, k, (1 - f) * total)
        if math.hypot((a[0] - b[0]) * k, a[1] - b[1]) * 111195.0 > 200.0:
            return None
    half, run = [q[0]], 0.0
    for a, b in zip(q, q[1:]):
        seg = math.hypot((b[0] - a[0]) * k, b[1] - a[1]) * 111195.0
        if run + seg >= total / 2:
            half.append(_point_at(q, k, total / 2))
            break
        half.append(b)
        run += seg
    return half


def _arcs(stops, q, k):
    """For each (node id, (lon, lat)) its distance to the chain `q` and its arc position along it, metres."""
    P = [(lon * k * 111195.0, lat * 111195.0) for lon, lat in q]
    A = P[:-1]
    sx = [(P[i + 1][0] - P[i][0], P[i + 1][1] - P[i][1]) for i in range(len(P) - 1)]
    L = [math.hypot(*d) for d in sx]
    cum = [0.0]
    for v in L:
        cum.append(cum[-1] + v)
    out = []
    for _, (lon, lat) in stops:
        cx, cy = lon * k * 111195.0, lat * 111195.0
        best = (1e18, 0.0)
        for i, (a, d) in enumerate(zip(A, sx)):
            ll = L[i] * L[i]
            t = 0.0 if ll < 1e-9 else max(0.0, min(1.0, ((cx - a[0]) * d[0] + (cy - a[1]) * d[1]) / ll))
            dist = math.hypot(cx - a[0] - d[0] * t, cy - a[1] - d[1] * t)
            if dist < best[0]:
                best = (dist, cum[i] + t * L[i])
        out.append(best)
    return out, cum[-1]


def oriented(q, stops, k):
    """The chain `q` running the way its relation lists its `stops` (`chain` may start with either end)."""
    ar, _ = _arcs(stops, q, k)
    steps = [b - a for (da, a), (db, b) in zip(ar, ar[1:]) if da <= ORDER_NEAR_M and db <= ORDER_NEAR_M]
    return q[::-1] if sum(s < 0 for s in steps) > sum(s > 0 for s in steps) else q


# how far apart two directions' own tracks lie: nearer is one shared or centerline track, farther another line
SIDE_M = (2.0, 25.0)
SIDE_STEP_M = 100.0
# the metro's side is the city's; a city without one goes by its trams, then its trains
SIDE_KINDS = (("subway",), ("light_rail", "tram"), ("train",))


def line_side(polys):
    """1 when a line's opposite direction runs to the right of its travel (trains keep left), -1 to the left, 0 no
    answer. `polys` are the line's relation shapes, each in its direction of travel."""
    import numpy as np
    if len(polys) < 2:
        return 0
    k = math.cos(math.radians(polys[0][0][1]))
    P = [np.array(q, float) * (k * 111195.0, 111195.0) for q in polys]
    a = np.concatenate([p[:-1] for p in P])
    d = np.concatenate([np.diff(p, axis=0) for p in P])
    shape = np.concatenate([np.full(len(p) - 1, i) for i, p in enumerate(P)])
    L = np.hypot(*d.T)
    a, d, shape, L = a[L > 0.01], d[L > 0.01], shape[L > 0.01], L[L > 0.01]
    u = d / L[:, None]
    start = np.cumsum(L) - L
    at = np.arange(SIDE_STEP_M / 2, L.sum(), SIDE_STEP_M)
    on = np.searchsorted(start, at, side="right") - 1
    vote = 0
    for i, s in zip(on, a[on] + u[on] * (at - start[on])[:, None]):
        other = np.flatnonzero((shape != shape[i]) & (u @ u[i] < -0.9))
        if not len(other):
            continue
        f = np.clip(((s - a[other]) * d[other]).sum(1) / L[other] ** 2, 0, 1)
        off = a[other] + d[other] * f[:, None] - s
        dist = np.hypot(*off.T)
        j = np.argmin(dist)
        across = u[i][0] * off[j][1] - u[i][1] * off[j][0]  # sideways only: past the other shape's end it lies straight behind
        if dist[j] <= SIDE_M[1] and abs(across) >= SIDE_M[0]:
            vote += -1 if across > 0 else 1
    return (vote > 0) - (vote < 0)


def running_side(osm):
    """(whether the city's trains keep left, or None with no majority; [lines measuring left, right]), from an
    extract's relations and `shapes`."""
    rel = {e["id"]: e for e in osm["elements"] if e["type"] == "relation"}
    kind = {}
    for i, e in rel.items():
        if e["tags"].get("type") == "route_master":
            kind[f"m{i}"] = next((rel[m["ref"]]["tags"].get("route") for m in e["members"] if m["ref"] in rel), None)
        else:
            kind[f"r{i}"] = e["tags"].get("route")
    for kinds in SIDE_KINDS:
        sides = Counter(line_side(q) for key, q in osm["shapes"].items() if kind.get(key) in kinds)
        if sides[1] or sides[-1]:
            return (None if sides[1] == sides[-1] else sides[1] > sides[-1]), [sides[1], sides[-1]]
    return None, [0, 0]


def side(city, osm):
    """The side the city is built on: `left` in its realauto.json entry, else the measured one (None: unknown)."""
    measured, votes = running_side(osm)
    stated = next((c.get("left") for c in listed() if c["id"] == city), None)
    return {"left": measured if stated is None else stated, "measured": measured, "votes": votes}


def _span(stops, idx, k):
    return sum(math.hypot((stops[a][1][0] - stops[b][1][0]) * k, stops[a][1][1] - stops[b][1][1]) for a, b in zip(idx, idx[1:])) * 111195.0


def tidy_stops(stops, q, k, cands=(), stop_tags=None, inside=lambda ll: True, train=False, limit=True):
    """T-3777, T-3782: a relation's stop members put right by its own chained ways `q`. `stops` is
    [(node id, (lon, lat))] in member order. Nothing changes unless the ways carry the stops (90% of
    them within ORDER_NEAR_M of the chain: not a branching or broken chain). Then
      - stops off the chain by more than ORDER_NEAR_M go (a depot's or yard's stop, a platform
        mapped elsewhere), which made a train run out to it and back;
      - stops listed out of line order (JR Tokaido Main Line's two relations list Tokyo, Mishima,
        Bentenjima, Araimachi, Futagawa...) are sorted along the chain, when the member order is
        ORDER_RATIO times longer than the sorted one;
      - `cands`, [(node id, (lon, lat))] passenger stops lying on the relation's ways that the relation
        does not list (JR Tokaido Main Line skips Nagoya), are added in track order when the relation
        misses at most 3 stops or 15% as many as it lists, and the stop is not within 400 m of a
        same-named listed one (150 m of any other). A train route also needs its listed stops under
        ADD_TRAIN_SPACING_M apart on average, and the relation not to name itself an express or
        rapid (SKIPS_STOPS): those skip stations on purpose. Only train and subway routes, and only
        between the relation's own first and last stop (a tram's or light rail's shared track makes
        added stops break junction turns);
      - on a train route, a first or last stop with no name within PLACE_M of the named stop then beside it goes:
        it is that station.
    `limit` False (a stop the route master's other direction was given) skips the count and spacing limits.
    Stops count only where `inside` (the pack): the line is cut to it anyway. Returns (node ids in order
    or None when nothing changed, number added)."""
    if len(stops) < 4:
        return None, 0
    back = retrace_half(q, k)
    if back:
        q = back
    elif math.hypot((q[0][0] - q[-1][0]) * k, q[0][1] - q[-1][1]) * 111195.0 < 300.0:
        return None, 0  # a loop (a circle line, a circular light rail): its order is the ring
    ar, total = _arcs(stops, q, k)
    if sum(d <= ORDER_NEAR_M for d, _ in ar) < 0.9 * len(stops):
        return None, 0
    # a terminus a little past the track's end (its building off the last way) stays
    idx = [i for i in range(len(stops)) if ar[i][0] <= ORDER_NEAR_M or (ar[i][0] <= 1500.0 and (ar[i][1] < 1.0 or ar[i][1] > total - 1.0))]
    changed = len(idx) != len(stops) or bool(back)
    # a station listed again later (the return end of a shuttle, a depot stop, a platform listed twice) is
    # listed once, unless the line is a loop that closes on its first station
    loop = not back and len(idx) > 3 and stop_tags(stops[idx[0]][0]).get("name") and         stop_tags(stops[idx[0]][0]).get("name") == stop_tags(stops[idx[-1]][0]).get("name")
    seen, once = [], []
    for i in idx:
        nm = stop_tags(stops[i][0]).get("name")
        if nm and any(n == nm and math.hypot((stops[i][1][0] - p[0]) * k, stops[i][1][1] - p[1]) * 111195.0 < PLACE_M for n, p in seen) and not (loop and i == idx[-1]):
            continue
        seen.append((nm, stops[i][1]))
        once.append(i)
    changed = changed or len(once) != len(idx)
    idx = once
    if len(idx) >= 4 and _span(stops, idx, k) >= ORDER_RATIO * _span(stops, sorted(idx, key=lambda i: ar[i][1]), k):
        idx = sorted(idx, key=lambda i: ar[i][1])
        changed = True
    ids = [stops[i][0] for i in idx]
    pos = {stops[i][0]: stops[i][1] for i in idx}
    added = 0
    if cands:
        arc = {stops[i][0]: ar[i][1] for i in idx}
        a0, a1 = arc[ids[0]], arc[ids[-1]]
        mono = all((arc[b] - arc[a]) * (1 if a1 >= a0 else -1) >= -50.0 for a, b in zip(ids, ids[1:]))
        names = [(stop_tags(r).get("name"), pos[r]) for r in ids]
        new = []
        for r, ll in cands:
            nm = stop_tags(r).get("name")
            if not nm or r in pos or not inside(ll):
                continue
            if any(math.hypot((ll[0] - p[0]) * k, ll[1] - p[1]) * 111195.0 < (PLACE_M if n == nm else 150.0) for n, p in names + [(stop_tags(x).get("name"), l) for x, l in new]):
                continue
            new.append((r, ll))
        served = len({stop_tags(r).get("name") for r in ids if inside(pos[r])})
        inner = [pos[r] for r in ids if inside(pos[r])]
        gap = _span([(0, p) for p in inner], range(len(inner)), k) / max(1, len(inner) - 1)
        if mono and new and (not limit or ((not train or gap <= ADD_TRAIN_SPACING_M) and len(new) <= max(3, ADD_FRAC * served))):
            ar_new, _ = _arcs(new, q, k)
            lo, hi = min(arc.values()), max(arc.values())
            ok = [(a, r, ll) for (r, ll), (d, a) in zip(new, ar_new) if d <= ORDER_NEAR_M and lo < a < hi]
            fwd = a1 >= a0
            merged = sorted([(arc[r], r) for r in ids] + [(a, r) for a, r, _ in ok], reverse=not fwd)
            if ok:
                ids = [r for _, r in merged]
                added = len(ok)
                changed = True
    # after the adding: the named stop beside OSM's nameless platform point may be one added from the track (Orio,
    # Fukuoka JE). Ends only, as a nameless stop between is often a real one
    if train:
        where = {**dict(cands), **pos}
        for end, beside in ((0, 1), (-1, -2)):
            if len(ids) > 1 and not stop_tags(ids[end]).get("name") and stop_tags(ids[beside]).get("name") \
                    and _span([(r, where[r]) for r in (ids[end], ids[beside])], (0, 1), k) < PLACE_M:
                del ids[end]
                changed = True
    return (ids if changed else None), added


def track_stops(t, master_ids, rels, wl, stops, stop_ids, listed_nodes):
    """Passenger stops (railway stop or halt) on the ways of a relation `t`, that its own network or
    operator allows: a stop tagged with a network (or operator) must carry the relation's own
    (`network`/`operator`, its name or its route master's); a stop for another kind of train
    (`subway=yes` on a train route) is not this route's. [(node id, (lon, lat))]."""
    import numpy as np
    if not wl:
        return []
    on = np.intersect1d(stop_ids, np.unique(np.concatenate([np.asarray(w, dtype=np.int64) for w in wl])))
    mine = {t.get("network"), t.get("operator"), t.get("name"), t.get("name:en")}
    for m in master_ids or []:
        mt = rels[m][0]
        mine |= {mt.get("network"), mt.get("operator"), mt.get("name"), mt.get("name:en")}
    mine.discard(None)
    mine.discard("")
    out = []
    for r in on:
        r = int(r)
        tg = stops[r][0]
        if tg.get("railway") not in ("stop", "halt") and tg.get("public_transport") != "stop_position":
            continue
        modes = {m for m in _ONTRACK_KINDS if tg.get(m) == "yes"}
        if modes and t.get("route") not in modes:
            continue
        own = {tg.get("network"), tg.get("operator")} - {None, ""}
        if own and mine and not own & mine:
            continue
        if not tg.get("name") or UNOPENED.search(tg.get("name", "") + " " + tg.get("name:en", "")) or                 any(tg.get(f"{x}:railway") or tg.get(x) for x in ("disused", "proposed", "construction", "abandoned")):
            continue
        out.append((r, (stops[r][1], stops[r][2])))
    return out


def chain(wlist, xy_of, k):
    """A relation's ways (node id lists, in member order) as one polyline of (lon, lat): each way
    turned to join the one before at a shared node, else at its nearer end across a gap."""
    out = []
    for n, nodes in enumerate(wlist):
        nodes = [int(x) for x in nodes]
        if not out:
            out = nodes
            continue
        if n == 1 and out[-1] not in (nodes[0], nodes[-1]) and out[0] in (nodes[0], nodes[-1]):
            out = out[::-1]  # the first way ran the other way
        if out[-1] == nodes[0]:
            out += nodes[1:]
        elif out[-1] == nodes[-1]:
            out += nodes[::-1][1:]
        else:
            e = xy_of(out[-1])
            a, b = xy_of(nodes[0]), xy_of(nodes[-1])
            if e and a and b:
                da = math.hypot((a[0] - e[0]) * k, a[1] - e[1])
                db = math.hypot((b[0] - e[0]) * k, b[1] - e[1])
                out += nodes if da <= db else nodes[::-1]
            else:
                out += nodes
    pts = [xy_of(x) for x in out]
    return [p for p in pts if p is not None]


def cmd_extract(ids):
    reg = registry()
    by_cc = defaultdict(list)
    for i in ids:
        by_cc[region_of(i, reg)].append(i)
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
            json.dump(d, open(path + ".part", "w", encoding="utf-8"), ensure_ascii=False)
            os.replace(path + ".part", path)
            print(f"{p}: {d['realauto']['kept']} route relations {d['realauto']['kinds']}, dropped {d['realauto']['dropped']} -> {path}", flush=True)


def cmd_tracklines(ids):
    """T-3935's dry run: the lines realtracks finds for each city, added or not (its `tracks`), printed and written
    to $REALNET_OUT/tracklines.json. Writes nothing else."""
    reg = registry()
    by_cc = defaultdict(list)
    for i in ids:
        try:
            by_cc[region_of(i, reg)].append(i)
        except SystemExit as e:
            print(e)
    os.makedirs(OUT, exist_ok=True)
    out = {}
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
            d = cut(p, rels, stops, ways, xy_of)["realauto"]
            out[p] = {k: d[k] for k in ("track_lines", "track_added", "track_refused", "track_partly_covered", "track_refused_lines")}
            print(f"{p}: {len(d['track_lines'])} lines from track ({d['track_added']} added), refused {dict(d['track_refused'])}", flush=True)
            for L in d["track_lines"]:
                print(f"   + {L['name']} [{L['route']}, {L['source']}] {L['names'][0]} - {L['names'][-1]}, {L['stops']} stops, {L['km']} km, covered {L['covered']}", flush=True)
            for L in d["track_partly_covered"]:
                print(f"   ? {L['line']} {L['from']} - {L['to']}, {L['stops']} stops, {L['km']} km, covered {L['covered']}", flush=True)
            json.dump(out, open(os.path.join(OUT, "tracklines.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def py(*args):
    return [sys.executable, "-u", *args]


def line_key(net, l):
    """A line's key that stays put between builds: its route and its stations' keys in order."""
    return l["route"] + ":" + ",".join(net["stations"][i]["key"] for i in l["stops"])


def dropped(city):
    """Lines `build` left out after they did not run (auto_<city>_drop.json: line keys and names)."""
    p = os.path.join(OUT, f"auto_{city}_drop.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


def keep_path(city):
    return os.path.join(KEEP_DIR, f"{city}.json")


def cmd_keep(city, save, label=None):
    """Write the city's keep list from a save: each of its lines' name and stop names in order."""
    from readsave import read
    d = read(save)
    pats = [{"name": l["name"], "stops": [d["nodes"][s].get("name", "") for s in l["stops"]]} for l in d["lines"]]
    os.makedirs(KEEP_DIR, exist_ok=True)
    rows = ",\n".join(json.dumps(p, ensure_ascii=False) for p in pats)
    body = f'{{"from": {json.dumps(label or save, ensure_ascii=False)},\n"lines": [\n{rows}\n]}}\n'
    open(keep_path(city), "w", encoding="utf-8", newline="\n").write(body)
    print(f"{city}: {len(pats)} lines, {len({p['name'] for p in pats})} routes -> {keep_path(city)}")


def kept(city, net):
    """The indices of the network JSON's lines the city's keep list picks, or None with no list. Each
    listed line picks one line of its name, the one sharing the most stop names (share of both lists' names,
    then the nearer stop count), one each where there are enough (most shared first)."""
    p = keep_path(city)
    if not os.path.exists(p):
        return None
    pats = json.load(open(p, encoding="utf-8"))["lines"]
    by_name = defaultdict(list)
    for j, l in enumerate(net["lines"]):
        by_name[l["name"]].append((j, {net["stations"][i]["name"] for i in l["stops"]}, len(l["stops"])))
    pairs = []
    for k, pat in enumerate(pats):
        S = set(pat["stops"])
        for j, T, n in by_name.get(pat["name"], []):
            share = len(S & T) / max(len(S | T), 1)
            if share > 0:
                pairs.append((-share, abs(n - len(pat["stops"])), k, j))
    pairs.sort()
    got, used = {}, set()
    for _, _, k, j in pairs:
        if k not in got and j not in used:
            got[k] = j
            used.add(j)
    for _, _, k, j in pairs:  # more listed lines of a name than the network has: they share
        got.setdefault(k, j)
    missing = sorted({pats[k]["name"] for k in range(len(pats)) if k not in got})
    if missing:
        print(f"{city}: keep list lines with no line of their name and stops: {missing}")
    return set(got.values())


def cmd_drop(city):
    """Take the dropped lines out of the city's network JSON (after `realnet.py net`), and with a keep
    list every line it does not pick; its demand arrays made again as `net` makes them, stations no
    line stops at left out."""
    drop = dropped(city)
    p = os.path.join(OUT, f"{city}_real.json")
    net = json.load(open(p, encoding="utf-8"))
    pick = kept(city, net)
    keep = [l for j, l in enumerate(net["lines"]) if line_key(net, l) not in drop and (pick is None or j in pick)]
    if pick is not None:
        print(f"{city}: the keep list picks {len(pick)} of {len(net['lines'])} lines")
    print(f"{city}: {len(net['lines']) - len(keep)} of {len(net['lines'])} lines left out ({len(drop)} listed)")
    used = sorted({i for l in keep for i in l["stops"]})
    new = {i: k for k, i in enumerate(used)}
    net["stations"] = [net["stations"][i] for i in used]
    for l in keep:
        l["stops"] = [new[i] for i in l["stops"]]
    net["lines"] = keep
    d = {"st_xy": [v for s in net["stations"] for v in (s["x"], s["y"])], "line_n": [], "stops": [], "times": [], "tph": [], "cars": []}
    for l in keep:
        d["line_n"].append(len(l["stops"]))
        d["stops"] += l["stops"]
        for run in (l["t0"], l["t1"]):
            for lv in range(3):
                d["times"] += run[lv]
        d["tph"] += l["tph"]
        d["cars"].append(l["cars"])
    net["demand"] = d
    json.dump(net, open(p + ".part", "w"))
    os.replace(p + ".part", p)


def not_running(city):
    """{line key: its name, end stations, why and any refused turnback} of the network's lines that the last
    realsave's `<city>_real_track.json` does not run. Why is the log's; realsave passes over a line `corridors`
    left out of its model without a word."""
    log = open(os.path.join(OUT, f"auto_{city}.log"), encoding="utf-8", errors="replace").read()
    log = log[log.rfind("== realsave"):]  # this build's, not the one before a drop
    net = json.load(open(os.path.join(OUT, f"{city}_real.json"), encoding="utf-8"))
    with open(os.path.join(OUT, f"{city}_real_track.json"), encoding="utf-8") as f:
        ran = {l["index"] for l in json.load(f)["lines"]}
    why = dict(re.findall(r"^line (\d+) \(.*\) not running: (.*?), back_stored=", log, re.M))
    refused = dict(re.findall(r"^line (\d+) \(.*\) turnbacks refused: (.*)$", log, re.M))
    out = {}
    for i, l in enumerate(net["lines"]):
        if i in ran:
            continue
        a, b = (net["stations"][l["stops"][j]]["name"] for j in (0, -1))
        out[line_key(net, l)] = {"name": l["name"], "from": a, "to": b, "reason": why.get(str(i), "corridors"), "refused": refused.get(str(i))}
    return out


def first_path(city, name):
    """Where the first build's `<city>_<name>` is kept when the city is built again without some lines."""
    return os.path.join(OUT, f"{city}_first_{name}")


FIRST_KEPT = ("real.json", "real_corridors.json")


def build_one(city, exe):
    """The city's steps; when some lines do not run (a terminal with more tracks than a game node
    takes), they are left out (`drop`) and the city is built again, until every line runs or
    BUILD_PASSES builds. Every realnet.py step takes the city as its second argument, where
    realnet._register_auto finds one realauto.json does not list."""
    log = os.path.join(OUT, f"auto_{city}.log")
    env = {**os.environ, "REALNET_OUT": OUT, "OMP_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"}
    with open(os.path.join(OUT, f"osm_{city}.json"), encoding="utf-8") as f:
        left = side(city, json.load(f))["left"]
    if left is None:
        with open(log, "w", encoding="utf-8") as f:
            f.write(f"== side unknown: give {city} `left` in {LIST}\n")
        return report(city, {}, failed="side unknown")
    steps = [("net", py(os.path.join(HERE, "realnet.py"), "net", city)),
             ("drop", py(os.path.abspath(__file__), "drop", city)),
             ("geom", py(os.path.join(HERE, "realnet.py"), "geom", city)),
             ("corridors", py(os.path.join(HERE, "realnet.py"), "corridors", city)),
             ("realsave", [str(exe), "--dir", OUT, "--city", city, "--out", OUT, "--shared", "--slow"] + (["--left"] if left else [])),
             ("gamesave", py(os.path.join(HERE, "realnet.py"), "gamesave", city))]
    times = {}
    # a drop list from an earlier build would leave out lines this one could run
    for p in (os.path.join(OUT, f"auto_{city}_drop.json"), *(first_path(city, n) for n in FIRST_KEPT)):
        if os.path.exists(p):
            os.remove(p)
    for attempt in range(BUILD_PASSES):
        with open(log, "a" if attempt else "w", encoding="utf-8") as f:
            for name, cmd in steps[min(attempt, 1):]:  # again from the network JSON already made
                t0 = time.time()
                f.write(f"== {name}: {' '.join(cmd)}\n")
                f.flush()
                r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=MAPS)
                times[name] = round(times.get(name, 0) + time.time() - t0, 1)
                if r.returncode:
                    f.write(f"== {name} failed ({r.returncode})\n")
                    return report(city, times, failed=name)
        bad = not_running(city)
        if not bad or attempt == BUILD_PASSES - 1:
            break
        if not attempt:
            for n in FIRST_KEPT:
                shutil.copyfile(os.path.join(OUT, f"{city}_{n}"), first_path(city, n))
        drop = {**dropped(city), **bad}
        json.dump(drop, open(os.path.join(OUT, f"auto_{city}_drop.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"== again without {len(bad)} lines that did not run: {sorted(x['name'] for x in bad.values())}\n")
    return report(city, times)


def report(city, times=None, failed=None):
    """The city's figures from its files and log -> auto_<city>.json."""
    log = open(os.path.join(OUT, f"auto_{city}.log"), encoding="utf-8", errors="replace").read()
    if times is None and os.path.exists(os.path.join(OUT, f"auto_{city}.json")):  # `report` again: the build's own
        old = json.load(open(os.path.join(OUT, f"auto_{city}.json"), encoding="utf-8"))
        times, failed = old.get("seconds"), old.get("failed")
    r = {"city": city, "failed": failed, "seconds": times or {}}
    p = os.path.join(OUT, f"osm_{city}.json")
    if os.path.exists(p):
        osm = json.load(open(p, encoding="utf-8"))
        r["extract"] = osm["realauto"]
        r["side"] = side(city, osm)
    p = os.path.join(OUT, f"{city}_real.json")
    if os.path.exists(p):
        net = json.load(open(p, encoding="utf-8"))
        r["stations"] = len(net["stations"])
        r["lines"] = len(net["lines"])
        r["kinds"] = dict(Counter(l["kind"] for l in net["lines"]))
        r["coloured"] = sum(1 for l in net["lines"] if l.get("colour"))
        r["latin_names"] = round(sum(1 for s in net["stations"] if latin(s["name"])) / max(len(net["stations"]), 1), 3)
        if not failed:
            p = first_path(city, "real.json")
            first = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else net
            bad = not_running(city)
            r["lines_first"] = len(first["lines"])
            r["left_out"] = list({**dropped(city), **bad}.values())
            running = {l["name"] for l in net["lines"] if line_key(net, l) not in bad}
            r["running"], r["not_running"] = len(net["lines"]) - len(bad), len(bad)
            r["routes_lost"] = sorted({l["name"] for l in first["lines"]} - running)
    p = os.path.join(OUT, f"{city}_real_corridors.json")
    if os.path.exists(p):
        pcs = json.load(open(p, encoding="utf-8"))["pieces"]
        # pieces the router found no real-network track for (laid on the relation's own ways instead)
        r["off_graph_km"] = round(sum(P["km"] for P in pcs if P.get("off_graph")) / max(sum(P["km"] for P in pcs), 1e-9), 3)
    m = re.findall(r"hops traced on real track (\d+) .*?from a shape or straight (\d+)", log)
    if m:
        a, b = int(m[-1][0]), int(m[-1][1])
        r["hops_on_track"] = round(a / max(a + b, 1), 3)
    m = re.findall(r"free run (\d+), with the capacity pass's holds (\d+) / (\d+) / (\d+)", log)
    if m:
        free, high = int(m[-1][0]), int(m[-1][1])
        r["held_high"] = round(high / max(free, 1) - 1, 3)
    m = re.findall(r"load \+ derive (\d+) ms", log)
    if m:
        r["derive_s"] = round(int(m[-1]) / 1000, 1)
    m = re.findall(r"crossings (\d+) \((\d+) flat\), total cost US\$(\d+)M", log)
    if m:
        r["crossings"], r["flat"], r["cost_busd"] = int(m[-1][0]), int(m[-1][1]), round(int(m[-1][2]) / 1000, 1)
    p = os.path.join(OUT, f"{city}_real.save")
    r["save_bytes"] = os.path.getsize(p) if os.path.exists(p) and not failed else None
    r["pass"] = bool(r["save_bytes"]) and r.get("lines", 0) >= 2 and not r.get("routes_lost") and \
        r.get("running", 0) >= PASS_RUNNING * r.get("lines_first", 1)
    json.dump(r, open(os.path.join(OUT, f"auto_{city}.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return r


def table(rows):
    """One row per city: stations, lines, lines running, share of station names in Latin letters,
    share of track km off the real-network graph, high-demand holds against the free run, the
    network's price, the save's size, build seconds."""
    print(f"{'city':5} {'pass':5} {'stations':>8} {'lines':>5} {'run':>4} {'latin':>6} {'off':>6} {'held':>6} {'US$B':>6} {'KB':>5}  seconds / failed")
    for r in rows:
        s = r.get("side") or {}
        differs = s.get("measured") is not None and s["measured"] != s["left"]
        note = f"  keeps {'left' if s['left'] else 'right'}, tracks say {'left' if s['measured'] else 'right'}" if differs else ""
        print(f"{r['city']:5} {str(r['pass']):5} {r.get('stations', '-'):>8} {r.get('lines', '-'):>5} {r.get('running', '-'):>4} "
              f"{r.get('latin_names', '-'):>6} {r.get('off_graph_km', '-'):>6} {r.get('held_high', '-'):>6} "
              f"{r.get('cost_busd', '-'):>6} {round((r.get('save_bytes') or 0) / 1e3):>5}  {sum((r['seconds'] or {}).values()):.0f} {r['failed'] or ''}{'lost ' + ', '.join(r['routes_lost']) if r.get('routes_lost') else ''}{note}")


def cmd_build(ids, jobs):
    sys.path.insert(0, HERE)
    import simbin
    exe = os.environ.get("REALSAVE_EXE") or simbin.exe(ROOT, "realsave", features="demand,track-api")
    need = [i for i in ids if not os.path.exists(os.path.join(OUT, f"osm_{i}.json"))]
    if need:
        cmd_extract(need)
    with ThreadPoolExecutor(jobs) as ex:
        rows = list(ex.map(lambda c: build_one(c, exe), ids))
    table(rows)


def shipped_dir():
    """The folder of shipped saves; REALNET_PACKS_REAL points the ship gate elsewhere (a test)."""
    return os.environ.get("REALNET_PACKS_REAL") or os.path.join(ROOT, "data", "packs", "real")


def save_service(path):
    """(routes, served stations) of a save: route = a line name, station = a stop name some line stops at, without
    a platform ending (saves built before `place_names` have them)."""
    from readsave import read
    d = read(path)
    routes, stations = set(), set()
    for l in d["lines"]:
        routes.add(l["name"])
        for s in l["stops"]:
            n = unplatformed(d["nodes"][s].get("name", ""))
            if n:
                stations.add(n)
    return routes, stations


def lost_service(city):
    """(routes, stations) the city's new save no longer serves against the save in the shipped folder;
    both empty when nothing went or the city has no shipped save yet."""
    import realnet
    old = os.path.join(shipped_dir(), f"{city}.save")
    if not os.path.exists(old):
        return [], []
    ro, so = save_service(old)
    rn, sn = save_service(realnet.out_or_work(f"{city}_real.save"))
    return sorted(ro - rn), sorted(so - sn)


def cmd_ship(ids, force=False):
    sys.path.insert(0, HERE)
    ok = {c["id"] for c in listed() if c.get("ship")}
    go = []
    for i in ids:
        p = os.path.join(OUT, f"auto_{i}.json")
        r = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
        if i not in ok or not r.get("pass"):
            print(f"{i}: not shipped ({'not listed to ship' if i not in ok else 'did not pass'})")
            continue
        routes, stations = lost_service(i)
        if (routes or stations) and not force:
            print(f"{i}: not shipped, the new save loses {len(routes)} routes and {len(stations)} stations the shipped one serves (--force ships it anyway)")
            print(f"   routes: {routes}")
            print(f"   stations: {stations}")
            continue
        go.append(i)
    if go:
        subprocess.run(py(os.path.join(HERE, "realnet.py"), "ship", *go), env={**os.environ, "REALNET_OUT": OUT}, check=True)
    write_app_list()


def write_app_list():
    """The app's list of cities with a real network: every realnet.SHIPPED city whose save is in
    data/packs/real."""
    import realnet
    have = [c for c in realnet.SHIPPED if os.path.exists(os.path.join(ROOT, "data", "packs", "real", f"{c}.save"))]
    body = json.dumps(have) + "\n"
    if not os.path.exists(APP_LIST) or open(APP_LIST, encoding="utf-8").read() != body:
        open(APP_LIST + ".part", "w", encoding="utf-8").write(body)
        os.replace(APP_LIST + ".part", APP_LIST)
    print(f"{len(have)} real networks -> {APP_LIST}")


if __name__ == "__main__":
    a = sys.argv[1:]
    cmd = a[0] if a else "report"
    jobs = 2
    if "--jobs" in a:
        i = a.index("--jobs")
        jobs = int(a[i + 1])
        del a[i:i + 2]
    force = "--force" in a
    if force:
        a.remove("--force")
    ids = a[1:] or [c["id"] for c in listed()]
    if cmd == "extract":
        cmd_extract(ids)
    elif cmd == "tracklines":
        cmd_tracklines(ids)
    elif cmd == "build":
        cmd_build(ids, jobs)
    elif cmd == "report":
        table([report(i) for i in ids if os.path.exists(os.path.join(OUT, f"auto_{i}.log"))])
    elif cmd == "drop":
        cmd_drop(ids[0])
    elif cmd == "keep":
        sys.path.insert(0, HERE)
        cmd_keep(a[1], a[2], a[3] if len(a) > 3 else None)
    elif cmd == "ship":
        cmd_ship(ids, force)
    else:
        sys.exit(__doc__)
