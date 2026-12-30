"""T-3225: real networks with no hand work, from noritetsu's local OSM extract (notes/T-3225.md).

    python pipeline/realauto.py extract [id ...]          # the extract cut to each city -> $REALNET_OUT/osm_<id>.json
    python pipeline/realauto.py build [id ...] [--jobs N] # extract, net, geom, corridors, realsave, gamesave; a report per city
    python pipeline/realauto.py report [id ...]           # the reports' table again
    python pipeline/realauto.py ship [id ...] [--force]   # realnet.py ship for the cities that passed and lose no route or station the shipped save serves, and the app's list
    python pipeline/realauto.py drop <id>                 # (a build step) the lines in auto_<id>_drop.json out of the network JSON
    python pipeline/realauto.py keep <id> <save> [label]  # the city's keep list from a save's lines (label: where the save is from)

The networks are in `realauto.json` (a city pack id or a country with a start pack); with no ids a
command takes them all. Any registry city with a pack can be built: `build <id>` takes ids not in the
list too, and `ship`
ships only listed ones with "ship": true, so a city goes on the new game sheet by an entry there.
The side the trains keep to is measured from the two directions' own tracks (`running_side`); a city whose tracks
give no majority fails the build until its entry says `left` (which always wins; an entry needs no `ship`).
realnet.py makes each of these cities a `CITIES` entry with one `osm` source, so its own commands (net,
geom, corridors, gamesave, ship) run on these as on the hand-made seven.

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

`build` runs each city's steps as subprocesses, `--jobs` cities at once (default 2), each city's log
in $REALNET_OUT/auto_<id>.log. A city with a keep list (`realauto_keep/<id>.json`, written by `keep`
from a save: each line's name and stop names) is built from the lines it picks only (`kept`: each
listed line picks the line of its name sharing the most stop names), so it keeps the size it had
(T-3790: Moscow keeps v0.4.2's lines, not the extract's ~358). An end refused for lack of crossover
room gets one retry farther out (auto_<id>_farther.json). Lines the track model still cannot run go into
auto_<id>_drop.json, `drop` takes them out of the network
JSON after `net` (with the lines the keep list does not pick), and the city is built again, until every line runs (at most BUILD_PASSES builds). The first build's network and
corridors are kept (`<id>_first_real.json`, `<id>_first_real_corridors.json`) when another follows. It writes
$REALNET_OUT/auto_<id>.json: stations, lines, the first build's lines (`lines_first`), those not running (`left_out`:
name, ends, reason, refused turnback), routes with none running (`routes_lost`), lines running, names in Latin letters,
track km off the real-network graph, high-demand holds against the free run, the network's price, the save's size,
`detours` (hops the save runs much longer than the corridor model does; `pass` doesn't read them, `ship` prints them), and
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
from functools import cache
from itertools import accumulate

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
# T-8240: a hop this much longer in the save than in the corridor model, in metres and in proportion, is a detour
DETOUR_M, DETOUR_RATIO = 300.0, 1.5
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


@cache
def configuration():
    with open(LIST, encoding="utf-8") as f:
        return json.load(f)


def listed():
    return configuration()["cities"]


def entry(city):
    return next((c for c in listed() if c["id"] == city), {})


def stated(pack):
    """Rates by route ref or name for the network."""
    return configuration()["tph"].get(pack, {})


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
    return (entry(pack).get("country") or (reg or registry())[pack]["country"]).lower()


def extract_region(pack, reg):
    cc = region_of(pack, reg)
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
    r"|(?<=駅).+方面のりば$|[\s(（]*[0-9０-９]{1,2}(?:[・･][0-9０-９]{1,2})*\s*(?:番線|番のりば)[)）]?$", re.I)
# whitespace only, no comma or bracket: "проспект, 11" is a house number, "(Line 1)" a line
BARE = re.compile(r"^([^()（）]*[^\d\s,()（）])\s+([0-9]{1,2}[a-d]?)$", re.I)


def unplatformed(name, *, keep_eki=False):
    """`name` without an ending that says it is a platform ("Epping Station, Platform 1" is "Epping")."""
    m = PLATFORM.search(name)
    if not m or not m.start():
        return name
    base = re.sub(r"(\s+railway)?\s+station$", "", name[:m.start()], flags=re.I)
    return (base if keep_eki else base.removesuffix("駅")) or base or name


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
    if ";" in r:
        r = "" if t.get("name") or t.get("name:en") else r.partition(";")[0].strip()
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


NOT_TRACK = re.compile(r"^platform|inactive|depot|yard|siding", re.I)


def track_ways(ms, ways):
    """A relation's ways that are its track. An unusual role (Xi'an's "route") counts when the way is in the rail
    tables."""
    return [r for ty, r, role in ms
            if ty == "w" and (role in ("", "forward", "backward") or (r in ways and not NOT_TRACK.search(role)))]


RAIL_STOP = ("stop", "station", "halt", "tram_stop")
INACTIVE = ("disused", "proposed", "construction", "abandoned")


def active(tg):
    return not any(tg.get(f"{x}:railway") or tg.get(x) for x in INACTIVE) and tg.get("railway") not in INACTIVE \
        and not UNOPENED.search(tg.get("name", "") + " " + tg.get("name:en", ""))


def modes(tg):
    """The kinds of train a stop node says it is for."""
    m = {x for x in KINDS if tg.get(x) == "yes"}
    if tg.get("station") in KINDS:
        m.add(tg["station"])
    if tg.get("railway") == "tram_stop":
        m.add("tram")
    return m


def same_kind(tg, route):
    """A rail stop node that a route of kind `route` can call at; untagged ones are taken for anything but trams."""
    if tg.get("railway") not in RAIL_STOP:
        return False
    m = modes(tg)
    if not m:
        return route != "tram"
    return route in m or (route in ("tram", "light_rail") and bool(m & {"tram", "light_rail"}))


def fold(s):
    """A name for matching: no case, accents or punctuation."""
    s = "".join(c for c in unicodedata.normalize("NFKD", s or "").casefold() if not unicodedata.combining(c))
    return re.sub(r"[^\w]+", " ", s).strip()


def label_of(t):
    # name:en first: Japanese company names match SKIPS_STOPS by accident
    return " ".join(str(x) for x in (t.get("name:en") or t.get("name"), t.get("ref"), t.get("service")) if x)


def read_roles(rels, stops):
    """`rels` with each route's stops under one role, so that every later reader sees the same list: every station
    listed, once, whatever role OSM gave it. A route with under two stops by role comes in only when it has 3 or
    more stations, one that no other route serves, and no name of a stop-skipping service."""
    rail = defaultdict(list)  # folded name -> [(tags, (lon, lat))] of the rail stations
    for tg, lon, lat in stops.values():
        if tg.get("name") and tg.get("railway") in RAIL_STOP and active(tg):
            rail[fold(unplatformed(tg["name"]))].append((tg, (lon, lat)))
    routes = {rid: v for rid, v in rels.items() if v[0].get("type") == "route" and v[0].get("route") in KINDS}
    served = defaultdict(set)  # folded name -> routes listing it
    spots = defaultdict(list)  # (kind, lon, lat to 0.01 degree) -> [((lon, lat), route)]
    for rid, (t, ms) in routes.items():
        for ty, q, role in ms:
            if ty == "n" and role.startswith(("stop", "platform")) and q in stops:
                tg, lon, lat = stops[q]
                served[fold(unplatformed(tg.get("name", "")))].add(rid)
                spots[t["route"], round(lon, 2), round(lat, 2)].append(((lon, lat), rid))

    def calls(kind, ll, rid):  # another route of this kind stops within 200 m
        return any(o != rid and metres(ll, p) < 200
                   for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                   for p, o in spots.get((kind, round(round(ll[0], 2) + dx / 100, 2), round(round(ll[1], 2) + dy / 100, 2)), ()))

    out = dict(rels)
    for rid, (t, ms) in routes.items():
        has = [q for ty, q, role in ms if ty == "n" and role.startswith("stop")]
        plat = [q for ty, q, role in ms if ty == "n" and role.startswith("platform")]
        first = has or plat
        give = "platform" if plat and not has else "stop"
        at = [(fold(unplatformed(stops[q][0].get("name", ""))), stops[q][1:3]) for q in first if q in stops]
        new, admitted = [], False
        for ty, q, role in ms:
            extra = bool(has) and role.startswith("platform")
            if ty == "n" and (role in ("", "station") or extra):
                ok = False
                if q in stops:
                    tg, ll = stops[q][0], stops[q][1:3]
                    nm = fold(unplatformed(tg.get("name", "")))
                    ok = bool(nm) and active(tg)
                    if extra:  # a bus platform beside the track is no stop, unless it carries the station's name
                        ok = ok and (tg.get("railway") in (*RAIL_STOP, "platform") or bool(modes(tg))
                                     or any(same_kind(x, t["route"]) and metres(ll, p) < PLACE_M for x, p in rail.get(nm, ())))
                    else:
                        ok = ok and tg.get("railway") in RAIL_STOP
                    ok = ok and not any((n == nm and metres(ll, p) < PLACE_M) or (extra and metres(ll, p) < 60) for n, p in at)
                if ok:
                    at.append((nm, ll))
                    admitted = True
                    role = give
                elif extra:
                    role = ""
            new.append((ty, q, role))
        if len(first) < 2:
            named = [(n, ll) for n, ll in at if n]
            fresh = any(not served.get(n, set()) - {rid} and not calls(t["route"], ll, rid) for n, ll in named)
            if not admitted or len({n for n, _ in named}) < 3 or SKIPS_STOPS.search(label_of(t)) or not fresh:
                continue
        out[rid] = (t, new)
    return out


def name_unnamed(rels, keep, stops, nodes):
    """Names for the unnamed stops of the kept routes: the nearest name of the route's own kind within 250 m (100 m
    for tram and light rail), then for train and metro any name within 250 m. Returns ({node id: its stop entry
    with the name}, {route id: its stops that go: no name found, or the route calls at that station already}, the
    ids with no name found)."""
    import numpy as np
    ids = np.array(list(stops), dtype=np.int64)
    ll = np.array([stops[r][1:3] for r in ids.tolist()], float).reshape(-1, 2)
    named, found, gone = {}, {}, defaultdict(set)
    for rid in keep:
        t, ms = rels[rid]
        members = [q for ty, q, role in ms if ty == "n" and q in nodes and role.startswith(("stop", "platform"))]
        called = [(q, stops[q][0]["name"], nodes[q]) for q in members if q in stops and stops[q][0].get("name")]
        for q in members:
            if q in stops and stops[q][0].get("name"):
                continue
            if q not in found:
                lon, lat = nodes[q]
                d = np.hypot((ll[:, 0] - lon) * math.cos(math.radians(lat)), ll[:, 1] - lat) * 111195.0
                near = np.flatnonzero(d <= 250.0)
                near = [(d[i], stops[int(ids[i])]) for i in near[np.argsort(d[near])] if stops[int(ids[i])][0].get("name")]
                street = t["route"] in ("tram", "light_rail")
                hit = next((s for m, s in near if same_kind(s[0], t["route"]) and m <= (100 if street else 250)), None)
                if hit is None and not street and near:
                    hit = near[0][1]
                found[q] = hit
            hit = found[q]
            if hit is None:
                gone[rid].add(q)
                continue
            name, place = hit[0]["name"], hit[1:3]
            if any(o != q and n == name and metres(p, place) < PLACE_M for o, n, p in called):
                gone[rid].add(q)
                continue
            called.append((q, name, place))
            own = stops[q][0] if q in stops else {}
            named[q] = ({**own, **{a: b for a, b in hit[0].items() if a.startswith("name")}}, *nodes[q])
    return named, gone, {q for q, hit in found.items() if hit is None}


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


def route_name(tags, raw, row):
    names = [x["tags"]["name"] for x in row if x["tags"]["name"]]
    ends = f"{names[0]} - {names[-1]}" if names else ""
    if raw[0]["route"] == "train" and tags.get("service") != "high_speed" and re.search(r"\d{4}", tags["ref"]) and ends:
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


def heritage(t):
    return t.get("railway") == "preserved" or t.get("usage") == "tourism"


def high_speed_service(tags):
    return tags.get("service") == "high_speed" or tags.get("highspeed") == "yes"


def refused_service(tags, country):
    service = tags.get("service")
    if service in ("night", "tourism") or heritage(tags):
        return True
    return not country and (service == "long_distance" or high_speed_service(tags))


def fast_patterns(groups, rels, master):
    """Keep the best mapped track per stopping pattern, independent of train number and direction."""
    fast = {}
    for ids in groups.values():
        rid = max(ids, key=lambda r: len(rels[r][1]))
        numbers = [int(ref) for r in ids if (ref := rels[r][0].get("ref", "")).isdecimal()]
        t, ms = rels[rid]
        tags = {**t, "ref": str(min(numbers)) if numbers else "", "service": "high_speed"}
        for r in ids:
            master.pop(r, None)
            if "interval" in rels[r][0]:
                tags.setdefault("interval", rels[r][0]["interval"])
            if r != rid:
                del rels[r]
        rels[rid] = tags, ms
        fast[rid] = len(numbers) / (2 * 17) if numbers else 0.5
    return fast


def country_rates(routes, keys, fast, local, stated_tph):
    import realnet
    rates = {}
    groups = defaultdict(list)
    labels = {}
    for r in routes:
        if r["tags"]["type"] == "route_master":
            labels[f"m{r['id']}"] = r["tags"]
        else:
            groups[keys[r["id"]]].append(r)
    unused = set(stated_tph)
    for key, group in groups.items():
        rid = group[0]["id"]
        t = group[0]["tags"]
        label = labels.get(key, t)
        ref = label["ref"] or label["name"]
        rate = {"hsr": True, "cars": 12} if rid in fast else {}
        if ref in stated_tph:
            if ref not in unused:
                raise SystemExit(f"{LIST}: ambiguous country rate {ref!r}")
            unused.remove(ref)
            rate["tph"] = stated_tph[ref]
        elif not any(realnet.osm_minutes(r["tags"].get("interval", "")) for r in group):
            if t.get("realtracks") == "register":
                n = 1 if t["route"] == "train" else 2
            elif t["route"] == "train":
                n = fast.get(rid, 1 if any(r["id"] in local for r in group) else 0.5)
            else:
                continue
            rate["tph"] = [n, n, n / 12]
        if rate:
            rates[key] = rate
    if unused:
        raise SystemExit(f"{LIST}: unmatched country rates {sorted(unused)}")
    return rates


def cut(pack, rels, stops, ways, xy_of):
    """The pack's route relations as Overpass JSON (what realnet's `osm` adapter reads), and why the
    rest were dropped."""
    sys.path.insert(0, HERE)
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
        if refused_service(t, country):
            drop("service tag", t)
            continue
        fast = high_speed_service(t)
        if t.get("state") in SKIP_STATE or any(t.get(f"{x}:route") for x in ("disused", "proposed")):
            drop("not running", t)
            continue
        wt = [ways[r][0] for r in track_ways(ms, ways) if r in ways]
        if wt and sum(x.get("highspeed") == "yes" for x in wt) > MOSTLY * len(wt):
            if not country:
                drop("high-speed track", t)
                continue
            fast = True
        if wt and sum(map(heritage, wt)) > MOSTLY * len(wt):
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
        keep.append(rid)
        if masters.get(rid):
            master[rid] = max(masters[rid])
        routes[route_key(rid)].update(r for r, _, _ in inside)
        for r, _, ll in st:
            nodes[r] = ll
    high_speed = fast_patterns(patterns, rels, master)
    keep = [rid for rid in keep if rid in rels]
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
            platforms = [(r, nodes[r]) for ty, r, role in ms if ty == "n" and r in nodes and role.startswith("platform")]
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
        found, local = realtracks.register_locals(cc, mapped, nodes, ways, stops)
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
        extra["rates"] = country_rates([r for r in el if r["type"] == "relation"], keys, high_speed, local, stated(pack))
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


ORDER_NEAR_M = 300.0
ORDER_BACK_M = 300.0  # how far a stop may lie behind the one before and still count as forward
GAP_STRAIGHT = 1.3
LINK_COST = 3.0
ADD_FRAC = 0.15
ADD_KINDS = ("train", "subway")
SKIPS_STOPS = re.compile(r"express|rapid|limited|semi|\bexp\b|liner|rapide|expres|\bRE\d|\bICE?\b|快|急|特|準|экспресс|ekspres", re.I)
ADD_TRAIN_SPACING_M = 5000.0
EXPRESS_SPACING_M = 10000.0
UNOPENED = re.compile(r"planned|opening soon|under construction|proposed|zaijian|future|closed|out of service|disused|abandoned|\bu/c\b", re.I)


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
    stated = entry(city).get("left")
    return {"left": measured if stated is None else stated, "measured": measured, "votes": votes}


def _passes(p, P):
    """Every place along chain `P` that passes within ORDER_NEAR_M of `p` (both in metres), as (distance, arc), and
    the nearest distance."""
    import numpy as np
    A, d = P[:-1], P[1:] - P[:-1]
    L = np.hypot(*d.T)
    t = np.clip(((p - A) * d).sum(1) / np.maximum(L * L, 1e-9), 0, 1)
    dist = np.hypot(*(A + d * t[:, None] - p).T)
    if dist.min() > ORDER_NEAR_M:
        return [], float(dist.min())
    arc = np.r_[0, np.cumsum(L)][:-1] + t * L
    groups = []
    for i in np.flatnonzero(dist <= min(ORDER_NEAR_M, dist.min() + 60)):
        if groups and arc[i] - groups[-1][-1][1] < 400:
            groups[-1].append((dist[i], arc[i]))
        else:
            groups.append([(dist[i], arc[i])])
    return [min(g) for g in groups], float(dist.min())


def _forward(passes):
    """The stops, each with its `_passes`, can be called at in this order running one way along the chain."""
    at = -1e9
    for q in passes:
        nxt = [a for _, a in q if a >= at - ORDER_BACK_M]
        if not nxt:
            return False
        at = max(at, min(nxt))
    return True


def _one_way(passes):
    """`_forward` in either direction: a chain may start at either end of its line."""
    return _forward(passes) or _forward(passes[::-1])


def _improve(D, seed):
    """The open path `seed` through the distances `D`, made shorter by reversing runs and moving runs of 1 to 3
    stops till neither helps: (length, order)."""
    import numpy as np
    n = len(D)
    Z = np.zeros((n + 1, n + 1))  # node n is the path's open ends, at no distance from any stop
    Z[:n, :n] = D
    s = np.array(seed)
    while True:
        e = np.r_[n, s, n]
        i, j = np.triu_indices(n, 1)
        i, j = i + 1, j + 1
        gain = Z[e[i - 1], e[j]] + Z[e[i], e[j + 1]] - Z[e[i - 1], e[i]] - Z[e[j], e[j + 1]]
        b = int(gain.argmin())
        if gain[b] < -1:
            s = np.r_[s[:i[b] - 1], s[i[b] - 1:j[b]][::-1], s[j[b]:]]
            continue
        best = (-1.0, None)
        for w in (1, 2, 3):
            for a in range(n - w + 1):
                r, x = np.r_[s[:a], s[a + w:]], s[a:a + w]
                er = np.r_[n, r, n]
                out = Z[e[a], x[0]] + Z[x[-1], e[a + w + 1]] - Z[e[a], e[a + w + 1]]
                for y in (x, x[::-1]):
                    v = Z[er[:-1], y[0]] + Z[y[-1], er[1:]] - Z[er[:-1], er[1:]] - out
                    q = int(v.argmin())
                    if v[q] < best[0]:
                        best = (v[q], np.r_[r[:q], y, r[q:]])
        if best[1] is None:
            return float(D[s[:-1], s[1:]].sum()), [int(x) for x in s]
        s = best[1]


def _shortest(D, seed):
    """The shorter of the paths grown from `seed` and from one end of the two stops farthest apart."""
    import numpy as np
    far = np.unravel_index(np.argmax(D), D.shape)
    return min((_improve(D, o) for o in (list(seed), list(np.argsort(D[far[0]])))), key=lambda x: x[0])


class Walk:
    """A route's ways as a graph, for a route with a gap or a missing way, each stop (`pts`, metres) tied to the ways
    within ORDER_NEAR_M. `off` is each stop's distance from the ways, `along` the distances along the track between
    stops and `d` the ones to order by: GAP_STRAIGHT times the straight line where the track does not connect them or
    is far out of the way (parallel tracks that meet far off). `ok` is False with no way to make a graph of."""

    def __init__(self, wl, pts, xy_of, f):
        import numpy as np
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra
        ids, at, edges = {}, [], []
        for w in wl:
            known = [(int(x), p) for x in w if (p := xy_of(int(x))) is not None]
            for x, p in known:
                if x not in ids:
                    ids[x] = len(at)
                    at.append(p)
            edges += [(ids[a], ids[b]) for (a, _), (b, _) in zip(known, known[1:])]
        self.ok = bool(edges)
        if not edges:
            return
        self.loose = [ids[x] for x in _loose_ends(wl) if x in ids]
        self.nodes, self.pts = np.array(at) * f, np.array(pts)
        E = np.array(edges)
        A = self.nodes[E[:, 0]]
        d = self.nodes[E[:, 1]] - A
        L = np.maximum(np.hypot(*d.T), 0.01)
        self.n = n = len(at)
        I, J, W, self.off = list(E[:, 0]), list(E[:, 1]), list(L), []
        for m, p in enumerate(self.pts):
            t = np.clip(((p - A) * d).sum(1) / (L * L), 0, 1)
            dist = np.hypot(*(A + d * t[:, None] - p).T)
            best = dist.min()
            self.off.append(float(best))
            if best <= ORDER_NEAR_M:
                for q in np.flatnonzero(dist <= best + 25):
                    I += [n + m] * 2
                    J += list(E[q])
                    W += [t[q] * L[q] + 0.1, (1 - t[q]) * L[q] + 0.1]
        self.edges = I, J, W
        G = coo_matrix((W, (I, J)), shape=(n + len(pts),) * 2).tocsr()
        dist, self.pred = dijkstra(G, directed=False, indices=np.arange(n, n + len(pts)), return_predecessors=True)
        self.along = dist[:, n:]
        self.straight = np.linalg.norm(self.pts[:, None] - self.pts[None], axis=2)
        self.d = np.where(self._direct(self.along, self.straight), self.along, GAP_STRAIGHT * self.straight)

    def _direct(self, along, straight):
        import numpy as np
        return along <= np.maximum(2.5 * straight, 2000)

    def line(self, order):
        """The walk through the stops in `order`, metres: along the track, and between two the ways don't join over
        the ways with their loose ends linked. For drawing: `d` orders the stops."""
        out = []
        for a, b in zip(order, order[1:]):
            direct = self._direct(self.along[a, b], self.straight[a, b])
            pred = self.pred[a] if direct else self._linked(a, b)
            path, v = [], self.n + b
            while v != self.n + a:
                path.append(v)
                v = pred[v]
            out += [self.pts[a]] * (not out) + [self.nodes[v] if v < self.n else self.pts[v - self.n] for v in path[::-1]]
        return out

    def _linked(self, a, b):
        """The predecessors from stop `a` over the graph with the loose ends and stops `a` and `b` linked to each
        other, a link costing LINK_COST times its length, and each of the two tied to its nearest two nodes."""
        import numpy as np
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra
        at = np.vstack([self.nodes, self.pts])
        stops = (self.n + a, self.n + b)
        ends = np.array([*self.loose, *stops])
        i, j = np.triu_indices(len(ends), 1)
        ties = [(s, int(q)) for s in stops for q in np.argsort(np.hypot(*(self.nodes - at[s]).T))[:2]]
        I, J = np.r_[ends[i], [s for s, _ in ties]], np.r_[ends[j], [q for _, q in ties]]
        cost = np.r_[np.full(len(i), LINK_COST), np.ones(len(ties))]
        weights = dict(zip(zip(*self.edges[:2]), self.edges[2]))
        for u, v, w in zip(I.tolist(), J.tolist(), (cost * np.hypot(*(at[I] - at[J]).T) + 0.1).tolist()):
            weights[u, v] = min(w, weights.get((u, v), w))  # a sparse matrix would add the two up
        G = coo_matrix((list(weights.values()), tuple(zip(*weights))), shape=(len(at),) * 2).tocsr()
        return dijkstra(G, directed=False, indices=stops[0], return_predecessors=True)[1]


def _loose_ends(wl):
    """The way ends that no other way shares."""
    uses = Counter(int(x) for w in wl for x in set(map(int, w)))
    return [x for w in wl for x in (int(w[0]), int(w[-1])) if uses[x] == 1]


def _track_tips(wl, line, gaps, xy_of):
    """Where the track ends, (lon, lat): the line's two ends, or with gaps every way end that no other way shares."""
    if not gaps:
        return [line[0], line[-1]] if line else []
    return [p for x in _loose_ends(wl) if (p := xy_of(x)) is not None]


def _off_track(idx, off, ends, gapped=False):
    """The stops `idx` less those off the line's track: over ORDER_NEAR_M when at most a tenth are, then over 1 km
    when under a third are; more than that is half-mapped track, and all stay. `ends` are termini just past it.
    `gapped` holds only the 1 km step: a stop nearer than that is beside a missing piece of track."""
    steps = (ORDER_NEAR_M, lambda n, of: n <= 0.1 * of), (1000.0, lambda n, of: n < of / 3)
    for limit, few in steps[gapped:]:
        far = {i for i in idx if off[i] > limit and i not in ends}
        if far and few(len(far), len(idx)):
            idx = [i for i in idx if i not in far]
    return idx


def route_line(stops, wl, full, xy_of, k, stop_tags):
    """A route's line and its stops in the order they lie along its track: `stops` is [(node id, (lon, lat))] in
    member order, `wl` the ways' node lists, `full` whether every way of the track is in the tables (else no stop is
    taken for off it). Returns (line of (lon, lat), stops, whether it is a ring, gaps between the ways)."""
    import numpy as np
    q = chain(wl, xy_of, k)
    gaps = sum(not {int(a[0]), int(a[-1])} & {int(b[0]), int(b[-1])} for a, b in zip(wl, wl[1:]))
    n = len(stops)
    if len(q) < 2 or n < 2:
        return q, stops, False, gaps
    f = np.array([k * 111195.0, 111195.0])
    pts = [np.array(ll) * f for _, ll in stops]
    names = [stop_tags(r).get("name") for r, _ in stops]
    back = None
    if not gaps:
        back = retrace_half(q, k)
        if back and all(_passes(p, np.array(back) * f)[0] for p in pts):
            q = back
        else:
            back = None
            at = [_passes(p, np.array(q) * f)[0] for p in pts]
            if all(at) and _one_way(at):
                return q, stops, metres(q[0], q[-1]) < 300, gaps
    closed = not gaps and not back and metres(q[0], q[-1]) < 300
    closing = not back and n > 4 and names[0] and names[0] == names[-1] and metres(stops[0][1], stops[-1][1]) < PLACE_M
    once = []
    for i in range(n - 1 if closing else n):
        if not (names[i] and any(names[j] == names[i] and math.dist(pts[i], pts[j]) < PLACE_M for j in once)):
            once.append(i)

    def result(order, line=None, ring=False):
        if closing and ring:
            order = order + [n - 1]
        return line or q, [stops[i] for i in order], ring, gaps

    if not gaps:
        P = np.array(q) * f
        ps = {i: _passes(pts[i], P) for i in once}
        off = {i: 0.0 if ps[i][0] else ps[i][1] for i in once}
        if closed:
            kept = _off_track(once, off, ()) if full else once
            on = [ps[i][0] for i in kept if ps[i][0]]
            total = float(np.hypot(*np.diff(P, axis=0).T).sum())

            def turns(at):  # forward from some place round the ring
                return any(_forward([[(d, a + total if a < cut else a) for d, a in g] for g in at])
                           for cut in [g[0][1] - 1 for g in at] or [0])
            if turns(on) or turns(on[::-1]):  # not `_one_way`: each direction turns the ring its own way
                out = set(once) - set(kept)
                return q, [s for i, s in enumerate(stops) if i not in out], True, gaps
            arc = {i: a for i, (_, a) in zip(kept, _arcs([stops[i] for i in kept], q, k)[0])}
            order = sorted(kept, key=lambda i: (arc[i] - arc[kept[0]]) % total)
            if sum((arc[b] - arc[a]) % total > total / 2 for a, b in zip(kept, kept[1:])) > len(kept) / 2:
                order = order[:1] + order[:0:-1]
            return result(order, ring=True)
        tips = (P[0], P[-1])  # a terminus a little past one stays; with gaps any loose end would pass for the end
        end = {i for i in once if 0 < off[i] <= 1500 and min(math.dist(pts[i], p) for p in tips) <= off[i] + 5}
        if full:
            once = _off_track(once, off, end)
        seq = [ps[i][0] for i in once if ps[i][0]]  # a stop off the track says nothing about the order
        if len(once) < 3 or (all(ps[i][0] or i in end for i in once) and _one_way(seq)):
            return result(once)
        if full:
            arc = {i: a for i, (_, a) in zip(once, _arcs([stops[i] for i in once], q, k)[0])}
            along = sorted(once, key=arc.get)
            if sum(arc[b] < arc[a] for a, b in zip(once, once[1:])) > (len(once) - 1) / 2:
                along = along[::-1]

            def span(order):
                return sum(math.dist(pts[a], pts[b]) for a, b in zip(order, order[1:]))
            return result(along if span(once) - span(along) > 600 and not _one_way(seq) else once)

    walk = Walk(wl, [pts[i] for i in once], xy_of, f)
    if not walk.ok:
        return q, stops, False, gaps
    kp = list(range(len(once)))
    if full:
        kp = _off_track(kp, walk.off, (), gapped=True)
    D = walk.d[np.ix_(kp, kp)]
    m = len(kp)
    order = list(range(m))
    listed = sum(D[i, i + 1] for i in range(m - 1))
    ring = False
    if m >= 3:
        arc = [a for _, a in _arcs([stops[once[i]] for i in kp], q, k)[0]]
        best, found = min(_shortest(D, range(m)), _shortest(D, sorted(range(m), key=arc.__getitem__)), key=lambda x: x[0])
        a, b = kp[found[0]], kp[found[-1]]
        ring = m > 3 and (walk.along[a, b] < 0.5 * best or walk.straight[a, b] < 0.28 * best)
        if not ring and listed - best > 600 and listed > 1.08 * best:
            order = found
            pos = {x: i for i, x in enumerate(order)}
            if sum(pos[i + 1] < pos[i] for i in range(m - 1)) > (m - 1) / 2:
                order = order[::-1]
    o = [kp[i] for i in order]
    line = [tuple(float(v) for v in p / f) for p in walk.line(o)]
    return result([once[i] for i in o], line if len(line) > 1 else None, ring)


def _owners(t, master_tags):
    return {x.get(a) for x in (t, *master_tags) for a in ("network", "operator", "name", "name:en")} - {None, ""}


def _not_ours(tg, said, route, mine):
    """A stop node for another kind of train (`said`: the kinds it names) or another network's or operator's."""
    own = {tg.get("network"), tg.get("operator")} - {None, ""}
    return bool((said and route not in said) or (own and mine and not own & mine))


def add_ends(t, master_tags, line, wl, order, gaps, stops, stop_ids, stop_ll, k, inside, xy_of):
    """A train or metro line runs to the end of its track: the farthest open station within 400 m of where the track
    ends, over 1 km from every listed stop and past the last one, is added. An express gets only one its relation
    names. Returns (line, stops), the line walked on to an added end where the ways have gaps."""
    import numpy as np
    route = t.get("route")
    if route not in ADD_KINDS or len(order) < 2:
        return line, order
    first, last = order[0][1], order[-1][1]
    label = " ".join([label_of(t), *(str(m.get("name:en") or m.get("name")) for m in master_tags)])
    spacing = sum(metres(a[1], b[1]) for a, b in zip(order, order[1:])) / (len(order) - 1)
    express = bool(SKIPS_STOPS.search(label)) or (spacing > EXPRESS_SPACING_M and t.get("service") not in ("commuter", "regional"))
    said = fold(" ".join(str(t.get(a, "")) for a in ("name", "name:en", "from", "from:en", "to", "to:en")))
    mine = _owners(t, master_tags)

    def serves(tg):
        m = modes(tg)
        return tg.get("railway") in ("stop", "station", "halt") and bool(tg.get("name")) and active(tg) \
            and not _not_ours(tg, m, route, mine) and not (route == "subway" and tg["railway"] == "station" and not m)
    best = {}  # end of the list -> (distance past it, node id)
    for p in _track_tips(wl, line, gaps, xy_of):
        near = min(range(len(order)), key=lambda i: metres(p, order[i][1]))
        if metres(p, order[near][1]) < 1000 or near not in (0, len(order) - 1):
            continue
        end = 0 if near == 0 else 1
        if metres(p, (last, first)[end]) <= metres(first, last):
            continue
        d = np.hypot((stop_ll[:, 0] - p[0]) * k, stop_ll[:, 1] - p[1]) * 111195.0
        close = np.flatnonzero(d <= 400.0)
        for i in close[np.argsort(d[close])]:
            r = int(stop_ids[i])
            tg, ll = stops[r][0], stops[r][1:3]
            if express and not any(fold(tg.get(a)) and fold(tg.get(a)) in said for a in ("name", "name:en")):
                continue
            if serves(tg) and inside(ll) and min(metres(ll, s[1]) for s in order) > 1000:
                past = metres(p, (first, last)[end])
                if end not in best or past > best[end][0]:
                    best[end] = (past, r)
                break
    for end, (_, r) in best.items():
        x = (r, tuple(stops[r][1:3]))
        order = [x, *order] if end == 0 else [*order, x]
    if best and gaps:
        f = np.array([k * 111195.0, 111195.0])
        walk = Walk(wl, [np.array(ll) * f for _, ll in order], xy_of, f)
        if walk.ok:
            line = [tuple(float(v) for v in p / f) for p in walk.line(list(range(len(order))))]
    return line, order


def add_stops(stops, q, k, cands, stop_tags, inside, train, limit=True):
    """T-3782: `cands`, [(node id, (lon, lat))] passenger stops lying on the relation's ways that it does not list
    (JR Tokaido Main Line skips Nagoya), added to its `stops` in track order, between its first and last, when it
    misses at most 3 or 15% as many as it lists, the stop is not within 400 m of a same-named listed one (150 m of
    any other), and a train route's listed stops lie under ADD_TRAIN_SPACING_M apart on average. `limit` False (a
    stop the route master's other direction was given) skips the count and spacing limits. Stops count only where
    `inside` (the pack): the line is cut to it anyway. Returns (node ids or None when none added, number added)."""
    if len(stops) < 2 or not cands:
        return None, 0
    ids = [r for r, _ in stops]
    pos = dict(stops)
    arc = {r: a for r, (_, a) in zip(ids, _arcs(stops, q, k)[0])}
    fwd = arc[ids[-1]] >= arc[ids[0]]
    if any((arc[b] - arc[a]) * (1 if fwd else -1) < -50.0 for a, b in zip(ids, ids[1:])):
        return None, 0
    names = [(stop_tags(r).get("name"), pos[r]) for r in ids]
    new = []
    for r, ll in cands:
        nm = stop_tags(r).get("name")
        if not nm or r in pos or not inside(ll):
            continue
        if any(metres(ll, p) < (PLACE_M if n == nm else 150.0) for n, p in names + [(stop_tags(x).get("name"), l) for x, l in new]):
            continue
        new.append((r, ll))
    served = len({stop_tags(r).get("name") for r in ids if inside(pos[r])})
    inner = [pos[r] for r in ids if inside(pos[r])]
    gap = sum(metres(a, b) for a, b in zip(inner, inner[1:])) / max(1, len(inner) - 1)
    if not new or (limit and ((train and gap > ADD_TRAIN_SPACING_M) or len(new) > max(3, ADD_FRAC * served))):
        return None, 0
    lo, hi = min(arc.values()), max(arc.values())
    ok = [(a, r) for (r, _), (d, a) in zip(new, _arcs(new, q, k)[0]) if d <= ORDER_NEAR_M and lo < a < hi]
    if not ok:
        return None, 0
    merged = sorted([(arc[r], r) for r in ids] + ok, reverse=not fwd)
    return [r for _, r in merged], len(ok)


def track_stops(t, master_ids, rels, wl, stops, stop_ids):
    """Passenger stops (railway stop or halt) on the ways of a relation `t`, that its own network or
    operator allows: a stop tagged with a network (or operator) must carry the relation's own
    (`network`/`operator`, its name or its route master's); a stop for another kind of train
    (`subway=yes` on a train route) is not this route's, and a stop position with no `railway` tag (a bus's)
    needs a yes for this kind. [(node id, (lon, lat))]."""
    import numpy as np
    if not wl:
        return []
    on = np.intersect1d(stop_ids, np.unique(np.concatenate([np.asarray(w, dtype=np.int64) for w in wl])))
    mine = _owners(t, [rels[m][0] for m in master_ids or []])
    out = []
    for r in on:
        r = int(r)
        tg = stops[r][0]
        if tg.get("railway") not in ("stop", "halt") and tg.get("public_transport") != "stop_position":
            continue
        said = {m for m in KINDS if tg.get(m) == "yes"}
        if not tg.get("railway") and t.get("route") not in said:
            continue
        if _not_ours(tg, said, t.get("route"), mine) or not tg.get("name") or not active(tg):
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
            by_cc[extract_region(i, reg)].append(i)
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


def farther_path(out_dir, city):
    return os.path.join(out_dir, f"auto_{city}_farther.json")


def retry_ends(city, bad, farther):
    """Map each newly refused terminal to its stop index. Node ids, unlike names, distinguish
    the two ends even when stations share a name or realsave tidies it."""
    model = None
    retry = {}
    for key, failure in bad.items():
        if key in farther:
            continue
        # A reversal at an end names the same node twice (turns.rs no_room_stops).
        match = re.fullmatch(r"NoRoomForCrossovers \{ line: \d+, from: (\d+), to: \1 \} (.+) to \2", failure["refused"] or "")
        if not match:
            continue
        if model is None:
            with open(os.path.join(OUT, f"{city}_real.json"), encoding="utf-8") as f:
                net = json.load(f)
            with open(os.path.join(OUT, f"{city}_real_corridors.json"), encoding="utf-8") as f:
                lines = json.load(f)["model"]["lines"]
            model = {line_key(net, l): m["stops"] for l, m in zip(net["lines"], lines) if m}
        stops = model[key]
        node = int(match[1])
        if stops[0] != stops[-1] and node in (stops[0], stops[-1]):
            retry[key] = 0 if node == stops[0] else -1
    return retry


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
    farther = {}
    ends_path = farther_path(OUT, city)
    drop_path = os.path.join(OUT, f"auto_{city}_drop.json")
    for p in (drop_path, ends_path, *(first_path(city, n) for n in FIRST_KEPT)):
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
        retry = retry_ends(city, bad, farther)
        drop = {k: v for k, v in bad.items() if k not in retry}
        if retry:
            farther.update(retry)
            with open(ends_path, "w", encoding="utf-8") as f:
                json.dump(farther, f, indent=1, ensure_ascii=False)
        if drop:
            all_dropped = {**dropped(city), **drop}
            with open(drop_path, "w", encoding="utf-8") as f:
                json.dump(all_dropped, f, indent=1, ensure_ascii=False)
        with open(log, "a", encoding="utf-8") as f:
            if retry:
                f.write(f"== again with ends farther out: {sorted(bad[k]['name'] for k in retry)}\n")
            if drop:
                f.write(f"== again without {len(drop)} lines that did not run: {sorted(x['name'] for x in drop.values())}\n")
    return report(city, times)


def hop_metres(stops, chain):
    """Metres between consecutive model stops, or None for a stop off the track."""
    from shapely.geometry import LineString, Point
    track = [LineString(pts) for pts in chain]
    start = [0.0, *accumulate(t.length for t in track)]
    at, i, last = [], 0, 0.0
    for x, y in stops:
        p = Point(x, y)
        hits = ((k, start[k] + t.project(p)) for k, t in enumerate(track[i:], i) if t.distance(p) < 1)
        hit = next(((k, d) for k, d in hits if d >= last - 1), None)
        if hit is None:
            return None
        i, last = hit
        at.append(last)
    return [b - a for a, b in zip(at, at[1:])]


def detours(city, track):
    """Longest detour per line, stop pair and direction. Older snapshots lack run distances."""
    import reallevels
    with open(os.path.join(OUT, f"{city}_real_corridors.json"), encoding="utf-8") as f:
        model = json.load(f)["model"]
    laid = [reallevels.edge_line(model, e) for e in model["edges"]]
    found = {}
    offset = 0
    for line, count in zip(track["lines"], track["demand"]["line_n"]):
        m = model["lines"][line["index"]]
        if not m or len(m["stops"]) != count or "hop_m" not in line:
            return None
        want = hop_metres([model["nodes"][n]["xy"] for n in m["stops"]],
                          [laid[c >> 1][::-1 if c & 1 else 1] for c in m["path"]])
        if want is None:
            return None
        names = [track["stations"][n]["name"] for n in track["demand"]["stops"][offset:offset + count]]
        offset += count
        for direction, got, step in zip(("out", "back"), line["hop_m"], (1, -1)):
            stops = names[::step]
            for a, b, g, w in zip(stops, stops[1:], got, want[::step]):
                if g <= max(w + DETOUR_M, DETOUR_RATIO * w):
                    continue
                hop = {"line": line["name"], "direction": direction, "from": a, "to": b,
                       "save_m": round(g), "model_m": round(w)}
                key = (line["name"], a, b, direction)
                if key not in found or found[key]["save_m"] < g:
                    found[key] = hop
    return sorted(found.values(), key=lambda h: h["model_m"] - h["save_m"])


def print_detours(r):
    hops = r.get("detours")
    if hops is None:
        print(f"{r['city']}: detours not checked")
        return
    print("\n".join([f"{r['city']}: {len(hops)} hops with a detour"] + [
        f"   {h['line']} {h.get('direction', '')}, {h['from']} to {h['to']}: {h['save_m']} m, {h['model_m']} in the model" for h in hops]))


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
    if r["save_bytes"]:
        with open(os.path.join(OUT, f"{city}_real_track.json"), encoding="utf-8") as f:
            track = json.load(f)
        r["detours"] = detours(city, track)
        r["capacity_rows"] = track.get("capacity_rows")
        print_detours(r)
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
        name = l["name"]
        if l["stops"]:
            a, b = (d["nodes"][l["stops"][i]].get("name", "").split(" / ")[0] for i in (0, -1))
            ends = a if a == b else f"{a} - {b}"
            for suffix in (f" {ends} express", f" {ends}"):
                if name.endswith(suffix):
                    name = name[:-len(suffix)]
                    break
        routes.add(name)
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
        print_detours(r)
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
    """Only offer networks with a shipped save."""
    import realnet
    have = []
    for network in realnet.SHIPPED:
        if os.path.exists(os.path.join(ROOT, "data", "packs", "real", f"{network}.save")):
            row = entry(network)
            have.append({"id": network, "start": row.get("start", network), **({"country": row["country"]} if row.get("country") else {})})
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
