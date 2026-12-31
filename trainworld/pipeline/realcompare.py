"""T-8515: a rebuilt real network against the one it replaces (docs/architecture.md "Real networks"; run by
`realauto.py ship` and `compare`).

Both saves are opened by one `realsave` (`rates`), so a change in the game's timing counts for both. High demand only.
Gains are named and never hold a city."""
import json
import math
import os
import subprocess
import sys
import tempfile
import unicodedata

from readsave import unwrap
from reallabels import unplatformed

NAMED_TPH = (0.8, 1.25)
STOP_TPH, STOP_ASK = 0.6, 0.9
STOP_CITY_TPH = 0.9
PAIR_SHARE, PAIR_STOPS = 0.5, 2
NAMED_TRIP, STOP_TRIP, TRIP_MIN = 0.1, 1.25, 5
STOP_STOPS = 0.8
HOP_RATIO, HOP_M = 1.5, 300
SHOWN = 3


def rates(exe, save):
    """The save's lines, as `realsave --rates` prints them."""
    header, track = unwrap(save)
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "track.twt")
        with open(p, "wb") as f:
            f.write(track)
        run = subprocess.run([exe, "--rates", p, str(header.get("level", 0))], stdout=subprocess.PIPE,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if run.returncode:
        sys.exit(f"{save} did not open (realsave's reason above)")
    return json.loads(run.stdout)


def hops_off(line, pieces):
    """Per hop of a corridor file's line, whether any of it runs on track that isn't mapped; None where its stops
    don't lie along its path."""
    ends = [pieces[pid]["ends"][::way] for pid, way, *_ in line["path"]]
    if not ends:
        return None
    nodes = [ends[0][0], *(b for _, b in ends)]
    off = [pieces[pid]["off_graph"] for pid, *_ in line["path"]]
    at = []
    for stop in line["stops"]:
        try:
            at.append(nodes.index(stop, at[-1] if at else 0))
        except ValueError:
            return None
    return [any(off[a:b]) for a, b in zip(at, at[1:])]


def build_facts(save, count):
    """Per line of a built save, in its order, the trains an hour its data asks for and `hops_off`, from the build's
    files beside it; None for each that a missing file, or one of another number of lines, can't say."""
    def read(name):
        p = f"{save.removesuffix('.save')}{name}.json"
        if not os.path.exists(p):
            return None
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    unknown = [None] * count
    net, track, corridors = read(""), read("_track"), read("_corridors")
    if not track or len(track["lines"]) != count:
        return unknown, unknown
    index = [l["index"] for l in track["lines"]]
    return ([net["lines"][i]["tph"][0] for i in index] if net else unknown,
            [hops_off(corridors["lines"][i], corridors["pieces"]) for i in index] if corridors else unknown)


def key(name):
    """A route's or station's name as two builds compare it: either case, full-width letters or plain."""
    return unicodedata.normalize("NFKC", name).casefold()


def route(line):
    """A line's name without the ends the builder adds to it."""
    name = line["name"]
    if line["stops"]:
        a, b = (line["stops"][i].split(" / ")[0] for i in (0, -1))
        ends = a if a == b else f"{a} - {b}"
        for suffix in (f" {ends} express", f" {ends}"):
            if name.endswith(suffix):
                return name[:-len(suffix)]
    return name


def places(line):
    """Its stops' names without a platform ending (saves built before `place_names` have them)."""
    return [unplatformed(s) for s in line["stops"]]


def save_service(lines):
    """(routes, served stations) of a save's lines."""
    return {route(l) for l in lines}, {s for l in lines for s in places(l) if s}


def lost(old, new):
    """The names of `old` that `new` has under no spelling (`key`)."""
    have = set(map(key, new))
    return sorted(n for n in old if key(n) not in have)


def pairs(old, new):
    """{index in new: index in old}, one to one: names change between builds, so the lines sharing the most stop names
    go together, then those of one route, then the nearest in the list. Lines that only cross are not one line: it
    takes half of the shorter one's stops, and at least two."""
    a, b = ([(set(map(key, places(l))) - {""}, key(route(l))) for l in lines] for lines in (old, new))
    found = []
    for i, (was, r) in enumerate(a):
        for j, (now, q) in enumerate(b):
            both = len(was & now)
            if both >= max(PAIR_STOPS, PAIR_SHARE * min(len(was), len(now))):
                found.append((-both / len(was | now), r != q, abs(i - j), i, j))
    out, used = {}, set()
    for *_, i, j in sorted(found):
        if i not in used and j not in out:
            out[j] = i
            used.add(i)
    return out


def moved(was, now):
    """How far a figure moved, either way alike."""
    if was == now:
        return 0.0
    return abs(math.log(now / was)) if was > 0 and now > 0 else math.inf


def tph(line):
    return line["tph"] if line["running"] else 0


def hops(line):
    """(from, to, metres, hop) of every hop of both runs, the hop counted along the line's stops."""
    names = places(line)
    n = len(names) - 1
    for run, step in zip(line["hop_m"], (1, -1)):
        stops = names[::step]
        for k, (a, b, m) in enumerate(zip(stops, stops[1:], run)):
            yield a, b, m, k if step == 1 else n - 1 - k


def longer_hops(old, new, off):
    """[(text, stops the city, size)] of the new line's hops far longer than the old line's between the same stops,
    each once. A hop not known to be on mapped track counts as off it."""
    was = {}
    for a, b, m, _ in hops(old):
        hop = key(a), key(b)
        was[hop] = max(m, was.get(hop, 0))
    known = off is not None and len(off) == len(new["stops"]) - 1
    found = {}
    for a, b, m, k in hops(new):
        w = was.get((key(a), key(b)))
        if w is None or m <= max(HOP_RATIO * w, HOP_RATIO * new["straight_m"][k], w + HOP_M):
            continue
        if k not in found or m > found[k][0]:
            found[k] = m, f"{a} - {b} {w:.0f} > {m:.0f} m", not known or off[k], moved(w, m)
    return [row[1:] for row in found.values()]


def compare_line(old, new, ask, off):
    """What moved between two builds of a line: None, or (stops the city, size, text)."""
    parts = []
    was, now = tph(old), tph(new)
    thin = now < STOP_TPH * was and (ask is None or now < STOP_ASK * ask)
    named = not NAMED_TPH[0] * was <= now <= NAMED_TPH[1] * was
    a, b = old["trip_min"], new["trip_min"]
    if old["running"] and new["running"] and abs(b - a) > max(NAMED_TRIP * a, TRIP_MIN):
        parts.append((f"trip {a:.0f} > {b:.0f} min", b > STOP_TRIP * a, moved(a, b)))
    a, b = len(old["stops"]), len(new["stops"])
    if a != b:
        parts.append((f"stops {a} > {b}", b < STOP_STOPS * a, moved(a, b)))
    parts += longer_hops(old, new, off)
    if not parts and not named:
        return None
    parts.append((f"trains/h {was:.1f} > {now:.1f}", thin, moved(was, now) if named else 0))
    text = ", ".join(t + (" STOP" if stop else "") for t, stop, _ in parts)
    asks = "" if ask is None else f", asks {ask:.1f}"
    return any(p[1] for p in parts), max(p[2] for p in parts), f"{new['name']}: {text}{asks}"


def compare(old, new, asks=None, offs=None):
    """The new save's lines against the old's (`rates` of each, `build_facts` of the new): city sums, the lines that
    moved with the worst first, the lost routes and stations, and whether they hold the city."""
    unknown = [None] * len(new)
    asks, offs = asks or unknown, offs or unknown
    partner = pairs(old, new)
    rows = [r for j, i in partner.items() if (r := compare_line(old[i], new[j], asks[j], offs[j]))]
    rows += [(False, math.inf, f"{l['name']}: gone, {tph(l):.1f} trains/h") for i, l in enumerate(old) if i not in partner.values()]
    rows += [(False, 0, f"{l['name']}: new, {tph(l):.1f} trains/h") for j, l in enumerate(new) if j not in partner]
    rows.sort(key=lambda r: (not r[0], -r[1]))
    (routes, stations), (now_routes, now_stations) = save_service(old), save_service(new)
    sums = {"trains/h": [sum(map(tph, s)) for s in (old, new)],
            "trains": [sum(l["trains"] for l in s if l["running"]) for s in (old, new)], "lines": [len(old), len(new)]}
    was, now = sums["trains/h"]
    gone = {"routes": lost(routes, now_routes), "stations": lost(stations, now_stations)}
    fewer = now < STOP_CITY_TPH * was
    return {"sums": sums, "named": [text for _, _, text in rows], "lost": gone, "fewer": fewer,
            "stop": fewer or any(gone.values()) or any(r[0] for r in rows)}


def compare_saves(exe, old, new):
    was, now = rates(exe, old), rates(exe, new)
    return compare(was, now, *build_facts(new, len(now)))


def table(results, accepted):
    """Prints {city: `compare`'s}: the cities held, then those with something to name, the rest as one count."""
    held = [c for c, r in results.items() if r["stop"] and c not in accepted]
    order = sorted(results, key=lambda c: (c not in held, not results[c]["stop"]))
    quiet = [c for c, r in results.items() if not r["stop"] and not r["named"]]
    for city in order:
        r = results[city]
        if city in quiet and len(results) > 1:
            continue
        was, now = r["sums"]["trains/h"]
        change = f" {100 * (now / was - 1):+.0f}%" if was else ""
        sums = "   ".join(f"{k} {a:.0f} > {b:.0f}{change if k == 'trains/h' else ''}" for k, (a, b) in r["sums"].items())
        end = "   STOP" if city in held else f"   accepted: {accepted[city]}" if r["stop"] else ""
        print(f"{city:5} {sums}{end}")
        if r["fewer"]:
            print(f"      over {100 * (1 - STOP_CITY_TPH):.0f}% fewer trains/h STOP")
        for what, names in r["lost"].items():
            if names:
                print(f"      {len(names)} {what} lost STOP: {', '.join(names)}")
        shown = r["named"][:SHOWN] if len(results) > 1 else r["named"]
        for text in shown:
            print(f"      {text}")
        if len(shown) < len(r["named"]):
            print(f"      +{len(r['named']) - len(shown)} more: compare {city}")
    print(f"{len(quiet)} {'city' if len(quiet) == 1 else 'cities'}: nothing moved. {len(held)} held" + (f": {', '.join(held)}. To ship anyway: " if held else "")
          + " ".join(f'--accept {c}="why"' for c in held))
