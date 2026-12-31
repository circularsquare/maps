"""T-3225: automatic real networks from noritetsu's local OSM extract (notes/T-3225.md).

    python pipeline/realauto.py extract [id ...]          # the extract cut to each city -> $REALNET_OUT/osm_<id>.json
    python pipeline/realauto.py build [id ...] [--jobs N] # extract, net, geom, corridors, realsave, gamesave; a report per city
    python pipeline/realauto.py report [id ...]           # the reports' table again
    python pipeline/realauto.py ship [id ...] [--accept <id>="reason"] [--exe <realsave>] # the builds in $REALNET_OUT that passed and lose nothing big against the shipped saves (`realcompare`) -> data/packs/real, and the app's list; --accept, repeatable, takes a city past its losses
    python pipeline/realauto.py compare [id ...] [--exe <realsave>] # the same comparison, shipping nothing; with no --exe it needs REALSAVE_EXE
    python pipeline/realauto.py compare <old.save> <new.save> [--exe <realsave>]
    python pipeline/realauto.py drop <id>                 # (a build step) the lines in auto_<id>_drop.json out of the network JSON
    python pipeline/realauto.py keep <id> <save> [label]  # the city's keep list from a save's lines (label: where the save is from)

The networks are in `realauto.json` (a city pack id or a country with a start pack); with no ids a
command takes them all. Any registry city with a pack can be built: `build <id>` takes ids not in the
list too. `ship` and `compare` take the hand-made seven and the listed ones with "ship": true, so a city goes on the
new game sheet by an entry there.
The side the trains keep to is measured from the two directions' own tracks (`realside.running_side`); a city whose tracks
give no majority fails the build until its entry says `left` (which always wins; an entry needs no `ship`).
realnet.py makes each of these cities a `CITIES` entry with one `osm` source, so its own commands (net,
geom, corridors, gamesave, ship) run on these as on the hand-made seven.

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
`detours` (hops over 1.5 times as long as in the corridor model and over 300 m longer), and
`pass`: the save was written, 2 or more lines, at least 90% of the first build's running, no route lost
and no reported detour over 2 km longer.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import accumulate

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I omits the script folder
from realconfig import HERE, LIST, MAPS, OUT, ROOT, entry, farther_path, line_key, listed
from realextract import cmd_extract
from reallabels import latin
from realside import side

KEEP_DIR = os.path.join(HERE, "realauto_keep")
APP_LIST = os.path.join(ROOT, "app", "src", "game", "realNetworks.json")

PASS_RUNNING = 0.9
# T-3790: leaving lines out changes the track model, so other lines can stop running (Saint Petersburg: 19 left out,
# then 9 more broken in the save); the city is built again until every line runs, at most this many times in all
BUILD_PASSES = 4
# T-8240: a hop this much longer in the save than in the corridor model, in metres and in proportion, is a detour
DETOUR_M, DETOUR_RATIO = 300.0, 1.5
REFUSE_M = 2000


def py(*args):
    return [sys.executable, "-u", *args]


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


def last_realsave(city):
    """The log from the last realsave on: the finished build's, not the one before a drop."""
    log = open(os.path.join(OUT, f"auto_{city}.log"), encoding="utf-8", errors="replace").read()
    return log[log.rfind("== realsave"):]


def not_running(city):
    """{line key: its name, end stations, why and any refused turnback} of the network's lines that the last
    realsave's `<city>_real_track.json` does not run. Why is the log's; realsave passes over a line `corridors`
    left out of its model without a word."""
    log = last_realsave(city)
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
        sides = side(city, json.load(f))
    if sides["left"] is None:
        with open(log, "w", encoding="utf-8") as f:
            f.write(f"== side unknown: give {city} `left` in {LIST}\n")
        return report(city, {}, failed="side unknown")
    flags = ["--left"] if sides["left"] else []
    if sides["other"]:
        flags += ["--other-side", ",".join(sides["other"])]
    steps = [("net", py(os.path.join(HERE, "realnet.py"), "net", city)),
             ("drop", py(os.path.abspath(__file__), "drop", city)),
             ("geom", py(os.path.join(HERE, "realnet.py"), "geom", city)),
             ("corridors", py(os.path.join(HERE, "realnet.py"), "corridors", city)),
             ("realsave", [str(exe), "--dir", OUT, "--city", city, "--out", OUT, "--shared", "--slow"] + flags),
             ("gamesave", py(os.path.join(HERE, "realnet.py"), "gamesave", city))]
    if entry(city).get("country"):
        steps += [("fleet", None), *steps[-2:]]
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
                if name == "fleet":
                    import realcountry
                    if not realcountry.fit_fleet(city, OUT):
                        break
                    continue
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


def refuses_detour(r):
    return any(h["save_m"] - h["model_m"] > REFUSE_M for h in r.get("detours") or [])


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
    odd = []
    p = os.path.join(OUT, f"osm_{city}.json")
    if os.path.exists(p):
        osm = json.load(open(p, encoding="utf-8"))
        r["extract"] = osm["realauto"]
        r["side"] = side(city, osm)
        odd = r["side"].pop("odd")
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
            built = {l["route"] for l in net["lines"]}
            outvoted = set(re.findall(r"^(\S+) line \d+ .* runs opposite to its side$", last_realsave(city), re.M))
            r["odd"] = [{**o, "outvoted": o["route"] in outvoted} for o in odd if o["route"] in built]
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
        r.get("running", 0) >= PASS_RUNNING * r.get("lines_first", 1) and not refuses_detour(r)
    json.dump(r, open(os.path.join(OUT, f"auto_{city}.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return r


def side_note(odd):
    """The lines drawn on the other side than their kind's: those on the side drawn, then those that are not."""
    own, otherwise = [], []
    for o in odd:
        drawn, away = ("left", "right") if o["left"] else ("right", "left")
        samples = f"({o['samples'][0]} of {o['samples'][1]})" + (", outvoted on shared track" if o["outvoted"] else "")
        if o["follows"] != o["outvoted"]:
            own.append(f"{o['name']} {drawn} {samples}")
        else:
            otherwise.append(f"{o['name']} runs {away}, drawn {drawn} {samples}")
    return f"own side: {'; '.join(own) or 'none'}" + (f". Drawn otherwise: {'; '.join(otherwise)}" if otherwise else "")


def table(rows):
    """One row per city: stations, lines, lines running, share of station names in Latin letters,
    share of track km off the real-network graph, high-demand holds against the free run, the
    network's price, the save's size, build seconds; under it, its lines drawn on the other side than their kind's."""
    print(f"{'city':5} {'pass':5} {'stations':>8} {'lines':>5} {'run':>4} {'latin':>6} {'off':>6} {'held':>6} {'US$B':>6} {'KB':>5}  seconds / failed")
    for r in rows:
        s = r.get("side") or {}
        differs = s.get("measured") is not None and s["measured"] != s["left"]
        note = f"  keeps {'left' if s['left'] else 'right'}, tracks say {'left' if s['measured'] else 'right'}" if differs else ""
        if refuses_detour(r):
            note += "  detour"
        print(f"{r['city']:5} {str(r['pass']):5} {r.get('stations', '-'):>8} {r.get('lines', '-'):>5} {r.get('running', '-'):>4} "
              f"{r.get('latin_names', '-'):>6} {r.get('off_graph_km', '-'):>6} {r.get('held_high', '-'):>6} "
              f"{r.get('cost_busd', '-'):>6} {round((r.get('save_bytes') or 0) / 1e3):>5}  {sum((r['seconds'] or {}).values()):.0f} {r['failed'] or ''}{'lost ' + ', '.join(r['routes_lost']) if r.get('routes_lost') else ''}{note}")
        if r.get("odd"):
            print(f"      {side_note(r['odd'])}")


def cmd_build(ids, jobs):
    import simbin
    exe = os.environ.get("REALSAVE_EXE") or simbin.exe(ROOT, "realsave", features="demand,track-api")
    cmd_extract(ids)
    with ThreadPoolExecutor(jobs) as ex:
        rows = list(ex.map(lambda c: build_one(c, exe), ids))
    table(rows)


def shipped_dir():
    """The folder of shipped saves; REALNET_PACKS_REAL points the ship gate elsewhere (a test)."""
    return os.environ.get("REALNET_PACKS_REAL") or os.path.join(ROOT, "data", "packs", "real")


def built_save(city):
    return os.path.join(OUT, f"{city}_real.save")


OSM_ID = re.compile(r"[mr](-\d+|\d{5,})")  # a line can be called m1 or r4; negative ids are realextract's own masters


def unready(city):
    """Why the city's build in OUT may not ship at all, or None. `build` never made the hand-made seven a report, so
    theirs is read off the build's own files."""
    if entry(city):
        p = os.path.join(OUT, f"auto_{city}.json")
        if not os.path.exists(p):
            return "did not pass"
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        if not r.get("pass"):
            return "did not pass"
        ends = (".save", ".json")
    else:
        ends = (".save", ".json", "_track.json", "_corridors.json")
    for end in ends:
        p = os.path.join(OUT, f"{city}_real{end}")
        if not os.path.exists(p):
            return f"no {p}"
    with open(os.path.join(OUT, f"{city}_real.json"), encoding="utf-8") as f:
        lines = json.load(f)["lines"]
    for l in lines:
        if not l["name"] or OSM_ID.fullmatch(l["name"]):
            return f"line {l['route']} has no name a player can read"
    if not entry(city):
        with open(os.path.join(OUT, f"{city}_real_track.json"), encoding="utf-8") as f:
            track = json.load(f)
        stopped = len(lines) - len(track["lines"])
        if stopped:
            return f"{stopped} of {len(lines)} lines do not run"
        r = {"city": city, "detours": detours(city, track)}
    print_detours(r)
    return "a detour over 2 km" if refuses_detour(r) else None


def compared(ids, exe):
    """{city: its build in OUT against its shipped save (`realcompare.compare`)}, for the cities that have one."""
    import realcompare
    out = {}
    for k, city in enumerate(ids, 1):
        old = os.path.join(shipped_dir(), f"{city}.save")
        if not os.path.exists(old):
            print(f"{k} of {len(ids)} {city}: no shipped save to compare with", flush=True)
            continue
        out[city] = realcompare.compare_saves(exe, old, built_save(city))
        print(f"{k} of {len(ids)} {city} compared", flush=True)
    return out


def ship_args(a):
    """(what is named, {city: why its loss is accepted}, the realsave program or None) of `ship`'s and `compare`'s
    arguments."""
    named, accepted, exe = [], {}, os.environ.get("REALSAVE_EXE")
    rest = iter(a)
    for x in rest:
        if x == "--accept":
            city, _, why = next(rest, "").partition("=")
            if not why.strip():
                sys.exit(f'--accept needs a city and a reason: --accept {city or "<id>"}="why"')
            accepted[city] = why.strip()
        elif x == "--exe":
            exe = next(rest, None)
        elif x.startswith("--"):
            sys.exit(f"{x} is not an option of ship or compare")
        else:
            named.append(x)
    return named, accepted, exe and os.path.abspath(exe)


def shipped_ids(named):
    """The real networks named, else all of them."""
    import realnet
    unknown = [i for i in named if i not in realnet.SHIPPED]
    if unknown:
        sys.exit(f"not a shipped real network: {', '.join(unknown)}")
    return named or realnet.SHIPPED


def cmd_ship(a):
    import realcompare
    import realnet
    named, accepted, exe = ship_args(a)
    ids = shipped_ids(named)
    stray = [i for i in accepted if i not in ids]
    if stray:
        sys.exit(f"--accept names cities this run does not ship: {', '.join(stray)}")
    go = []
    for i in ids:
        why = unready(i)
        if why:
            print(f"{i}: not shipped ({why})")
        else:
            go.append(i)
    if go:
        if not exe:
            import simbin
            exe = simbin.exe(ROOT, "realsave", features="demand,track-api")
        results = compared(go, exe)
        realcompare.table(results, accepted)
        realnet.copy_shipped([i for i in go if i in accepted or not results.get(i, {}).get("stop")])
    write_app_list()


def cmd_compare(a):
    import realcompare
    named, accepted, exe = ship_args(a)
    if accepted:
        sys.exit("compare ships nothing, so it takes no --accept")
    if not exe:
        sys.exit("compare builds no program: name a built realsave with --exe <path> or REALSAVE_EXE")
    if named and all(x.endswith(".save") for x in named):
        if len(named) != 2:
            sys.exit("compare takes two saves: the old one, then the new one")
        old, new = named
        results = {os.path.basename(new).removesuffix(".save").removesuffix("_real"): realcompare.compare_saves(exe, old, new)}
    else:
        built = [i for i in shipped_ids(named) if named or os.path.exists(built_save(i))]
        results = compared(built, exe)
    realcompare.table(results, {})


def write_app_list():
    """Only offer networks with a shipped save. A region in two of them stops the write: a pick is a list of regions, so
    it could not say which network to open."""
    import realnet
    have = []
    for network in realnet.SHIPPED:
        if os.path.exists(os.path.join(ROOT, "data", "packs", "real", f"{network}.save")):
            row = entry(network)
            item = {"id": network, "start": row.get("start", network)}
            if row.get("country"):
                item.update(country=row["country"], regions=row["regions"])
            have.append(item)
    count = Counter(region for item in have for region in item.get("regions", [item["start"]]))
    if twice := sorted(region for region, n in count.items() if n > 1):
        sys.exit(f"in more than one shipped network: {', '.join(twice)} (`ship` in {LIST})")
    body = json.dumps(have) + "\n"
    if not os.path.exists(APP_LIST) or open(APP_LIST, encoding="utf-8").read() != body:
        open(APP_LIST + ".part", "w", encoding="utf-8").write(body)
        os.replace(APP_LIST + ".part", APP_LIST)
    print(f"{len(have)} real networks -> {APP_LIST}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # station names outside English; a redirected log is cp1252 on Windows
    a = sys.argv[1:]
    cmd = a[0] if a else "report"
    jobs = 2
    if "--jobs" in a:
        i = a.index("--jobs")
        jobs = int(a[i + 1])
        del a[i:i + 2]
    ids = a[1:] or [c["id"] for c in listed()]
    if cmd == "extract":
        cmd_extract(ids)
    elif cmd == "build":
        cmd_build(ids, jobs)
    elif cmd == "report":
        table([report(i) for i in ids if os.path.exists(os.path.join(OUT, f"auto_{i}.log"))])
    elif cmd == "drop":
        cmd_drop(ids[0])
    elif cmd == "keep":
        cmd_keep(a[1], a[2], a[3] if len(a) > 3 else None)
    elif cmd == "ship":
        cmd_ship(a[1:])
    elif cmd == "compare":
        cmd_compare(a[1:])
    else:
        sys.exit(__doc__)
