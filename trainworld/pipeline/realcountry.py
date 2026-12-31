"""Country networks, including main-line services and register locals (docs/architecture.md)."""
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

from realconfig import LIST, MOSTLY, metres
from reallabels import pick_name
from realtracks import INFRA_ID, NORI_DIST, ROUTE_OF_TRACK, _m

REGISTER_STOP_M = 500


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
    total_fast = sum(fast.values())
    for key, group in groups.items():
        rid = group[0]["id"]
        t = group[0]["tags"]
        label = labels.get(key, t)
        ref = label["ref"] or label["name"]
        rate = {"hsr": True, "cars": 12} if rid in fast else {}
        if rid in fast and "high_speed" in stated_tph:
            unused.discard("high_speed")
            rate["tph"] = [target * fast[rid] / total_fast for target in stated_tph["high_speed"]]
        elif ref in stated_tph:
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


def whole_trains(wanted, trains, actual):
    """Recover hours per round trip from the first run, including waits and turnarounds."""
    return [max(int(i == 0), math.floor(t * n / h + 0.5) if h else 0)
            for i, (t, n, h) in enumerate(zip(wanted, trains, actual))]


def fit_fleet(city, out):
    """Give realsave whole trains directly so fleet cannot round a fraction up again."""
    import readsave
    path = Path(out, city + "_real.json")
    net = json.loads(path.read_bytes())
    track = json.loads(Path(out, city + "_real_track.json").read_bytes())
    if len(track["lines"]) != len(net["lines"]):
        return False
    saved = readsave.read(path.with_suffix(".save"))["lines"]
    tph = track["demand"]["tph"]
    for i, row in enumerate(track["lines"]):
        line = net["lines"][row["index"]]
        if line["kind"] == "commuter":
            line["trains"] = whole_trains(line["tph"], saved[i]["trains"], tph[3*i:3*i+3])
    path.write_text(json.dumps(net), encoding="utf-8")
    return True


def register_lines(cc, ways):
    def read(name):
        with open(os.path.join(NORI_DIST, cc, name + ".json"), encoding="utf-8") as f:
            return json.load(f)

    stations = read("stations")["stations"]
    index = read("ways")
    track = defaultdict(list)
    for wid, lines in index["ways"].items():
        if int(wid) in ways:
            for i in lines:
                track[index["lines"][i]].append(ways[int(wid)][0])
    for line in read("lines")["lines"]:
        if line["service"] or line.get("src") == "osm" or not line["sections"]:
            continue
        tags = track[line["id"]]
        if sum(t.get("highspeed") == "yes" or heritage(t) for t in tags) > MOSTLY * len(tags):
            continue
        yield line, {s: stations[s] for s in line["display"]}


def local_hops(adj, calls):
    """Count a skipped station in the denominator even on a branch or a ring."""
    # An unmapped stop need not break a local, but only a path on this register line can bridge it.
    calls = [s for s in calls if s is not None]
    hops = set()
    for a, b in zip(calls, calls[1:]):
        if a == b:
            continue
        prev = {a: None}
        queue = [a]
        for u in queue:
            if u == b:
                break
            for v in adj[u]:
                if v not in prev:
                    prev[v] = u
                    queue.append(v)
        if b in prev:
            while b != a:
                hops.add(frozenset((prev[b], b)))
                b = prev[b]
    span = set().union(*hops)
    return hops if len(span & set(calls)) >= 0.8 * len(span) else set()


def unserved_runs(adj, free):
    while free:
        degree = Counter(s for hop in free for s in hop)
        start = min((s for s in adj if degree[s]), key=degree.get)
        run = [start]
        for s in run:
            for t in adj[s]:
                hop = frozenset((s, t))
                if hop in free:
                    free.remove(hop)
                    run.append(t)
                    break
        yield run


def ordered_calls(adj, calls, members):
    """Follow a single register path in the direction most consistent with the relation."""
    if None in calls or len(set(calls)) < 2:
        return None
    paths = list(unserved_runs(adj, {frozenset((a, b)) for a in adj for b in adj[a]}))
    for path in paths:
        if path[0] == path[-1] or not set(calls).issubset(path):
            continue
        pos = {s: i for i, s in enumerate(path)}
        order = [pos[s] for s in calls]
        direction = sum((b > a) - (b < a) for i, a in enumerate(order) for b in order[i+1:])
        return [members[i] for i in sorted(range(len(order)), key=order.__getitem__, reverse=direction < 0)]


def drop_unordered(el, keys, shapeless, found, nodes, drop):
    """Omit an unorderable train only where other surviving services cover every call."""
    if not shapeless:
        return
    served = [ll for line in found if line["route"] == "train" for _, ll, _ in line["stop_nodes"]]
    for r in el:
        if r["type"] != "relation" or r["tags"]["type"] != "route" or r["tags"]["route"] != "train":
            continue
        if r["id"] not in shapeless and not high_speed_service(r["tags"]):
            served.extend(nodes[m["ref"]] for m in calls_of(r))
    removed = set()
    for r in el:
        if r["type"] != "relation" or r["id"] not in shapeless:
            continue
        points = [nodes[m["ref"]] for m in calls_of(r)]
        if all(any(metres(p, q) <= REGISTER_STOP_M for q in served) for p in points):
            removed.add(r["id"])
            del keys[r["id"]]
            drop("no stop order", r["tags"])
        else:
            served.extend(points)
    for r in el:
        if r["type"] == "relation" and r["tags"]["type"] == "route_master":
            r["members"] = [m for m in r["members"] if m["ref"] not in removed]
    el[:] = [r for r in el if r["type"] != "relation" or (r["id"] not in removed and r["members"])]


def calls_of(r):
    return [m for m in r["members"] if m["role"].startswith("stop")] or r["members"]


def register_shape(cc, line, run):
    """The register can bridge gaps in the graph, including Dawu to Fangye."""
    path = os.path.join(NORI_DIST, cc, "geom", line["id"] + ".json")
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        sections = json.load(f)
    shape = []
    for a, b in zip(run, run[1:]):
        points = sections.get(a + "|" + b) or sections.get(b + "|" + a, [])[::-1]
        if not points:
            return []
        shape.extend(points)
    return shape


def register_locals(cc, routes, nodes, ways, stops, shapeless=None):
    """Return uncovered register runs and the mapped relations that give local service."""
    served, local = set(), set()
    lines = []
    for line, stations in register_lines(cc, ways):
        mode = ROUTE_OF_TRACK[line["kind"]]
        xy = {s: (p["x"], p["y"]) for s, p in stations.items()}
        adj = {s: [] for s in xy}
        km = {}
        for a, b, length, *_ in line["sections"]:
            adj[a].append(b)
            adj[b].append(a)
            km[frozenset((a, b))] = length
        lines.append((line, stations, mode, xy, adj, km))

        def nearest(p):
            k = math.cos(math.radians(p[1]))
            s = min(xy, key=lambda s: _m(p, xy[s], k))
            return s if _m(p, xy[s], k) <= REGISTER_STOP_M else None

        for r in routes:
            if r["tags"]["route"] != mode:
                continue
            members = calls_of(r)
            calls = [nearest(nodes[m["ref"]]) for m in members]
            if shapeless and r["id"] in shapeless:
                ordered = ordered_calls(adj, calls, members)
                if not ordered:
                    continue
                r["members"] = ordered
                shapeless.remove(r["id"])
                calls = [nearest(nodes[m["ref"]]) for m in ordered]
            hops = local_hops(adj, calls)
            if hops:
                local.add(r["id"])
                served.update(hops)

    found = []
    for line, stations, mode, xy, adj, km in lines:
        for run in unserved_runs(adj, km.keys() - served):
            stop_nodes = []
            for s in run:
                rid = int(s[1:])
                tags = stops[rid][0] if rid in stops else {"name": stations[s]["e"]}
                stop_nodes.append((rid, xy[s], tags))
            names = [pick_name(tags, cc) for _, _, tags in stop_nodes]
            length = sum(km[frozenset(pair)] for pair in zip(run, run[1:]))
            found.append({"id": INFRA_ID + len(found), "source": "register", "line": line["id"],
                          "route": mode, "name": line["name_en"], "names": names, "stops": len(run),
                          "from": names[0], "to": names[-1], "km": length, "covered": 0,
                          "stop_nodes": stop_nodes, "shape": register_shape(cc, line, run)})
    return found, local
