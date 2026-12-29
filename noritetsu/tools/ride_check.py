"""Before a data deploy: can the page still place every ride the live data allows, and how far
does each ride's km move?

    python tools/ride_check.py <cache folder>                  # live (data.anita.garden) vs dist
    python tools/ride_check.py <cache folder> --refresh        # download the live files again
    python tools/ride_check.py <cache folder> --new <ab dir>   # dist, with an ab.py trial's countries
    python tools/ride_check.py <cache folder> --only us,it --top 50

A ride is one line and two of its stations, so every pair of stations a live line joins is a ride
somebody may have saved. Each is moved and placed the way dist/index.html does it: line ids folded
(regions.json line_aliases, mergeRegion), a line's pieces in every country joined into one
(joinLine), the countries the ride needs loaded (rideRegions, with shared_lines), ids moved by
migrateRide (station alias where the id is not loaded, line alias where the line is not, pieces,
then the fold) until nothing moves, and lost as lostRides says: a station or the line missing, or
no path between the two stations. Not mimicked: straight-gap removal (GAP_DETOUR, needs the
geometry), and rides' cuts / via / drawn / around flags (km is the shortest path).

The live lines.json, stations.json and aliases.json per country and regions.json are downloaded
into <cache folder>/live once and read from there afterwards. Prints the lines with rides that can
no longer be placed (and why), then the lines whose rides' km moves by over 10% and over 1 km. A
ride that can't be placed is kept by the page (and by sync and export) and counts again once a
later build places it; this says which ones a deploy would put in "not in the current map data".
"""
import argparse
import gzip
import heapq
import json
import sys
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
LIVE_URL = "https://data.anita.garden/noritetsu"
FILES = ("lines.json", "stations.json", "aliases.json")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def ld(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def fetch(url, to):
    req = urllib.request.Request(url, headers={"Accept-Encoding": "gzip", "User-Agent": "noritetsu-ride-check"})
    with urllib.request.urlopen(req, timeout=180) as r:
        b = r.read()
    if b[:2] == b"\x1f\x8b":
        b = gzip.decompress(b)
    to.parent.mkdir(parents=True, exist_ok=True)
    tmp = to.with_suffix(".part")
    tmp.write_bytes(b)
    tmp.replace(to)


def download(live, refresh):
    reg = live / "regions.json"
    if refresh or not reg.exists():
        fetch(f"{LIVE_URL}/regions.json", reg)
    ccs = sorted(ld(reg).get("regions", {}))
    jobs = [(cc, f) for cc in ccs for f in FILES if refresh or not (live / cc / f).exists()]

    def one(job):
        cc, f = job
        try:
            fetch(f"{LIVE_URL}/data/{cc}/{f}", live / cc / f)
        except Exception as e:                     # aliases.json can be missing: fine
            return f"{cc}/{f}: {e}"
    with ThreadPoolExecutor(8) as ex:
        errs = [e for e in ex.map(one, jobs) if e]
    if jobs:
        print(f"downloaded {len(jobs) - len(errs)} live files into {live}"
              + (f"; {len(errs)} failed: {', '.join(errs[:5])}" if errs else ""))
    return ccs


class Side:
    """One build as the page merges it."""

    def __init__(self, dirs, regions, ccs):
        reg = ld(regions)
        self.fold = reg.get("line_aliases", {})
        self.shared = reg.get("shared_lines", {})
        self.lines = defaultdict(dict)            # folded id -> cc -> [line]
        self.st, self.sal, self.lal, self.pc, self.ls, self.names = {}, {}, {}, {}, {}, {}
        for cc in ccs:
            base = next((d for d in dirs if (d / cc / "lines.json").exists()), dirs[-1])
            l, s, a = (ld(base / cc / f) for f in FILES)
            self.st[cc] = s.get("stations", {})
            self.sal[cc] = a.get("stations", {}) or {}
            self.lal[cc] = {k: self.fo(v) for k, v in (a.get("lines", {}) or {}).items()}
            self.pc[cc] = a.get("pieces", {}) or {}
            self.ls[cc] = {self.fo(k): v for k, v in (a.get("line_stations", {}) or {}).items()}
            for line in l.get("lines", []):
                self.names.setdefault(line["id"], (line.get("name_en") or line.get("name") or "", line["km"]))
                self.lines[self.fo(line["id"])].setdefault(cc, []).append(line)
        self.gcache = {}

    def fo(self, i):
        return self.fold.get(i, i)

    def has_line(self, lid, L):
        return lid in self.lines and any(cc in L for cc in self.lines[lid])

    def has_station(self, i, L):
        return any(i in self.st.get(c, {}) for c in L)

    def name(self, i):
        for s in self.st.values():
            if i in s:
                return s[i].get("e") or s[i].get("n") or i
        return i

    def graph(self, lid, L):
        """The line joined from the loaded countries L, in load order: (adjacency, component)."""
        key = (lid, tuple(c for c in L if c in self.lines.get(lid, {})))
        if key not in self.gcache:
            seen, adj = set(), defaultdict(list)
            for cc in key[1]:
                for line in self.lines[lid][cc]:
                    for a, b, km, *_ in line["sections"]:
                        k = (a, b) if a < b else (b, a)
                        if k not in seen:
                            seen.add(k)
                            adj[a].append((b, km))
                            adj[b].append((a, km))
            comp = {}
            for x in adj:
                if x in comp:
                    continue
                stack, comp[x] = [x], x
                while stack:
                    u = stack.pop()
                    for v, _ in adj[u]:
                        if v not in comp:
                            comp[v] = x
                            stack.append(v)
            self.gcache[key] = (adj, comp)
        return self.gcache[key]


def dijkstra(adj, src):
    d, h = {src: 0.0}, [(0.0, src)]
    while h:
        du, u = heapq.heappop(h)
        if du > d[u]:
            continue
        for v, km in adj[u]:
            if du + km < d.get(v, 1e18):
                d[v] = du + km
                heapq.heappush(h, (du + km, v))
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cache", type=Path, help="folder for the downloaded live files")
    ap.add_argument("--refresh", action="store_true", help="download the live files again")
    ap.add_argument("--new", type=Path, help="a folder of built countries (ab.py's) used over dist/data")
    ap.add_argument("--only", help="check only lines in these countries (comma-separated)")
    ap.add_argument("--top", type=int, default=30, help="how many km-change lines to list")
    a = ap.parse_args()

    live = a.cache / "live"
    ccs = download(live, a.refresh)
    new_ccs = sorted(set(ccs) | set(ld(DIST / "regions.json").get("regions", {})))
    only = set(a.only.split(",")) if a.only else None
    print("reading live data")
    old = Side([live], live / "regions.json", ccs)
    print("reading new data" + (f" ({a.new} over dist/data)" if a.new else ""))
    new = Side(([a.new] if a.new else []) + [DIST / "data"], DIST / "regions.json", new_ccs)

    def regions_of(region, regions, lid):
        return list(dict.fromkeys([region] + regions + new.shared.get(new.fo(lid), [])))

    def migrate(line, frm, to, L, regs):
        """migrateRide, until nothing moves (the page runs it as each country arrives)."""
        for _ in range(6):
            before = (line, frm, to)
            for cc in regs:
                st, ln = new.sal.get(cc, {}), new.lal.get(cc, {})
                if not new.has_station(frm, L) and frm in st:
                    frm = st[frm]
                if not new.has_station(to, L) and to in st:
                    to = st[to]
                if not new.has_line(line, L) and line in ln:
                    line = ln[line]
                ls = new.ls.get(cc, {}).get(line)
                if ls and new.has_line(line, L):
                    adj_l = new.graph(line, L)[0]
                    if frm not in adj_l and frm in ls:
                        frm = ls[frm]
                    if to not in adj_l and to in ls:
                        to = ls[to]
                pc = new.pc.get(cc, {}).get(line)
                if pc and new.has_line(line, L):
                    def on(i):
                        if not new.has_line(i, L):
                            return False
                        adj = new.graph(i, L)[0]
                        return frm in adj and to in adj
                    if not on(line):
                        line = next((p for p in pc if on(p)), line)
            line = new.fold.get(line, line)
            regs = regions_of(regs[0], regs[1:], line)
            L = L + [c for c in regs if c not in L]
            if (line, frm, to) == before:
                break
        return line, frm, to, L

    lost = defaultdict(lambda: {"pairs": 0, "why": defaultdict(int), "st": defaultdict(int)})
    km = defaultdict(lambda: [0, 0.0, 0.0, 0, None])     # (cc, line) -> pairs, old km, new km, moving, worst
    total = moving = placed = 0
    for F, bycc in old.lines.items():
        regs = list(bycc)
        if only and not only & set(regs):
            continue
        oregs = list(dict.fromkeys(regs + old.shared.get(F, [])))
        # As the live page saved it: region the line's first country, regions when over a border.
        region = regs[0]
        ride_regs = regions_of(region, oregs[1:] if len(oregs) > 1 else [], F)
        adj, comp = old.graph(F, oregs)
        groups = defaultdict(list)
        for x in adj:
            groups[comp[x]].append(x)
        for g in groups.values():
            n = len(g)
            if n < 2:
                continue
            total += n * (n - 1) // 2
            smap, seen = {}, set()
            for x in g:                           # the pair-independent part: a ride x -> x
                nl0, nx, _, L0 = migrate(F, x, x, list(ride_regs), ride_regs)
                smap[x] = nx
                seen.add((nl0, tuple(L0)))
            nl0, L0 = sorted(seen)[0] if len(seen) == 1 else (None, None)
            per_pair = nl0 is None or any(new.pc.get(c, {}).get(nl0) or new.pc.get(c, {}).get(F) for c in L0)
            od, nd = {}, {}
            for i in range(n):
                for j in range(i + 1, n):
                    x, y = g[i], g[j]
                    if per_pair:
                        nl, nx, ny, L = migrate(F, x, y, list(ride_regs), ride_regs)
                    else:
                        nl, nx, ny, L = nl0, smap[x], smap[y], list(L0)
                    why = None
                    if not new.has_station(nx, L) or not new.has_station(ny, L):
                        why = "station gone"
                    elif not new.has_line(nl, L):
                        why = "line gone"
                    else:
                        nadj, ncomp = new.graph(nl, L)
                        if nx not in nadj or ny not in nadj:
                            why = "station not on line"
                        elif ncomp[nx] != ncomp[ny]:
                            why = "line split"
                    if why:
                        e = lost[(region, F)]
                        e["pairs"] += 1
                        e["why"][why] += 1
                        for s, ns in ((x, nx), (y, ny)):
                            if why != "line split" and (not new.has_station(ns, L)
                                                        or ns not in new.graph(nl, L)[0]):
                                e["st"][s] += 1
                        continue
                    placed += 1
                    if x not in od:
                        od[x] = dijkstra(adj, x)
                    k = (nl, tuple(L), nx)
                    if k not in nd:
                        nd[k] = dijkstra(new.graph(nl, L)[0], nx)
                    o, w = od[x][y], nd[k][ny]
                    r = km[(region, F)]
                    r[0] += 1
                    r[1] += o
                    r[2] += w
                    if abs(w - o) > 1 and abs(w - o) > 0.1 * o:
                        r[3] += 1
                        moving += 1
                        if r[4] is None or abs(w - o) > abs(r[4][1] - r[4][0]):
                            r[4] = (round(o, 2), round(w, 2))

    nlost = sum(v["pairs"] for v in lost.values())
    print(f"\n{total} station pairs joined on a live line; {nlost} can't be placed "
          f"({100 * nlost / max(total, 1):.3f}%) on {len(lost)} lines")
    for (cc, F), v in sorted(lost.items(), key=lambda kv: -kv[1]["pairs"]):
        name = old.names.get(F, ("", 0))[0]
        sts = ", ".join(old.name(s) for s, _ in sorted(v["st"].items(), key=lambda t: -t[1])[:4])
        print(f"  {cc} {F} {name}: {v['pairs']} pairs, {dict(v['why'])}" + (f"; off the line: {sts}" if sts else ""))
    print(f"\n{placed} placed pairs; {moving} ({100 * moving / max(placed, 1):.2f}%) move by over 10% and over 1 km;"
          f" {sum(1 for r in km.values() if r[3])} lines. Most such pairs first:")
    rows = sorted(((r[3], cc, F, r) for (cc, F), r in km.items() if r[3]), key=lambda t: -t[0])
    for nmov, cc, F, r in rows[:a.top]:
        name, lkm = old.names.get(F, ("", 0))
        print(f"  {cc} {F} {name} ({lkm:.2f} km): {nmov} of {r[0]} pairs, mean ride "
              f"{r[1] / r[0]:.2f} -> {r[2] / r[0]:.2f} km, worst {r[4][0]} -> {r[4][1]} km")


if __name__ == "__main__":
    main()
