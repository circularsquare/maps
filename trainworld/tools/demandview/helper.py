"""Average-day market figures for /twdemand/. One JSON request and reply per line."""
import json
import re
import sys
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS.parent / "pipeline"))
import longtrip_fit as fit  # noqa: E402
import survey_targets as surveys  # noqa: E402

# the distance bands of a place's trips, km; 20,040 km is the far side of the earth
BANDS = np.array([25, 30, 40, 50, 60, 80, 100, 120, 150, 200, 250, 300, 400, 500, 700, 1000, 1500, 2500, 5000, 20040.0])
# where trips abroad go, as survey_targets.json names it in `dest`
REGIONS = ["Canada, Mexico", "Europe", "Asia, Oceania", "elsewhere"]
VERDICTS = ("ok", "near", "past")
MAP_RULE = TOOLS.parent / "app/src/map/intercityView.ts"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def region_of(country):
    """Which of REGIONS a world field country is in."""
    s = country["subregion"]
    if country["iso2"] in ("CA", "MX"):
        return REGIONS[0]
    if "Europe" in s:
        return REGIONS[1]
    if s in ("Eastern Asia", "South-Eastern Asia", "Southern Asia", "Central Asia", "Australia and New Zealand",
             "Melanesia", "Micronesia", "Polynesia"):
        return REGIONS[2]
    return REGIONS[3]


def flights(m):
    data = read(fit.market_zones.flights())
    at = {}
    for port, (lon, lat, *_) in data["airports"].items():
        km = fit.W.km(lon, lat, m.lon, m.lat)
        i = km.argmin()
        if km[i] <= 75:
            at[port] = m.ids[i]
    traffic, pairs, totals = Counter(), Counter(), Counter()
    for a, b, annual, *_ in data["routes"]:
        daily = annual / 365 / 1.3
        for port in (a, b):
            traffic[port] += daily
            if port in at:
                totals[at[port]] += daily
        if a in at and b in at and at[a] != at[b]:
            pairs[tuple(sorted((at[a], at[b])))] += daily
    hubs = {at[p] for p, _ in traffic.most_common(50) if p in at}
    return totals, pairs, hubs


def verdict(bound, ratio):
    """How far the model is from one real figure: ok, near or past its limit (None with no ratio)."""
    if ratio is None:
        return None
    if bound == "floor":
        return "past" if ratio < 1 else "near" if ratio <= 1.25 else "ok"
    if bound == "ceiling":
        return "past" if ratio > 1 else "near" if ratio >= 0.8 else "ok"
    off = max(ratio, 1 / ratio) if ratio > 0 else float("inf")
    return "ok" if off <= 1.25 else "near" if off <= 2 else "past"


def visible(row):
    # A floor far below the model never constrains it.
    return row is not None and not (row["bound"] == "floor" and (row["ratio"] or 0) > 5)


def comparison(kind, real, model, bound, **fields):
    bound = "estimate" if bound == "within" else bound
    ratio = model / real if real and model is not None else None
    return dict(kind=kind, real=real, model=model, bound=bound, ratio=ratio, verdict=verdict(bound, ratio), **fields)


def survey(row, model, sources, **fields):
    keys = row["source"]
    names = [sources[k]["name"] for k in ([keys] if isinstance(keys, str) else keys)]
    return comparison("Survey", row["value"], model, row["bound"], id=row["id"], source=", ".join(names),
                      modes=row["modes"], purposes=row["purposes"], scope=row["scope"], **fields)


class Explorer:
    def __init__(self):
        reg = read(fit.REG)
        m = self.m = fit.Market(rule=reg["market"]["rule"])
        names = {c["id"]: c["name"] for c in reg["cities"]}
        self.places = [dict(id=z, name=names[z], country=m.codes[m.c[i]], lon=m.lon[i], lat=m.lat[i],
                            people=m.pop[i]) for i, z in enumerate(m.ids)]
        self.minimum = float(re.search(r"const MIN_PAIR_TRIPS = ([\d.]+)", MAP_RULE.read_text("utf8"))[1])
        self.ready = False

    def prepare(self):
        m = self.m
        data = surveys.load()
        rows = surveys.every_pair(data)
        totals, routes, hubs = flights(m)
        wanted = set(routes)
        for row in rows:
            wanted.update(tuple(sorted(pair)) for pair in product(*row["places"]))
        ends = defaultdict(list)
        for a, b in wanted:
            ends[m.at[a]].append(m.at[b])
            ends[m.at[b]].append(m.at[a])
        targets = defaultdict(list)
        for r in data["targets"]:
            targets[r["country"]].append(r)
        self.aggregate(ends, targets)
        self.pairs = []
        for r in rows:
            model = sum(self.kept[tuple(sorted(pair))].sum() for pair in product(*r["places"]))
            self.pairs.append(survey(r, model, data["sources"], places=r["places"]))
        for (a, b), real in routes.items():
            self.pairs.append(comparison("Flights", real, self.kept[a, b].sum(), "floor",
                                         places=[[a], [b]], hub=a in hubs or b in hubs))
        self.air = {z: comparison("Flights", v, self.map[z]["trips"], "floor", hub=z in hubs)
                    for z, v in totals.items()}
        self.by_place = defaultdict(list)
        for pair in self.pairs:
            for side in pair["places"]:
                for z in side:
                    self.by_place[z].append(pair)
        for z, place in self.map.items():
            rows = [*self.by_place.get(z, ()), self.air.get(z)]
            judged = (r["verdict"] for r in rows if visible(r) and r["verdict"])
            place["verdict"] = max(judged, key=VERDICTS.index, default=None)
        self.national = defaultdict(list)
        for r in data["targets"]:
            c = r["country"]
            model = self.bands[r["id"]].sum() / self.pop[c] if self.pop.get(c) and not r.get("region") else None
            self.national[c].append(survey(r, model, data["sources"], band=r["band"],
                                          dest=r.get("dest"), region=r.get("region")))
        self.visits = self.gtmd()
        self.fit = sorted({r["country"] for r in read(TOOLS / "fitboard/fit.json")["records"] if r["state"] == "live"})
        self.ready = True

    def aggregate(self, ends, targets):
        m = self.m
        regions = {c["iso2"]: region_of(c) for c in m.field().wf.countries}
        region = np.array([regions.get(m.codes[c]) for c in m.c])
        n, nc = len(m.ids), len(m.codes)
        tour = np.array([m.tour(i) for i in range(n)])
        self.pop = dict(zip(m.codes, np.bincount(m.c, weights=m.pop)))
        self.hist = np.zeros((n, 2, len(BANDS)))
        self.dest = np.zeros((n, 2, nc))
        self.nearest = np.full((nc, nc), np.inf)
        self.bands = defaultdict(lambda: np.zeros(2))
        self.kept = defaultdict(lambda: np.zeros(2))
        for i, z in enumerate(m.ids):
            ci = m.c[i]
            # Zero-trip neighbours count for the 300 km test too.
            np.minimum.at(self.nearest[ci], m.c, m.km(i, np.arange(n)))
            js, km, domestic, parts, unassigned = self.m.legs(i)
            resident = parts * m.day
            for k in range(2):
                self.dest[i, k] = np.bincount(m.c[js], weights=resident[k], minlength=nc)
            for r in targets[m.codes[ci]]:
                lo, hi = r["band"]
                take = km >= lo
                if hi is not None:
                    take &= km < hi
                if r["scope"] != "both":
                    take &= domestic if r["scope"] == "domestic" else ~domestic
                if "dest" in r:
                    take &= region[js] == r["dest"]
                self.bands[r["id"]] += resident[:, take].sum(axis=1)

            # A packed near pair can have trips even when the centre rule assigns neither end any.
            parts[0] += unassigned
            parts *= m.average_day(tour[i], tour[js])
            bins = np.searchsorted(BANDS[:-1], km, side="right")
            for k in range(2):
                self.hist[i, k] += np.bincount(bins, weights=parts[k], minlength=len(BANDS))
                self.hist[js, k, bins] += parts[k]
            if i in ends:
                values = np.zeros((n, 2))
                values[js] = parts.T
                for j in ends[i]:
                    self.kept[tuple(sorted((z, m.ids[j])))] += values[j]
        self.map = {z: dict(trips=self.hist[i].sum())
                    for i, z in enumerate(m.ids)}

    def gtmd(self):
        data = read(TOOLS / "gtmdview/data.json")
        codes = data["iso2"]
        index = {c: i for i, c in enumerate(self.m.codes)}
        flows = np.zeros_like(self.nearest)
        np.add.at(flows, self.m.c, self.dest.sum(axis=1))
        visits = defaultdict(list)
        for origin, dests in data["flows"].items():
            c = codes.get(origin, origin)
            for dest, real in dests.items():
                d = codes.get(dest, dest)
                model = bound = None
                if c in index and d in index and self.pop[c]:
                    i, j = index[c], index[d]
                    model = flows[i, j] * 1e6 / self.pop[c]
                    bound = "ceiling" if self.nearest[i, j] < 300 else "estimate"
                visits[c].append(comparison("GTMD", real, model, bound, dest=d, name=data["names"][dest]))
            visits[c].sort(key=lambda r: -r["real"])
        return visits

    def city(self, z):
        i = self.m.at[z]
        observed = {other for r in self.by_place[z] for side in r["places"] if z not in side for other in side}
        pairs = []
        for j, other in enumerate(self.m.ids):
            if i == j:
                continue
            parts, km = self.m.average_pair(i, j)
            trips = parts.sum()
            if trips > 0 or other in observed:
                pairs.append([other, km, trips])
        pairs.sort(key=lambda p: -p[2])
        c = self.m.codes[self.m.c[i]]
        air = self.air.get(z)
        return dict(pairs=pairs, bins=self.hist[i].sum(axis=0).tolist(), edges=BANDS.tolist(),
                    comparisons=list(filter(visible, self.by_place[z])), flights=air if visible(air) else None,
                    national=list(filter(visible, self.national[c])), visits=list(filter(visible, self.visits[c])),
                    fit=c in self.fit)

    def ask(self, request):
        kind = request.get("ask") if isinstance(request, dict) else None
        if kind == "places":
            return dict(places=self.places, minimum=self.minimum, day=self.m.day, verdicts=VERDICTS)
        if kind not in ("city", "map", "real"):
            return {"error": "Unknown request"}
        if not self.ready:
            self.prepare()
        if kind == "map":
            return self.map
        if kind == "real":
            return dict(pairs=self.pairs, flights=self.air, national=self.national, visits=self.visits, fit=self.fit)
        z = request.get("id")
        if not isinstance(z, str) or z not in self.m.at:
            return {"error": "Unknown place"}
        return self.city(z)


def main():
    with redirect_stdout(sys.stderr):
        explorer = Explorer()
    for line in sys.stdin:
        try:
            request = json.loads(line)
        except ValueError:
            reply = {"error": "Invalid JSON"}
        else:
            with redirect_stdout(sys.stderr):
                reply = explorer.ask(request)
        print(json.dumps(reply, allow_nan=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
