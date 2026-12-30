"""Check the registry rule and survey pairs with longtrip_fit.py --check.

Use the packed totals for near pairs and the directed rule at place centres for far pairs.
Survey pairs include the tourist tilt on the average day. National rates count resident legs without it.
"""
import argparse
import json
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from functools import cache, cached_property
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import holiday_places  # noqa: E402
import market_rows  # noqa: E402
import market_zones  # noqa: E402
import shared_lock  # noqa: E402
import survey_targets  # noqa: E402
import world_field as W  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "app/src/game/registry.json"
SIM = ROOT / "sim/src/demand"
BANDS = (("25-100", 25.0, 100.0), ("100-300", 100.0, 300.0), ("300+", 300.0, math.inf))
def rust_const(text, name):
    """A numeric `const NAME: T = value;` in Rust source."""
    m = re.search(rf"const {name}: \w+ = ([-\d._]+);", text)
    if not m:
        raise ValueError(f"no const {name} in the sim's source")
    return float(m.group(1).replace("_", ""))


def day_factors():
    """(the average day's longer trips per stored trip, the tilt per unit of the two ends' touristiness), from the
    sim's own tables (days.rs `day_rate` and `tour_tilt` for LONGER)."""
    purpose = (SIM / "purpose.rs").read_text(encoding="utf-8")
    row = re.search(r"pub const LONGER_ROW: Purpose = Purpose \{(.*?)\n\};", purpose, re.S)
    week = re.search(r"const WEEK: \[f32; 3\] = \[([^\]]*)\];", (SIM / "days.rs").read_text(encoding="utf-8"))
    if not row or not week:
        raise ValueError("the sim's LONGER_ROW or WEEK moved: read days.rs `day_rate` and `tour_tilt` again")
    pair = lambda k: [float(x) for x in re.search(rf"{k}: \[([\d.]+), ([\d.]+)\]", row.group(1)).groups()]
    r, t = pair("day_rate"), pair("day_tour")
    w = [float(a) / float(b) for a, b in (x.split("/") for x in week.group(1).split(","))]
    rate = rust_const(purpose, "LONGER_WEEK") / 7
    weekday = rate / (w[0] + w[1] * r[0] + w[2] * r[1])
    return rate, weekday * (w[1] * r[0] * t[0] + w[2] * r[1] * t[1]) / rate


@cache
def tour_constants():
    costs = (SIM / "intercity/costs.rs").read_text(encoding="utf-8")
    return tuple(rust_const(costs, k) for k in ("TOUR_FROM", "TOUR_TO", "TOUR_REACH"))


def candidates(s, to_xy, attractions):
    """Nearest eligible site per attraction in this pack. Another open pack can win it."""
    size = market_zones.SITE_M
    reach = int(tour_constants()[2])
    pad = (reach + 1) * size
    x, y = to_xy(attractions[:, 0], attractions[:, 1])
    near = (x >= s[:, 0].min() - pad) & (x <= s[:, 0].max() + pad) & (y >= s[:, 1].min() - pad) & (y <= s[:, 1].max() + pad)
    hits = {}
    if near.any():
        cells = np.floor(s[:, :2] / size).astype(int)
        for k in np.flatnonzero(near):
            cx, cy = math.floor(x[k] / size), math.floor(y[k] / size)
            q = np.flatnonzero((abs(cells[:, 0] - cx) <= reach) & (abs(cells[:, 1] - cy) <= reach))
            if len(q):
                d = ((s[q, 0] - x[k]) ** 2 + (s[q, 1] - y[k]) ** 2).astype(np.float32)
                best = d.argmin()
                hits[k] = (d[best], int(s[q[best], 4]), attractions[k, 2])
    return hits


@dataclass
class Zones:
    xyz: np.ndarray
    g: np.ndarray
    pop: np.ndarray
    a: np.ndarray
    ta: np.ndarray
    visits: np.ndarray
    hits: dict

    def tourism(self, exclude=()):
        visits = self.visits.copy()
        for k in exclude:
            _, zone, count = self.hits[k]
            visits[zone] -= count
        low, high, _ = tour_constants()
        ratio = visits / np.maximum(self.pop, 1) / low
        return np.minimum(np.log(np.maximum(ratio, 1)) / math.log(high / low), 1)

    def means(self, tour):
        weights = np.array([[self.g, self.pop], [self.a, self.ta]])
        total = weights.sum(axis=2)
        return np.divide(weights @ tour, total, out=np.zeros_like(total), where=total > 0)


def zone_sides(z, rule, attractions):
    """Zone centres and departure and arrival weights from intercity/build.rs."""
    s = np.array([r[:5] for r in z["sites"]], float)
    k, nz = s[:, 4].astype(int), len(z["zones"])
    people, jobs = s[:, 2], s[:, 3]
    inc = min(z["inc"], 1.0) ** rule["eps"]
    draw = people + 2 * jobs
    w = people + draw
    mid = [np.bincount(k, w * s[:, c], nz) / np.maximum(np.bincount(k, w, nz), 1e-12) for c in (0, 1)]
    to_xy, to_ll = market_zones.equirect(z["frame"]["lon"], z["frame"]["lat"])
    pop = np.bincount(k, people, nz)
    ng = np.array(z["zone_nh"], float)
    g = np.divide(pop * rule["R"] * inc, ng, out=np.zeros(nz), where=ng > 0)
    draw *= people.sum() / draw.sum() * inc if draw.sum() > 0 else 0.0
    u = np.maximum(z.get("cell_pop", 0.0), 1) / rule["u_ref_people"]
    a = np.bincount(k, draw, nz)
    ta = np.bincount(k, draw * np.maximum(u, 1e-12) ** rule["TH"], nz)
    visits = np.zeros(nz)
    for zone, far, nearby, annual in z["hol"]:
        a[zone] += nearby * inc
        ta[zone] += far * inc
        visits[zone] += annual
    hits = candidates(s, to_xy, attractions)
    for _, zone, count in hits.values():
        visits[zone] += count
    return Zones(W._unit(*to_ll(*mid)), g, pop, a, ta, visits, hits)


NEAR_BLOCK = 4_000_000


def near_blocks(here, there, rule, factors):
    """Unscaled directions, selected by their mean at the actual or trial factors."""
    xyz, g, draw = here
    to_xyz, to_g, to_draw = there
    step = max(1, NEAR_BLOCK // len(to_g))
    for lo in range(0, len(g), step):
        at = slice(lo, lo + step)
        d = 2 * W.R_KM * np.arcsin(np.sqrt(np.clip((1 - xyz[at] @ to_xyz.T) / 2, 0, 1)))
        curve = market_zones.ground(d, rule) * (1.0 - market_zones.handover(d, rule))
        out, back = g[at, None] * curve * to_draw, draw[at, None] * curve * to_g
        if factors is not None:
            made = (out * factors[0] + back * factors[1]) / 2 >= rule["min_trips"]
            out, back = out * made, back * made
        yield at, out, back


class Market:
    """The market rows' trips as compared with real: domestic long trips without their multiplier."""

    def __init__(self, rows=None, rule=None, field=None):
        self.rows = market_rows.load(ROOT) if rows is None else rows
        self.rule = json.loads(REG.read_text(encoding="utf-8"))["market"]["rule"] if rule is None else rule
        self._field = field
        self.ids = list(self.rows)
        self.at = {z: k for k, z in enumerate(self.ids)}
        r = [self.rows[z] for z in self.ids]
        col = lambda k, default=0.0: np.array([float(x.get(k, default)) for x in r])
        self.th = col("th", 1.0)
        self.share = survey_targets.domestic_share()
        self.lon, self.lat, self.fh = col("lon"), col("lat"), col("fh") * self.share
        self.g, self.a, self.ta, self.inc, self.pop = (col(k) for k in ("g", "a", "ta", "inc", "pop"))
        self.codes = sorted({x["country"] for x in r})
        self.c = np.array([self.codes.index(x["country"]) for x in r])
        self.of_place = {int(x["place"]): k for k, x in enumerate(r)}
        home = {int(x["place"]): x["country"] for x in r}
        self.near = [{int(p): float(v) * (self.share if home.get(int(p)) == x["country"] else 1.0)
                      for p, v in x.get("near", [])} for x in r]
        self.day, self.tilt = day_factors()
        self._zones = {}
        self._means = np.empty((len(r), 2, 2))
        self._owners = defaultdict(list)
        self._overlap = defaultdict(set)
        self.fx, self.tx, self.near_open = (col(k) for k in ("fx", "tx", "near_open"))
        table = self.rule["border_table"]
        order = {c: i for i, c in enumerate(sorted(table))}
        self.numbers = np.zeros((len(self.codes), len(self.codes)))
        present = [i for i, c in enumerate(self.codes) if c in table]
        columns = [order[self.codes[i]] for i in present]
        for i in present:
            self.numbers[i, present] = np.fromstring(table[self.codes[i]], sep=" ")[columns]

    def field(self):
        if self._field is None:
            reg = json.loads(REG.read_text(encoding="utf-8"))
            self._field = market_zones.Field().with_holidays(holiday_places.load(reg, self.rows))
        return self._field

    def km(self, i, js):
        return W.km(self.lon[i], self.lat[i], self.lon[js], self.lat[js])

    def directed(self, i, js, d, number=None):
        """Ground and far trips a weekday from i to js."""
        R = self.rule
        ci, cj = self.c[i], self.c[js]
        n = self.numbers[ci, cj] if number is None else number
        bg = np.where(ci == cj, R["domestic"] * self.share, n * R["near_abroad"] * self.near_open[i])
        bt = np.where(ci == cj, self.fh[i] * self.th[js], n * self.fx[i] * self.tx[js])
        ground = market_zones.ground(d, R) * (1 - market_zones.handover(d, R))
        tail = np.where(d >= R["near_km"], market_zones.far_curve(d, R), 0.0)
        return bg * self.g[i] * ground * self.a[js], bt * self.pop[i] * tail * self.ta[js]

    @cached_property
    def attractions(self):
        rows = json.loads((ROOT / "app/src/game/attractions.json").read_text(encoding="utf-8"))["rows"]
        return np.array([r[2:5] for r in rows if r[4] > 0 and math.isfinite(r[4])], float).reshape(-1, 3)

    def zones(self, i):
        if i not in self._zones:
            pack = shared_lock.read_json(market_zones.PACKS / f"{self.ids[i]}.market.json")
            z = self._zones[i] = zone_sides(pack, self.rule, self.attractions)
            self._means[i] = z.means(z.tourism())
            for k in z.hits:
                for j in self._owners[k]:
                    self._overlap[i].add(j)
                    self._overlap[j].add(i)
                self._owners[k].append(i)
        return self._zones[i]

    def pair_tours(self, i, j):
        a, b = self.zones(i), self.zones(j)
        shared = a.hits.keys() & b.hits.keys()
        # Resolve ties in pack order even when the caller reverses the trip.
        lost = {k for k in shared if (a.hits[k][0], i) > (b.hits[k][0], j)}
        return a.tourism(lost), b.tourism(shared - lost)

    def far_factors(self, i, js):
        """Both directions, ground and faraway. Only shared attractions change a pack's means."""
        out = self._means[i, 0] + self._means[js, 1]
        back = self._means[i, 1] + self._means[js, 0]
        for j in self._overlap[i]:
            at = js == j
            if at.any():
                ti, tj = self.pair_tours(i, j)
                a, b = self.zones(i).means(ti), self.zones(j).means(tj)
                out[at], back[at] = a[0] + b[1], b[0] + a[1]
        return self.day * (1 + self.tilt * np.array([out.T, back.T]))

    def near_average(self, i, j, numbers=None):
        a, b = self.zones(i), self.zones(j)
        ti, tj = self.pair_tours(i, j)
        ci, cj = self.c[i], self.c[j]
        if ci == cj:
            factors = (self.rule["domestic"],) * 2
        else:
            ab, ba = numbers if numbers is not None else (self.numbers[ci, cj], self.numbers[cj, ci])
            factors = self.rule["near_abroad"] * np.array([ab * self.near_open[i], ba * self.near_open[j]])
        total = weighted = 0.0
        for at, out, back in near_blocks((a.xyz, a.g, a.a), (b.xyz, b.g, b.a), self.rule, factors):
            trips = out * factors[0] + back * factors[1]
            total += trips.sum()
            weighted += (trips * (ti[at, None] + tj)).sum()
        if numbers is not None:
            return self.day * (total + self.tilt * weighted)
        # The pack owns the weekday total (including the comparison's domestic adjustment).
        return self.both_ways(i, j)[0][0] * self.day * (1 + self.tilt * (weighted / total if total else 0))

    def average_legs(self, i, js, km, legs):
        """Directed contributions to both-way comparisons. Resident legs stay untilted."""
        if len(self._zones) < len(self.ids):
            for k in range(len(self.ids)):
                self.zones(k)
        parts = legs * self.far_factors(i, js)[0]
        # The packed near total includes trips with no resident assignment.
        for k in np.flatnonzero(km < self.rule["near_km"]):
            parts[0, k] = self.near_average(i, js[k]) / 2
        return parts

    def both_ways(self, i, j):
        """Places i and j's (ground, far) trips a weekday, both ways together, and the km between their centres."""
        d = self.km(i, np.array([j]))
        if d[0] >= self.rule["near_km"]:
            trips = np.add(self.directed(i, np.array([j]), d), self.directed(j, np.array([i]), d))
            return trips[:, 0], float(d[0])
        v = self.near[i].get(int(self.rows[self.ids[j]]["place"]))
        if v is None:
            v = self.near[j].get(int(self.rows[self.ids[i]]["place"]), 0.0)
        return np.array([2 * v, 0.0]), float(d[0])

    def average_pair(self, i, j, numbers=None):
        js = np.array([j])
        d = self.km(i, js)
        if d[0] < self.rule["near_km"]:
            return np.array([self.near_average(i, j, numbers), 0.0]), float(d[0])
        self.zones(i)
        self.zones(j)
        ab, ba = numbers if numbers is not None else (None, None)
        trips = np.array([self.directed(i, js, d, ab), self.directed(j, np.array([i]), d, ba)])
        return (trips * self.far_factors(i, js)).sum(axis=0)[:, 0], float(d[0])

    def parts(self, row):
        """A pair row's (ground, far) figures on the average day, both ways, and its least centre distance."""
        tot, kms = np.zeros(2), []
        for x in row["places"][0]:
            for y in row["places"][1]:
                i, j = self.at[x], self.at[y]
                v, d = self.average_pair(i, j)
                tot += v
                kms.append(d)
        return float(tot[0]), float(tot[1]), min(kms)

    def pair(self, row):
        """A pair row's figure on the average day, both ways, and its least centre distance."""
        g, t, d = self.parts(row)
        return g + t, d

    def legs(self, i):
        """Partners, centre km, domestic mask, (ground, far) weekday resident legs, and unassigned trips each way.
        Where the centres give zero, both_ways still has the packed near trips but rates cannot assign residents."""
        every = np.arange(len(self.ids))
        d = self.km(i, every)
        far = (d >= self.rule["near_km"]) & (every != i)
        js = every[far]
        legs, dist = [np.array(self.directed(i, js, d[far]))], [d[far]]
        near = [(self.of_place[p], v) for p, v in self.near[i].items() if self.of_place.get(p, i) != i]
        unassigned = np.zeros(len(js) + len(near))
        if near:
            nj = np.array([j for j, _ in near])
            v = np.array([v for _, v in near])
            dn = d[nj]
            now = np.array(self.directed(i, nj, dn))
            was = whole(now) + np.array([whole(self.directed(j, np.array([i]), dn[k:k + 1]))[0]
                                         for k, j in enumerate(nj)])
            legs.append(np.where(was > 0, 2 * v * now / np.where(was > 0, was, 1), 0.0))
            unassigned[len(js):] = np.where(was > 0, 0.0, v)
            dist.append(dn)
            js = np.concatenate([js, nj])
        legs, dist = np.concatenate(legs, axis=1), np.concatenate(dist)
        dom = self.c[js] == self.c[i]
        return js, dist, dom, legs, unassigned

    def rates(self, countries=None):
        """{country: {"pop", each of BANDS (domestic), "abroad", "km", "km_300", "parts": the same as [ground, far]}}:
        residents' one-way legs (and km) to market places a resident on the average day, without the touristy tilt;
        of `countries` only, if given."""
        every = np.arange(len(self.ids))
        mine = every if countries is None else every[np.isin(np.array(self.codes)[self.c], list(countries))]
        keys = [b[0] for b in BANDS] + ["abroad"]
        out = {c: {"pop": 0.0, "km": 0.0, "km_300": 0.0, "parts": {k: np.zeros(2) for k in keys}}
               for c in self.codes if countries is None or c in countries}
        for i in mine:
            o = out[self.codes[self.c[i]]]
            o["pop"] += self.pop[i]
            _, dist, dom, legs, _ = self.legs(i)
            for name, lo, hi in BANDS:
                o["parts"][name] += legs[:, dom & (dist >= lo) & (dist < hi)].sum(axis=1)
            o["parts"]["abroad"] += legs[:, ~dom].sum(axis=1)
            tot_legs = legs[0] + legs[1]
            o["km"] += float((tot_legs[dom & (dist >= 25.0)] * dist[dom & (dist >= 25.0)]).sum())
            o["km_300"] += float((tot_legs[dom & (dist >= 300.0)] * dist[dom & (dist >= 300.0)]).sum())
        for o in out.values():
            scale = self.day / o["pop"] if o["pop"] > 0 else 0.0
            for k in keys:
                o["parts"][k] = [float(x) * scale for x in o["parts"][k]]
                o[k] = sum(o["parts"][k])
            o["km"] *= scale
            o["km_300"] *= scale
        return out


def whole(parts):
    return parts[0] + parts[1]


def check(m, log=print):
    files = market_zones.registry_rule()
    drift = sorted(k for k in files.keys() | m.rule.keys() if files.get(k) != m.rule.get(k))
    ok = not drift
    if drift:
        log(f"FAIL: the registry's rule is not the config files' in {', '.join(drift)}")
    every = survey_targets.pairs("domestic") + survey_targets.pairs("international")
    for r in every:
        b, d = m.pair(r)
        good = b > 0
        ok = ok and good
        log(f"{r['id']:<36} {d:6.0f} km  average day {b:9,.0f}{'' if good else '  FAIL'}")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", required=True)
    ap.parse_args(argv)
    return 0 if check(Market()) else 1


if __name__ == "__main__":
    sys.exit(main())
