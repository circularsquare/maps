"""Check the registry rule and survey pairs with longtrip_fit.py --check.

Use the packed totals for near pairs and the directed rule at place centres for far pairs.
Survey pairs include the tourist tilt on the average day. National rates count resident legs without it.
"""
import argparse
import json
import math
import re
import sys
from functools import cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import holiday_places  # noqa: E402
import market_rows  # noqa: E402
import market_zones  # noqa: E402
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
    """(the average day's longer trips per weekday's, the tilt per unit of the two ends' touristiness), from the
    sim's own tables (days.rs `day_rate` and `tour_tilt` for LONGER)."""
    purpose = (SIM / "purpose.rs").read_text(encoding="utf-8")
    row = re.search(r"pub const LONGER_ROW: Purpose = Purpose \{(.*?)\n\};", purpose, re.S)
    week = re.search(r"const WEEK: \[f32; 3\] = \[([^\]]*)\];", (SIM / "days.rs").read_text(encoding="utf-8"))
    if not row or not week:
        raise ValueError("the sim's LONGER_ROW or WEEK moved: read days.rs `day_rate` and `tour_tilt` again")
    pair = lambda k: [float(x) for x in re.search(rf"{k}: \[([\d.]+), ([\d.]+)\]", row.group(1)).groups()]
    r, t = pair("day_rate"), pair("day_tour")
    w = [float(a) / float(b) for a, b in (x.split("/") for x in week.group(1).split(","))]
    rate = w[0] + w[1] * r[0] + w[2] * r[1]
    return rate, (w[1] * r[0] * t[0] + w[2] * r[1] * t[1]) / rate


@cache
def tour_constants():
    costs = (SIM / "intercity/costs.rs").read_text(encoding="utf-8")
    return tuple(rust_const(costs, k) for k in ("TOUR_FROM", "TOUR_TO", "TOUR_REACH"))


def place_tour(zid, attractions):
    """How touristy (0-1) a place is, as intercity/market.rs `set_tourism` and costs.rs `touristy` work it out,
    for the place alone (an attraction near two places counts for both): the visits of each attraction with one of
    its sites within TOUR_REACH 600 m squares, plus its zones' annual visits from `hol`, against its people."""
    import shared_lock
    t_from, t_to, reach = tour_constants()
    site_m = 600.0
    z = shared_lock.read_json(ROOT / f"data/packs/{zid}.market.json")
    f = z["frame"]
    x = W.R_KM * 1000 * np.radians(attractions[:, 0] - f["lon"]) * math.cos(math.radians(f["lat"]))
    y = W.R_KM * 1000 * np.radians(attractions[:, 1] - f["lat"])
    s = np.array([r[:3] for r in z["sites"]], float)
    keys = {(math.floor(a / site_m), math.floor(b / site_m)) for a, b in s[:, :2]}
    r = int(reach)
    # Only attractions inside the expanded site bounds can reach a square in this pack.
    pad = (r + 1) * site_m
    near = (x >= s[:, 0].min() - pad) & (x <= s[:, 0].max() + pad) & (y >= s[:, 1].min() - pad) & (y <= s[:, 1].max() + pad)
    hit = [any((math.floor(a / site_m) + dx, math.floor(b / site_m) + dy) in keys
               for dx in range(-r, r + 1) for dy in range(-r, r + 1)) for a, b in zip(x[near], y[near])]
    visits = float(attractions[near, 2][np.array(hit, bool)].clip(min=0).sum())
    visits += sum(annual for _, _, _, annual in z["hol"])
    if visits <= 0:
        return 0.0
    return min(1.0, max(0.0, math.log(visits / max(s[:, 2].sum(), 1.0) / t_from) / math.log(t_to / t_from)))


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
        self._tours, self._att = {}, None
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

    def directed(self, i, js, d):
        """Ground and far trips a weekday from i to js."""
        R = self.rule
        ci, cj = self.c[i], self.c[js]
        n = self.numbers[ci, cj]
        bg = np.where(ci == cj, R["domestic"] * self.share, n * R["near_abroad"] * self.near_open[i])
        bt = np.where(ci == cj, self.fh[i] * self.th[js], n * self.fx[i] * self.tx[js])
        ground = market_zones.ground(d, R) * (1 - market_zones.handover(d, R))
        tail = np.where(d >= R["near_km"], market_zones.far_curve(d, R), 0.0)
        return bg * self.g[i] * ground * self.a[js], bt * self.pop[i] * tail * self.ta[js]

    def tour(self, k):
        if k not in self._tours:
            if self._att is None:
                rows = json.loads((ROOT / "app/src/game/attractions.json").read_text(encoding="utf-8"))["rows"]
                self._att = np.array([[r[2], r[3], r[4]] for r in rows], float)
            self._tours[k] = place_tour(self.ids[k], self._att)
        return self._tours[k]

    def average_day(self, a, b):
        """Weekday to average-day factor given the touristiness at each end."""
        return self.day * (1 + self.tilt * (a + b))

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

    def average_pair(self, i, j):
        v, d = self.both_ways(i, j)
        return v * self.average_day(self.tour(i), self.tour(j)), d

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
