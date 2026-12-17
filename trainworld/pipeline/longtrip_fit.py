"""T-6732: the long-trip level fit and scenario check.

    python pipeline/longtrip_fit.py --check                   master's values through the scenario path: every pair 1.000
    python pipeline/longtrip_fit.py --fit [--levels] [--out DIR]   each group's domestic levels (kR, kT), the US-Japan
                                                              blend, Europe's pair (France 300 km+ and the three pairs),
                                                              km and trips abroad: read-only

Master is market-rows.json and the registry's `market.rule`. A scenario changes KNOBS (`open_area_border`, `border`)
and may override countries' domestic levels (`levels`, applied in the pair factor to domestic trips only, leaving trips
abroad and other countries untouched). Its figures are master's times the scenario's own: each origin place keeps its
normalisers' ratio, master's over the scenario's, worked out at the place centre on the world field
(market_zones.Field). Far pairs (centres from `near_km`) follow the rule at the place centres, as intercity/market.rs
`place_eachway`; a near pair is its rows' near total times the ratio of its two directions at the centres. Trips are on
the average day: a weekday's times the sim's day rate for longer trips, and each pair row's times the touristy tilt of
its two places (`place_tour`). National rates are residents' one-way legs to market places a resident a day, banded by
centre distance, without the tilt and without trips to unzoned cells (trip_bands' `elsewhere`).
"""
import argparse
import json
import math
import re
import sys
import time
from functools import cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import borders  # noqa: E402
import market_rows  # noqa: E402
import market_zones  # noqa: E402
import survey_targets  # noqa: E402
import world_field as W  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "app/src/game/registry.json"
SIM = ROOT / "sim/src/demand"
BANDS = (("25-100", 25.0, 100.0), ("100-300", 100.0, 300.0), ("300+", 300.0, math.inf))
KNOBS = ("open_area_border", "border")
MIN_DAY, MIN_VOTES = 1000.0, 2
VOTE_KM = 100.0
LEVEL_BANDS = {
    "US": {"100-300": ("us-nhts-100-300", "us-nextgen-100-300"), "300+": ("us-nextgen-300-up", "us-nhts-300-up")},
    "JP": {"100-300": ("jp-ir-100-300",), "300+": ("jp-ir-300-up",)},
}
TRUST = {"US": "medium-high", "JP": "high on rail and air", "Europe": "low", "AU": "low-medium", "BR": "low: 2008",
         "VN": "low: 2008"}
SIDES = ("kR", "kT")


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
    its sites within TOUR_REACH 600 m squares, plus its zones' resort-town visits (`zone_tw` x 365 / `tw_beta`),
    against its people."""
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
    if z.get("tw_beta"):
        visits += sum(z.get("zone_tw", [])) * 365.0 / z["tw_beta"]
    if visits <= 0:
        return 0.0
    return min(1.0, max(0.0, math.log(visits / max(s[:, 2].sum(), 1.0) / t_from) / math.log(t_to / t_from)))


class Market:
    """Master's market rows and rule, and the scenarios' figures from them."""

    def __init__(self, rows=None, rule=None, field=None, borders_data=None):
        self.rows = market_rows.load(ROOT) if rows is None else rows
        self.rule = json.loads(REG.read_text(encoding="utf-8"))["market"]["rule"] if rule is None else rule
        self.bd = borders.load() if borders_data is None else borders_data
        self._field = field
        self.ids = list(self.rows)
        self.at = {z: k for k, z in enumerate(self.ids)}
        r = [self.rows[z] for z in self.ids]
        col = lambda k: np.array([float(x.get(k, 0.0)) for x in r])
        self.lon, self.lat = col("lon"), col("lat")
        self.g, self.t, self.a, self.ta, self.inc, self.px, self.pop = (col(k) for k in ("g", "t", "a", "ta", "inc", "px", "pop"))
        self.codes = sorted({x["country"] for x in r})
        self.c = np.array([self.codes.index(x["country"]) for x in r])
        self.of_place = {int(x["place"]): k for k, x in enumerate(r)}
        self.near = [{int(p): float(v) for p, v in x.get("near", [])} for x in r]
        self.day, self.tilt = day_factors()
        self._norm, self._tables, self._tours, self._att, self._last = {}, {}, {}, None, None

    def field(self):
        if self._field is None:
            self._field = market_zones.Field()
        return self._field

    # --- the rule at the place centres (intercity.rs `pair_trip_rule`, market.rs `directed_by`) ---

    def tables(self, R):
        """Per pair of the rows' countries: the border floor, closed or not; per country: resort off, domestic [kR, kT]."""
        key = json.dumps([R.get(k) for k in ("open_area", "open_area_border", "border_floors", "pull_off", "domestic", "domestic_by_country")], sort_keys=True)
        if key not in self._tables:
            cs = self.codes
            floor = np.array([[borders.long_pair_floor(R, a, b) for b in cs] for a in cs])
            closed = np.array([[a != b and borders.national(a, b, self.bd) == 0.0 for b in cs] for a in cs])
            off = np.array([c in R.get("pull_off", ()) for c in cs])
            default_dom = tuple(R.get("domestic", (1.0, 1.0)))
            by_c = R.get("domestic_by_country", {})
            dom = np.array([by_c.get(c, default_dom) for c in cs], float)
            self._tables[key] = (floor, closed, off, dom)
        return self._tables[key]

    def km(self, i, js):
        return W.km(self.lon[i], self.lat[i], self.lon[js], self.lat[js])

    def directed(self, R, i, js, d, g, t):
        """(Ground, far) trips a weekday from place i's residents to places js, `d` km away, i's row sums being `g`
        and `t`: the two parts R and Rt set, apart, so a level fit can weigh them (callers sum them)."""
        floor, closed, off, dom = self.tables(R)
        ci, cj = self.c[i], self.c[js]
        same = cj == ci
        general = R["border"] * self.inc[i] ** R["border_eps"]
        abroad = np.where(closed[ci, cj], 0.0, np.maximum(floor[ci, cj], general))
        bg = np.where(same, dom[ci, 0], abroad)
        bt = np.where(same, dom[ci, 1], abroad)
        rel = np.minimum(self.inc[js] / self.inc[i], 1) ** R["eps_t"] if self.inc[i] > 0 else 1.0
        gam = 0.0 if off[ci] else np.where(same, R.get("pull_gamma", 0.0), R.get("pull_gamma_x", 0.0))
        px = self.px[js]
        pull = np.where(px > 0, np.expm1(gam * px), 0.0)
        on = np.clip((d - R["onset_km"][0]) / (R["onset_km"][1] - R["onset_km"][0]), 0, 1)
        ton = market_zones.handover(d, R)
        ground = on * (1.0 if R["Rt"] == 0 else 1.0 - ton) / np.maximum(d, R["d0_km"]) ** R["A"]
        tail = 0.0 if R["Rt"] == 0 else ton / np.maximum(d, R["D1_km"]) ** R["G"]
        gr = bg * g * ground * self.a[js] if g > 0 else np.zeros_like(d)
        tl = bt * (1.0 + pull) * t * tail * self.ta[js] * rel if t > 0 else np.zeros_like(d)
        return gr, tl

    # --- scenarios ---

    def scenario(self, levels=None, **knobs):
        """Master (no knobs) or master with some of KNOBS changed. Knobs equal to master's still take the
        scenario path (the stop rule's check). `levels` {country: (kR, kT)} overrides those countries' domestic
        pair factors (ground and far) without touching trips abroad or normalisers."""
        unknown = set(knobs) - set(KNOBS)
        if unknown:
            raise ValueError(f"a scenario changes only {KNOBS}, not {sorted(unknown)}")
        R = {**self.rule, **knobs}
        if levels:
            by = dict(R.get("domestic_by_country", {}))
            by.update({c: list(v) for c, v in levels.items()})
            R = {**R, "domestic_by_country": by}
        return Scenario(self, R, master=not knobs)

    def normalisers(self, ks, R=None):
        """Each place's (ground, tail) normalisers at its centre: master's field (R None), else the field under R's
        knobs (`Field.with_rule`)."""
        key = None if R is None else json.dumps([R[k] for k in KNOBS], sort_keys=True)
        got = self._norm.setdefault(key, {})
        todo = [k for k in ks if k not in got]
        if todo:
            F = self.field()
            if R is not None:
                if self._last is None or self._last[0] != key:
                    self._last = (key, F.with_rule({**F.rule, "open_area_border": R["open_area_border"], "border": R["border"]}, F.pull))
                F = self._last[1]
            iso = {c["iso2"]: n for n, c in enumerate(F.wf.countries)}
            for k in todo:
                got[k] = F.normalisers(self.lon[k], self.lat[k], iso[self.codes[self.c[k]]], self.inc[k])
        return np.array([got[k] for k in ks], float).reshape(-1, 2)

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


def whole(parts):
    """A (ground, far) pair of figures summed."""
    return parts[0] + parts[1]


class Scenario:
    def __init__(self, m, R, master=False):
        self.m, self.R, self.master = m, R, master
        self._ratio = {}

    def ratios(self, ks):
        """Each place's (g, t) times master's normalisers over this scenario's (1 for master itself)."""
        new = [k for k in ks if k not in self._ratio]
        if new:
            if self.master:
                n = np.ones((len(new), 2))
            else:
                n0, n1 = self.m.normalisers(new), self.m.normalisers(new, self.R)
                n = np.where(n1 > 0, n0 / np.where(n1 > 0, n1, 1), 1.0)
            self._ratio.update(zip(new, map(tuple, n)))
        return np.array([self._ratio[k] for k in ks]).reshape(-1, 2)

    def gt(self, ks):
        ks = list(ks)
        r = self.ratios(ks)
        return self.m.g[ks] * r[:, 0], self.m.t[ks] * r[:, 1]

    def both_ways(self, i, j):
        """Places i and j's (ground, far) trips a weekday, both ways together, and the km between their centres."""
        m = self.m
        d = m.km(i, np.array([j]))
        g, t = self.gt([i, j])
        now = np.add(m.directed(self.R, i, np.array([j]), d, g[0], t[0]), m.directed(self.R, j, np.array([i]), d, g[1], t[1]))[:, 0]
        if d[0] >= m.rule["near_km"]:
            return now, float(d[0])
        v = m.near[i].get(int(m.rows[m.ids[j]]["place"]))
        if v is None:
            v = m.near[j].get(int(m.rows[m.ids[i]]["place"]), 0.0)
        was = whole(m.directed(m.rule, i, np.array([j]), d, m.g[i], m.t[i]))[0] + whole(m.directed(m.rule, j, np.array([i]), d, m.g[j], m.t[j]))[0]
        return (2 * v * now / was if was > 0 else np.array([2 * v, 0.0])), float(d[0])

    def average_pair(self, i, j):
        v, d = self.both_ways(i, j)
        return v * self.m.average_day(self.m.tour(i), self.m.tour(j)), d

    def parts(self, row):
        """A pair row's (ground, far) figures on the average day, both ways, and its least centre distance."""
        m, tot, kms = self.m, np.zeros(2), []
        for x in row["places"][0]:
            for y in row["places"][1]:
                i, j = m.at[x], m.at[y]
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
        m, R = self.m, self.R
        every = np.arange(len(m.ids))
        (g,), (t,) = self.gt([i])
        d = m.km(i, every)
        far = (d >= m.rule["near_km"]) & (every != i)
        js = every[far]
        legs, dist = [np.array(m.directed(R, i, js, d[far], g, t))], [d[far]]
        near = [(m.of_place[p], v) for p, v in m.near[i].items() if m.of_place.get(p, i) != i]
        unassigned = np.zeros(len(js) + len(near))
        if near:
            nj = np.array([j for j, _ in near])
            v = np.array([v for _, v in near])
            dn = d[nj]
            was = whole(m.directed(m.rule, i, nj, dn, m.g[i], m.t[i])) + np.array(
                [whole(m.directed(m.rule, j, np.array([i]), dn[k:k + 1], m.g[j], m.t[j]))[0] for k, j in enumerate(nj)])
            now = np.array(m.directed(R, i, nj, dn, g, t))
            legs.append(np.where(was > 0, 2 * v * now / np.where(was > 0, was, 1), 0.0))
            unassigned[len(js):] = np.where(was > 0, 0.0, v)
            dist.append(dn)
            js = np.concatenate([js, nj])
        legs, dist = np.concatenate(legs, axis=1), np.concatenate(dist)
        dom = m.c[js] == m.c[i]
        return js, dist, dom, legs, unassigned

    def rates(self, countries=None):
        """{country: {"pop", each of BANDS (domestic), "abroad", "km", "km_300", "parts": the same as [ground, far]}}:
        residents' one-way legs (and km) to market places a resident on the average day, without the touristy tilt or
        trips to unzoned cells; of `countries` only, if given."""
        m = self.m
        every = np.arange(len(m.ids))
        mine = every if countries is None else every[np.isin(np.array(m.codes)[m.c], list(countries))]
        keys = [b[0] for b in BANDS] + ["abroad"]
        out = {c: {"pop": 0.0, "km": 0.0, "km_300": 0.0, "parts": {k: np.zeros(2) for k in keys}}
               for c in m.codes if countries is None or c in countries}
        for i in mine:
            o = out[m.codes[m.c[i]]]
            o["pop"] += m.pop[i]
            _, dist, dom, legs, _ = self.legs(i)
            for name, lo, hi in BANDS:
                o["parts"][name] += legs[:, dom & (dist >= lo) & (dist < hi)].sum(axis=1)
            o["parts"]["abroad"] += legs[:, ~dom].sum(axis=1)
            tot_legs = legs[0] + legs[1]
            o["km"] += float((tot_legs[dom & (dist >= 25.0)] * dist[dom & (dist >= 25.0)]).sum())
            o["km_300"] += float((tot_legs[dom & (dist >= 300.0)] * dist[dom & (dist >= 300.0)]).sum())
        for o in out.values():
            scale = m.day / o["pop"] if o["pop"] > 0 else 0.0
            for k in keys:
                o["parts"][k] = [float(x) * scale for x in o["parts"][k]]
                o[k] = sum(o["parts"][k])
            o["km"] *= scale
            o["km_300"] *= scale
        return out


# --- the level fit (T-6732: per-country domestic [kR, kT], US-Japan blend, Europe on France 300+ and pairs) ---

def group_of(m, c):
    """The open area fits as one, Europe; every other country alone."""
    return "Europe" if c in m.rule["open_area"] else c


def members(m, group):
    return sorted(m.rule["open_area"]) if group == "Europe" else [group]


def domestic_by_group(m):
    """{group: its domestic pair rows}."""
    out = {}
    for r in survey_targets.pairs("domestic"):
        out.setdefault(group_of(m, r["countries"][0]), []).append(r)
    return out


def level_groups(m):
    """{group: its domestic pair rows}, for every group with domestic pair rows or national rows past VOTE_KM."""
    out = domestic_by_group(m)
    for r in survey_targets.load()["targets"]:
        if r["scope"] == "domestic" and not r.get("region") and r["band"][0] >= VOTE_KM:
            out.setdefault(group_of(m, r["country"]), [])
    return out


def national_rows(cs):
    """The countries' domestic national rows past VOTE_KM whose bands are runs of BANDS."""
    edges = {b[1] for b in BANDS} | {math.inf}
    top = lambda r: math.inf if r["band"][1] is None else r["band"][1]
    return [r for r in survey_targets.load()["targets"] if r["country"] in cs and r["scope"] == "domestic"
            and not r.get("region") and r["band"][0] >= VOTE_KM and r["band"][0] in edges and top(r) in edges]


def band_parts(rates, lo, hi):
    """(ground, far) a resident a day over the BANDS from lo to hi km."""
    hi = math.inf if hi is None else hi
    return np.sum([rates[n] for n, a, b in BANDS if a >= lo and b <= hi], axis=0)


def group_rates(scen, cs):
    """A group's {"pop", "km", "km_300", each of BANDS and "abroad": [ground, far] a resident a day}, people-weighted."""
    rs = scen.rates(cs)
    pop = sum(o["pop"] for o in rs.values())
    out = {"pop": pop,
           "km": sum(o["km"] * o["pop"] for o in rs.values()) / pop if pop > 0 else 0.0,
           "km_300": sum(o["km_300"] * o["pop"] for o in rs.values()) / pop if pop > 0 else 0.0}
    for k in [b[0] for b in BANDS] + ["abroad"]:
        out[k] = [sum(o["parts"][k][s] * o["pop"] for o in rs.values()) / pop if pop > 0 else 0.0 for s in (0, 1)]
    return out


def at(k, parts):
    """A figure at level k = (kR, kT) from its base (ground, far) parts."""
    return k[0] * parts[0] + k[1] * parts[1]


def spread(xs, k):
    """A side's band: its votes' quartiles (with fewer than four votes their least and most), widened to hold k."""
    lo, hi = np.quantile(xs, [0.25, 0.75]) if len(xs) >= 4 else (min(xs), max(xs))
    return [float(min(lo, k)), float(max(hi, k))]


def fit_level(m, group, rows, base, log=print):
    """One group's own domestic level [kR, kT] relative to `base`. A vote is an all-mode pair row of at least MIN_DAY
    a day whose centres are VOTE_KM or more apart. A LEVEL_BANDS group solves its two national band rows for (kR, kT).
    Otherwise, with MIN_VOTES votes mostly ground and MIN_VOTES mostly far, the two sets solve for (kR, kT); with
    MIN_VOTES votes not split so, one number for both sides; with fewer, floors only."""
    cs = members(m, group)
    parts, t0 = {}, time.monotonic()
    for n, r in enumerate(rows):
        parts[r["id"]] = base.parts(r)
        if n % 250 == 249:
            log(f"  {group}: {n + 1} of {len(rows)} pair rows ({time.monotonic() - t0:.0f}s)")
    log(f"  {group}: {len(rows)} pair rows worked out")
    live = group_rates(base, cs)
    votes = [r for r in rows if r["modes"] == "all" and r["value"] >= MIN_DAY and parts[r["id"]][2] >= VOTE_KM]
    G = lambda r: parts[r["id"]][0]
    T = lambda r: parts[r["id"]][1]
    want = lambda r: r["value"] / (G(r) + T(r))
    ground = [r for r in votes if G(r) >= T(r)]
    far = [r for r in votes if G(r) < T(r)]
    km = lambda r: parts[r["id"]][2]
    cards = survey_targets.load()["sources"]
    srcs = sorted({s for r in votes for s in r["source"]} | {r["source"] for r in national_rows(cs)})
    out = {"group": group, "countries": cs, "n_rows": len(rows), "live_rates": live,
           "classes": [sum(lo <= km(r) < hi for r in votes) for lo, hi in ((0, 300), (300, 700), (700, math.inf))],
           "sources": [f"{s} ({cards[s]['year']})" for s in srcs],
           "votes": [{"id": r["id"], "km": round(km(r)), "value": r["value"], "ground": G(r), "far": T(r)} for r in votes],
           "floors": [{"id": r["id"], "modes": r["modes"], "value": r["value"], "ground": G(r), "far": T(r)}
                      for r in rows if r["modes"] != "all"]}
    if group in LEVEL_BANDS:
        byid = {r["id"]: r for r in national_rows(cs)}
        a = np.array([band_parts(live, 100, 300), band_parts(live, 300, None)])
        sols = [np.linalg.solve(a, [byid[x]["value"], byid[y]["value"]])
                for x in LEVEL_BANDS[group]["100-300"] for y in LEVEL_BANDS[group]["300+"]]
        out.update(kind="bands", kR=float(sols[0][0]), kT=float(sols[0][1]),
                   band={s: [float(min(x[n] for x in sols)), float(max(x[n] for x in sols))] for n, s in enumerate(SIDES)})
    elif len(ground) >= MIN_VOTES and len(far) >= MIN_VOTES:
        sums = lambda vs: [sum(G(r) for r in vs), sum(T(r) for r in vs)]
        kR, kT = (float(x) for x in np.linalg.solve([sums(ground), sums(far)], [sum(r["value"] for r in vs) for vs in (ground, far)]))
        out.update(kind="pairs", kR=kR, kT=kT, band={"kR": spread([(r["value"] - kT * T(r)) / G(r) for r in ground], kR),
                                                     "kT": spread([(r["value"] - kR * G(r)) / T(r) for r in far], kT)})
    elif len(votes) >= MIN_VOTES:
        k = sum(r["value"] for r in votes) / sum(G(r) + T(r) for r in votes)
        b = spread([want(r) for r in votes], k)
        out.update(kind="one number", kR=k, kT=k, band={"kR": b, "kT": b})
    else:
        out.update(kind="floors")
    if votes:
        out["median_live"] = float(np.median([1 / want(r) for r in votes]))
    pop = live["pop"]
    out["coverage"] = []
    for r in national_rows(cs):
        lo, hi = r["band"][0], math.inf if r["band"][1] is None else r["band"][1]
        inside = [x for x in rows if x["modes"] == "all" and lo <= km(x) < hi]
        out["coverage"].append({"id": r["id"], "band": r["band"], "value": r["value"], "n": len(inside),
                                "game": [float(x) for x in band_parts(live, lo, r["band"][1])],
                                "pairs_count": sum(x["value"] for x in inside) / pop, "pairs_game": sum(G(x) + T(x) for x in inside) / pop})
    near_row = next((c for c in out["coverage"] if c["band"] == [100, 300]), None)
    far_row = next((c for c in out["coverage"] if c["band"] == [300, None]), None)
    if near_row and far_row:
        out["from_bands"] = [float(x) for x in np.linalg.solve([near_row["game"], far_row["game"]], [near_row["value"], far_row["value"]])]
    return out


def as_total(f):
    """A group's level as a total, ((kR, kT), (kR band, kT band))."""
    if "from_bands" not in f or f["kind"] == "bands":
        return (f["kR"], f["kT"]), (f["band"]["kR"], f["band"]["kT"])
    k = f["from_bands"]
    b = [f["band"][s] if "band" in f else [x, x] for s, x in zip(SIDES, k)]
    return tuple(k), tuple([min(x, lo), max(x, hi)] for x, (lo, hi) in zip(k, b))


def europe_pair(m, eur, base):
    """Europe's [kR, kT] fitted to France's domestic 300 km+ row (`fr-emp-dom-300-up`) and Europe's all-mode pairs summed."""
    fr_rows = [r for r in national_rows(["FR"]) if r["id"] == "fr-emp-dom-300-up"]
    if not fr_rows or not eur["votes"]:
        return None
    fr_rate = group_rates(base, ["FR"])["300+"]
    pair_g = sum(v["ground"] for v in eur["votes"])
    pair_t = sum(v["far"] for v in eur["votes"])
    pair_val = sum(v["value"] for v in eur["votes"])
    sol = np.linalg.solve([fr_rate, [pair_g, pair_t]], [fr_rows[0]["value"], pair_val])
    return [float(sol[0]), float(sol[1])]


def fit_levels(m, out=None, log=print):
    """Each group's own pair relative to unit domestic levels (1, 1), the US-Japan blend, Europe's pair (France
    300 km+ and the three pairs), and live figures (pairs, national rows, km and trips abroad).
    Read-only: writes no pipeline value."""
    unit_levels = {c: (1.0, 1.0) for c in m.codes}
    unit_base = m.scenario(levels=unit_levels)
    live_base = m.scenario()
    fits, skipped = [], {}
    by_group = level_groups(m)
    for group, rows in sorted(by_group.items(), key=lambda e: -len(e[1])):
        try:
            f = fit_level(m, group, rows, unit_base, log)
        except FileNotFoundError as e:
            skipped[group] = Path(e.filename).name
            log(f"  {group}: skipped, {skipped[group]} missing (its packs are being rebuilt)")
            continue
        f["live"] = group_rates(live_base, f["countries"])
        f["live_pairs"] = {r["id"]: live_base.pair(r)[0] for r in rows if r["id"] in {v["id"] for v in f["votes"]} | {x["id"] for x in f["floors"]}}
        fits.append(f)
        log(f"  {group}: {f['kind']}" + (f", own kR {f['kR']:.3f}, kT {f['kT']:.3f}" if f["kind"] != "floors" else ""))
    by_name = {f["group"]: f for f in fits}
    blend = None
    if "US" in by_name and "JP" in by_name:
        us, jp = as_total(by_name["US"])[0], as_total(by_name["JP"])[0]
        blend = [0.5 * (us[0] + jp[0]), 0.5 * (us[1] + jp[1])]
    eur_fit = europe_pair(m, by_name["Europe"], unit_base) if "Europe" in by_name else None
    # Country-level check rows (US, JP, FR, GB, BR) at live rule
    check_countries = {}
    for c in ("US", "JP", "FR", "GB", "BR"):
        if c in m.codes:
            check_countries[c] = group_rates(live_base, [c])
    doc = {"skipped": skipped, "blend": blend, "europe": eur_fit,
           "countries": check_countries}
    lines = level_table(m, fits, doc)
    print("\n".join(lines))
    if out:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (out / "fit.json").write_text(json.dumps({"groups": fits, **doc}, indent=1, default=float) + "\n", encoding="utf-8")
        print("wrote", out / "table.md", "and", out / "fit.json")
    return 0


def level_table(m, fits, doc):
    two = lambda k: f"{k[0]:.3f}, {k[1]:.3f}"
    lines = ["# T-6732 long-trip levels (read-only)", "",
             "Own [kR, kT] fitted against unit domestic levels (1, 1); live figures on the registry's rule.", "",
             "| Group | Kind | Own kR, kT | Live 100-300 | Live 300+ | Live km (300+) | Live abroad |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for f in fits:
        own = two(as_total(f)[0]) if f["kind"] != "floors" else ""
        lv = f["live"]
        lines.append(f"| {f['group']} | {f['kind']} | {own} | {whole(lv['100-300']):.5f} | {whole(lv['300+']):.5f} | "
                     f"{lv['km']:.1f} ({lv['km_300']:.1f}) | {whole(lv['abroad']):.5f} |")
    if doc["skipped"]:
        lines += ["", "Skipped (packs rebuilding): " + ", ".join(f"{g} ({x})" for g, x in doc["skipped"].items())]
    lines += ["", "## Summary pairs", ""]
    if doc["blend"]:
        lines.append(f"- US-Japan blend: {two(doc['blend'])}")
    if doc["europe"]:
        lines.append(f"- Europe (France 300 km+ and pairs): {two(doc['europe'])}")
    if doc["countries"]:
        lines += ["", "## Key countries (live rule, a resident a day)", "",
                  "| Country | 100-300 | 300+ | 100+ | km (300+) | Abroad |",
                  "|---|---:|---:|---:|---:|---:|"]
        for c, r in doc["countries"].items():
            r13, r3 = whole(r["100-300"]), whole(r["300+"])
            lines.append(f"| {c} | {r13:.5f} | {r3:.5f} | {r13 + r3:.5f} | {r['km']:.1f} ({r['km_300']:.1f}) | {whole(r['abroad']):.5f} |")
    lines += ["", "## Pair rows (live rule, average day both ways)", "",
              "| Group | Row | Modes | km | Count | Live | Live / count |",
              "|---|---|---|---:|---:|---:|---:|"]
    for f in fits:
        for e in f["votes"] + f["floors"]:
            lv = f["live_pairs"].get(e["id"], 0.0)
            modes = "all" if "modes" not in e else (e["modes"] if e["modes"] == "all" else "+".join(e["modes"]))
            lines.append(f"| {f['group']} | {e['id']} | {modes} | {e.get('km', 0):,} | {e['value']:,.0f} | {lv:,.0f} | {lv / e['value']:.2f} |")
    return lines


def check(m, log=print):
    """The stop rule: master's own values through the scenario path (normalisers worked out again with
    `Field.with_rule`) give 1.000 on every pair row; and the registry's rule matches the config files."""
    files = {**{k: v for k, v in market_zones.RULE.items() if k not in ("task", "date", "form", "notes", "domestic")},
             **market_zones.domestic_rule(market_zones.RULE), **market_zones.pull_rule()}
    drift = sorted(k for k, v in files.items() if m.rule.get(k) != v)
    ok = not drift
    if drift:
        log(f"FAIL: the registry's rule is not the config files' in {', '.join(drift)}")
    base, same = m.scenario(), m.scenario(**{k: m.rule[k] for k in KNOBS})
    every = survey_targets.pairs("domestic") + survey_targets.pairs("international")
    for r in every:
        b, d = base.pair(r)
        s, _ = same.pair(r)
        weekday = sum(whole(base.both_ways(m.at[x], m.at[y])[0]) for x in r["places"][0] for y in r["places"][1])
        good = b > 0 and abs(s / b - 1) < 5e-4
        ok = ok and good
        log(f"{r['id']:<36} {d:6.0f} km  weekday {weekday:9,.0f}  average day {b:9,.0f}  scenario {s:9,.0f}  "
            f"{s / b if b > 0 else float('nan'):.3f}{'' if good else '  FAIL'}")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    how = ap.add_mutually_exclusive_group(required=True)
    how.add_argument("--check", action="store_true")
    how.add_argument("--fit", action="store_true")
    ap.add_argument("--levels", action="store_true", help="with --fit: the level fit (kR, kT), read-only")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.levels and not a.fit:
        ap.error("--levels goes with --fit only")
    m = Market()
    if a.check:
        return 0 if check(m) else 1
    return fit_levels(m, a.out, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    sys.exit(main())
