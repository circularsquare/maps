"""T-5960: the long-trip fit. The pull's gamma (and its window's start) on the all-mode domestic pair rows of
countries with the pull, then the open area's border floor on its cross-border pair rows, every row a floor
(survey_targets.json `pairs`, read through survey_targets.pairs).

    python pipeline/longtrip_fit.py --check            master's values through the scenario path: every pair 1.000
    python pipeline/longtrip_fit.py --fit [--out DIR]  the fit and its before/after table (printed; --out also writes it)
    python pipeline/longtrip_fit.py --write            the fit, then its values into market_pull.json and longhaul.json
    python pipeline/longtrip_fit.py --fit --by-country [--out DIR]   each country's home gamma alone, Europe's open
                                                       area bundled (`fit_country`), and its table: read-only

Master is market-rows.json and the registry's `market.rule`. A scenario changes `pull_gamma`, `pull_phase_km` and
`open_area_border`. Its figures are master's times the scenario's own (T-809's method): each origin place keeps its
departures, so its row's g and t are times its normalisers' ratio, master's over the scenario's, worked out at the
place centre on the world field (market_zones.Field). Far pairs (centres from `near_km`) follow the rule at the place
centres, as intercity/market.rs `place_eachway`; a near pair is its rows' near total times the ratio of its two
directions at the centres. Trips are on the average day: a weekday's times the sim's day rate for longer trips, and
each pair row's times the touristy tilt of its two places (`place_tour`). National rates are residents' one-way legs
to market places a resident a day, banded by centre distance, without the tilt and without trips to unzoned cells
(trip_bands' `elsewhere`).

The fit (docs/regional.md 5.1 "The long-trip pull"):
- gamma: the least at which every anchor meets its floor, on the 300-700 km window. An anchor is an all-mode
  domestic pair row, both ends in a country with the pull, far enough into the window that the pull reaches it (its
  fade at least MIN_FADE); an all-mode row short of that is an unmet floor the fit reports. Only when the anchors
  would need more than GAMMA_CAP does the window's start move, by 10 km steps down to near_km; an anchor no start
  meets is reported unmet and the rest set gamma.
- open_area_border: the least at which at least SOFT_SHARE of the open area's cross-border pair rows meet their
  floors (a soft minimum, Anita 2026-12-12: a few rows are outliers); never under master's.
- one recheck: gamma again under the new floor. A gamma that moves is reported with both passes; no third pass.
The per-country fit (her 12-16, notes/T-5960-percountry-plan.md) sets one number per group instead, its home gamma
(pull_gamma x pull_country_gamma, or pull_off), from the median of its all-mode pairs; see `fit_country`.
"""
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import borders  # noqa: E402
import market_rows  # noqa: E402
import survey_targets  # noqa: E402
import world_field as W  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "app/src/game/registry.json"
SIM = ROOT / "sim/src/demand"
PULL_FILE = Path(__file__).with_name("market_pull.json")
LONGHAUL_FILE = Path(__file__).with_name("longhaul.json")
# the plan's ceiling on gamma before the window's start may move (notes/T-5960-plan.md "Simplest model")
GAMMA_CAP = 3.0
SOFT_SHARE = 0.75
# the least share of the pull at an anchor's distance (400 km on a 300-700 km window)
MIN_FADE = 0.25
BANDS = (("100-300", 100.0, 300.0), ("300+", 300.0, math.inf))
# the values a scenario changes, as the registry's rule names them; a country's home gamma is pull_gamma times its
# pull_country_gamma, unless pull_off holds it
KNOBS = ("pull_gamma", "pull_phase_km", "open_area_border", "pull_off", "pull_country_gamma")
# the per-country fit (notes/T-5960-percountry-plan.md): a pair votes with at least MIN_DAY trips a day; a group fits
# with at least MIN_VOTES votes, else its rows are floors; an end of BIG people or more makes a big-city pair
MIN_DAY, MIN_VOTES, BIG = 1000.0, 2, 5e6
GRID = tuple(np.round(np.arange(0.0, GAMMA_CAP + 1e-9, 0.25), 2))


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


def place_tour(zid, attractions):
    """How touristy (0-1) a place is, as intercity/market.rs `set_tourism` and costs.rs `touristy` work it out,
    for the place alone (an attraction near two places counts for both): the visits of each attraction with one of
    its sites within TOUR_REACH 600 m squares, plus its zones' resort-town visits (`zone_tw` x 365 / `tw_beta`),
    against its people."""
    import shared_lock
    costs = (SIM / "intercity/costs.rs").read_text(encoding="utf-8")
    t_from, t_to, reach = (rust_const(costs, k) for k in ("TOUR_FROM", "TOUR_TO", "TOUR_REACH"))
    site_m = 600.0  # market_zones.SITE_M, the sites' squares
    z = shared_lock.read_json(ROOT / f"data/packs/{zid}.market.json")
    f = z["frame"]
    x = W.R_KM * 1000 * np.radians(attractions[:, 0] - f["lon"]) * math.cos(math.radians(f["lat"]))
    y = W.R_KM * 1000 * np.radians(attractions[:, 1] - f["lat"])
    s = np.array([r[:3] for r in z["sites"]], float)
    keys = {(math.floor(a / site_m), math.floor(b / site_m)) for a, b in s[:, :2]}
    r = int(reach)
    hit = [any((math.floor(a / site_m) + dx, math.floor(b / site_m) + dy) in keys
               for dx in range(-r, r + 1) for dy in range(-r, r + 1)) for a, b in zip(x, y)]
    visits = float(attractions[np.array(hit, bool), 2].clip(min=0).sum())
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
            import market_zones
            self._field = market_zones.Field()
        return self._field

    # --- the rule at the place centres (intercity.rs `pair_trip_rule`, market.rs `directed_by`) ---

    def tables(self, R):
        """Per pair of the rows' countries: the border floor, closed or not; per country: pull off, its gamma's
        factor, its near gamma."""
        key = json.dumps([R[k] for k in ("open_area", "open_area_border", "border_floors", "pull_off", "pull_country_gamma", "pull_near_gamma")], sort_keys=True)
        if key not in self._tables:
            cs = self.codes
            floor = np.array([[borders.long_pair_floor(R, a, b) for b in cs] for a in cs])
            closed = np.array([[a != b and borders.national(a, b, self.bd) == 0.0 for b in cs] for a in cs])
            off = np.array([c in R["pull_off"] for c in cs])
            cg = np.array([R["pull_country_gamma"].get(c, 1.0) for c in cs])
            gn = np.array([R["pull_near_gamma"].get(c, 0.0) for c in cs])
            self._tables[key] = (floor, closed, off, cg, gn)
        return self._tables[key]

    def km(self, i, js):
        return W.km(self.lon[i], self.lat[i], self.lon[js], self.lat[js])

    def directed(self, R, i, js, d, g, t):
        """Trips a weekday from place i's residents to places js, `d` km away, i's row sums being `g` and `t`."""
        floor, closed, off, cg, gnear = self.tables(R)
        ci, cj = self.c[i], self.c[js]
        same = cj == ci
        general = R["border"] * self.inc[i] ** R["border_eps"]
        b = np.where(same, 1.0, np.where(closed[ci, cj], 0.0, np.maximum(floor[ci, cj], general)))
        rel = np.minimum(self.inc[js] / self.inc[i], 1) ** R["eps_t"] if self.inc[i] > 0 else 1.0
        gam = 0.0 if off[ci] else np.where(same, R["pull_gamma"] * cg[cj], R["pull_gamma_x"])
        gn = 0.0 if off[ci] else np.where(same, gnear[cj], 0.0)
        px = self.px[js]
        pull = np.where(px > 0, np.expm1(gam * px), 0.0)
        pn = np.where(px > 0, np.expm1(gn * px), 0.0)
        p0, p1 = R["pull_phase_km"]
        pw = np.where((pull > 0) | (pn > 0), 1 + pull * np.clip((d - p0) / (p1 - p0), 0, 1) + pn, 1.0)
        on = np.clip((d - R["onset_km"][0]) / (R["onset_km"][1] - R["onset_km"][0]), 0, 1)
        ton = np.clip((d - R["tail_onset_km"][0]) / (R["tail_onset_km"][1] - R["tail_onset_km"][0]), 0, 1)
        ground = on * (1.0 if R["Rt"] == 0 else 1 - ton) / np.maximum(d, R["d0_km"]) ** R["A"]
        tail = 0.0 if R["Rt"] == 0 else ton / np.maximum(d, R["D1_km"]) ** R["G"]
        gr = g * ground * self.a[js] if g > 0 else 0.0
        tl = t * tail * self.ta[js] * rel if t > 0 else 0.0
        return b * pw * (gr + tl)

    # --- scenarios ---

    def scenario(self, **knobs):
        """Master (no knobs) or master with some of KNOBS changed. Knobs equal to master's still take the
        scenario path (the stop rule's check)."""
        unknown = set(knobs) - set(KNOBS)
        if unknown:
            raise ValueError(f"a scenario changes only {KNOBS}, not {sorted(unknown)}")
        return Scenario(self, {**self.rule, **knobs}, master=not knobs)

    def home(self, cs, gamma):
        """Master with countries `cs` at one home gamma (None: the pull off there, as pull_off). Only the residents
        of `cs` change: a home gamma and pull_off reach only their own country's origins (intercity.rs
        `pull_gamma_of`; `Field.normalisers` takes the home weights only for its own country's cells), so every
        other place keeps master's normalisers and only `cs`'s are worked out again, even at master's own values."""
        R = self.rule
        if gamma is not None and R["pull_gamma"] <= 0:
            raise ValueError("a home gamma is pull_gamma times pull_country_gamma: pull_gamma is 0")
        off = sorted(c for c in R["pull_off"] if c not in cs) + (sorted(cs) if gamma is None else [])
        cg = dict(R["pull_country_gamma"])
        if gamma is not None:
            cg.update({c: gamma / R["pull_gamma"] for c in cs})
        return Scenario(self, {**R, "pull_off": off, "pull_country_gamma": cg}, only=set(cs))

    def normalisers(self, ks, R=None):
        """Each place's (ground, tail) normalisers at its centre: master's field (R None), else the field under R's
        knobs (`Field.with_rule`)."""
        key = None if R is None else json.dumps([R[k] for k in KNOBS], sort_keys=True)
        got = self._norm.setdefault(key, {})
        todo = [k for k in ks if k not in got]
        if todo:
            F = self.field()
            if R is not None:
                # one scenario's field at a time: each holds weights the size of the world field
                if self._last is None or self._last[0] != key:
                    self._last = (key, F.with_rule({**F.rule, "open_area_border": R["open_area_border"]},
                                                   {**F.pull, "gamma": R["pull_gamma"], "phase_km": list(R["pull_phase_km"]),
                                                    "off": list(R["pull_off"]), "country_gamma": dict(R["pull_country_gamma"])}))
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


class Scenario:
    def __init__(self, m, R, master=False, only=None):
        """`only`: the countries whose places' normalisers the scenario changes (None: every country's)."""
        self.m, self.R, self.master, self.only = m, R, master, only
        self._ratio = {}

    def ratios(self, ks):
        """Each place's (g, t) times master's normalisers over this scenario's (1 for master itself, and for a place
        outside `only`)."""
        new = [k for k in ks if k not in self._ratio]
        if self.only is not None:
            self._ratio.update((k, (1.0, 1.0)) for k in new if self.m.codes[self.m.c[k]] not in self.only)
            new = [k for k in new if k not in self._ratio]
        if new:
            if self.master:
                n = np.ones((len(new), 2))
            else:
                n0, n1 = self.m.normalisers(new), self.m.normalisers(new, self.R)
                n = np.where(n1 > 0, n0 / np.where(n1 > 0, n1, 1), 1.0)
            self._ratio.update(zip(new, map(tuple, n)))
        return np.array([self._ratio[k] for k in ks]).reshape(-1, 2)

    def gt(self, ks):
        r = self.ratios(list(ks))
        return self.m.g[ks] * r[:, 0], self.m.t[ks] * r[:, 1]

    def both_ways(self, i, j):
        """Places i and j's trips a weekday, both ways together, and the km between their centres."""
        m = self.m
        d = m.km(i, np.array([j]))
        g, t = self.gt([i, j])
        now = m.directed(self.R, i, np.array([j]), d, g[0], t[0])[0] + m.directed(self.R, j, np.array([i]), d, g[1], t[1])[0]
        if d[0] >= m.rule["near_km"]:
            return now, float(d[0])
        v = m.near[i].get(int(m.rows[m.ids[j]]["place"]))
        if v is None:
            v = m.near[j].get(int(m.rows[m.ids[i]]["place"]), 0.0)
        was = m.directed(m.rule, i, np.array([j]), d, m.g[i], m.t[i])[0] + m.directed(m.rule, j, np.array([i]), d, m.g[j], m.t[j])[0]
        return 2 * v * (now / was if was > 0 else 1.0), float(d[0])

    def pair(self, row):
        """A pair row's figure on the average day, both ways, and its least centre distance."""
        m, tot, kms = self.m, 0.0, []
        for x in row["places"][0]:
            for y in row["places"][1]:
                i, j = m.at[x], m.at[y]
                v, d = self.both_ways(i, j)
                tot += v * m.day * (1 + m.tilt * (m.tour(i) + m.tour(j)))
                kms.append(d)
        return tot, min(kms)

    def rates(self, countries=None):
        """{country: {"pop", "100-300", "300+" (domestic), "abroad"}}: residents' one-way legs to market places a
        resident on the average day, without the touristy tilt or trips to unzoned cells; of `countries` only, if
        given."""
        m, R = self.m, self.R
        every = np.arange(len(m.ids))
        mine = every if countries is None else every[np.isin(np.array(m.codes)[m.c], list(countries))]
        g, t = np.zeros(len(every)), np.zeros(len(every))
        g[mine], t[mine] = self.gt(mine)
        out = {c: {"pop": 0.0, "100-300": 0.0, "300+": 0.0, "abroad": 0.0} for c in m.codes if countries is None or c in countries}
        for i in mine:
            o = out[m.codes[m.c[i]]]
            o["pop"] += m.pop[i]
            d = m.km(i, every)
            far = (d >= m.rule["near_km"]) & (every != i)
            js = every[far]
            legs, dist = [m.directed(R, i, js, d[far], g[i], t[i])], [d[far]]
            near = [(m.of_place[p], v) for p, v in m.near[i].items() if m.of_place.get(p, i) != i]
            if near:
                # a near pair's residents' legs: its rows' total times this direction's share of the two at the centres
                nj = np.array([j for j, _ in near])
                v = np.array([v for _, v in near])
                dn = d[nj]
                was = m.directed(m.rule, i, nj, dn, m.g[i], m.t[i]) + np.array(
                    [m.directed(m.rule, j, np.array([i]), dn[k:k + 1], m.g[j], m.t[j])[0] for k, j in enumerate(nj)])
                now = m.directed(R, i, nj, dn, g[i], t[i])
                legs.append(np.where(was > 0, 2 * v * now / np.where(was > 0, was, 1), 0.0))
                dist.append(dn)
                js = np.concatenate([js, nj])
            legs, dist = np.concatenate(legs), np.concatenate(dist)
            dom = m.c[js] == m.c[i]
            for name, lo, hi in BANDS:
                o[name] += legs[dom & (dist >= lo) & (dist < hi)].sum()
            o["abroad"] += legs[~dom].sum()
        for o in out.values():
            for k in ("100-300", "300+", "abroad"):
                o[k] = o[k] * m.day / o["pop"] if o["pop"] > 0 else 0.0
        return out


# --- the fit ---

def rows_of(m):
    """(anchors, unreached, the open area's cross-border floors, every pair row) as survey_targets gives them. An
    anchor is an all-mode domestic row of an open-area country with the pull that the pull reaches (`reached`); an all-mode row
    it does not reach is an unmet floor the fit reports (Madrid - Valencia at 302 km, Anita 2026-12-12)."""
    every = survey_targets.pairs("domestic") + survey_targets.pairs("international")
    # one gamma for the open area's pulled countries, as fitted on 12-12; other countries fit alone (`fit_country`)
    pulled = lambda r: set(r["countries"]) <= set(m.rule["open_area"]) - set(m.rule["pull_off"])
    rows = survey_targets.pairs("domestic", anchor=True, ids=[r["id"] for r in every if r["scope"] == "domestic" and r["modes"] == "all" and pulled(r)])
    anchors, unreached = reached(m, rows)
    area = set(m.rule["open_area"])
    floors = [r for r in every if r["scope"] == "international" and set(r["countries"]) <= area]
    return anchors, unreached, floors, every


def reached(m, rows):
    """(rows the pull reaches, rows it doesn't): reached when the pull's fade at the row's least centre distance, on
    master's window, is at least MIN_FADE. A row barely inside the window takes a gamma that multiplies every farther
    pair many times over to lift it (Madrid - Valencia, 302 km, fade 0.005: gamma 2.6, Madrid - Barcelona 13x)."""
    p0, p1 = m.rule["pull_phase_km"]
    fade = lambda r: min(1.0, max(0.0, (m.scenario().pair(r)[1] - p0) / (p1 - p0)))
    return [r for r in rows if fade(r) >= MIN_FADE], [r for r in rows if fade(r) < MIN_FADE]


def least(f, lo, hi, step, tol=1e-4):
    """The least x in [lo, hi] at which f(x) >= 0, scanning by `step` then halving; None when there is none."""
    x, prev = lo, None
    while x <= hi + 1e-12:
        if f(x) >= 0:
            if prev is None:
                return x
            a, b = prev, x
            while b - a > tol:
                mid = (a + b) / 2
                a, b = (a, mid) if f(mid) >= 0 else (mid, b)
            return b
        prev, x = x, round(x + step, 10)
    return None


def up2(x):
    """Rounded up to 0.01, so the rounded value still meets what x meets."""
    return math.ceil(x * 100 - 1e-9) / 100


def show(each, over):
    return ", ".join(f"{k} {over if v is None else f'{v:.3f}'}" for k, v in each.items())


def fit_gamma(m, anchors, oab, log):
    """(gamma, window, {anchor id: least gamma or None}, unmet ids), under open_area_border `oab`."""
    s0, p1 = (float(x) for x in m.rule["pull_phase_km"])

    def need(r, s):
        f = lambda gm: m.scenario(pull_gamma=gm, pull_phase_km=[s, p1], open_area_border=oab).pair(r)[0] - r["value"]
        return least(f, 0.0, GAMMA_CAP, 0.05)
    each = {r["id"]: need(r, s0) for r in anchors}
    log(f"  least gamma per anchor, window {s0:.0f}-{p1:.0f} km: {show(each, 'over the cap')}")
    window, unmet = [s0, p1], []
    if any(v is None for v in each.values()):
        s = s0 - 10
        while s >= m.rule["near_km"] - 1e-9:
            got = {r["id"]: need(r, s) for r in anchors}
            log(f"  window {s:.0f}-{p1:.0f} km: {show(got, 'over the cap')}")
            if all(v is not None for v in got.values()):
                each, window = got, [s, p1]
                break
            s -= 10
        else:
            unmet = [k for k, v in each.items() if v is None]
    met = [v for v in each.values() if v is not None]
    return (up2(max(met)) if met else m.rule["pull_gamma"]), window, each, unmet


def fit_border(m, floors, gamma, window, log):
    """(open_area_border, {floor id: least value or None}): the least value meeting SOFT_SHARE of the floors,
    never under master's."""
    def need(r):
        f = lambda v: m.scenario(pull_gamma=gamma, pull_phase_km=window, open_area_border=v).pair(r)[0] - r["value"]
        return least(f, 0.0, 1.0, 0.05)
    each = {r["id"]: need(r) for r in floors}
    k = math.ceil(SOFT_SHARE * len(floors))
    soft = sorted(math.inf if v is None else v for v in each.values())[k - 1] if floors else 0.0
    log(f"  least open_area_border per floor: {show(each, 'over 1')}")
    log(f"  {k} of {len(floors)} floors met from {soft:.3f}")
    return max(m.rule["open_area_border"], up2(soft)), each


def fit(m, log=print):
    anchors, unreached, floors, _ = rows_of(m)
    if unreached:
        log(f"all-mode rows the pull doesn't reach (fade under {MIN_FADE}), unmet floors: {', '.join(r['id'] for r in unreached)}")
    log("pass 1: gamma under master's open_area_border")
    g1, w1, each1, unmet1 = fit_gamma(m, anchors, m.rule["open_area_border"], log)
    log(f"  gamma {g1:.2f}, window {w1[0]:.0f}-{w1[1]:.0f} km" + (f"; unmet: {', '.join(unmet1)}" if unmet1 else ""))
    log("open_area_border after pass 1")
    oab, need = fit_border(m, floors, g1, w1, log)
    log(f"  open_area_border {oab:.2f}")
    log("pass 2, the recheck: gamma under the new floor")
    g2, w2, each2, unmet2 = fit_gamma(m, anchors, oab, log)
    moved = (g2, w2) != (g1, w1)
    log(f"  gamma {g2:.2f}, window {w2[0]:.0f}-{w2[1]:.0f} km" + (" (moved: both passes reported, no third)" if moved else " (unmoved)"))
    return {"unreached": [r["id"] for r in unreached], "pass1": {"gamma": g1, "window": w1, "anchors": each1, "unmet": unmet1},
            "border": {"open_area_border": oab, "floors": need, "soft_share": SOFT_SHARE},
            "pass2": {"gamma": g2, "window": w2, "anchors": each2, "unmet": unmet2, "moved": moved},
            "values": {"pull_gamma": g2, "pull_phase_km": w2, "open_area_border": oab}}


# --- the table ---

def table(m, values, log=print):
    """The before/after table: markdown lines and the same as a dict."""
    every = rows_of(m)[-1]
    before, after = m.scenario(), m.scenario(**values)
    out = {"values": values, "master": {k: m.rule[k] for k in KNOBS}, "pairs": [], "countries": {}}
    ph, ph0 = values["pull_phase_km"], m.rule["pull_phase_km"]
    lines = ["# T-5960 long-trip fit: before (master) and after", "",
             f"After: gamma {values['pull_gamma']:.2f} (master {m.rule['pull_gamma']}), window {ph[0]:.0f}-{ph[1]:.0f} km "
             f"(master {ph0[0]:.0f}-{ph0[1]:.0f}), open_area_border {values['open_area_border']:.2f} (master {m.rule['open_area_border']}).",
             "", "## Pairs (one-way trips a day, both ways together, the average day)", "",
             "| Row | Modes | km | Published | Before | Before / row | After | After / row |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in every:
        b, d = before.pair(r)
        a, _ = after.pair(r)
        modes = r["modes"] if r["modes"] == "all" else "+".join(r["modes"])
        lines.append(f"| {r['id']} | {modes} | {d:,.0f} | {r['value']:,.0f} | {b:,.0f} | {b / r['value']:.2f} | {a:,.0f} | {a / r['value']:.2f} |")
        out["pairs"].append({"id": r["id"], "modes": r["modes"], "km": d, "value": r["value"], "before": b, "after": a})
    log("pairs done; national rates (every place, both scenarios)")
    rb, ra = before.rates(), after.rates()
    lines += ["", "## Countries (residents' one-way legs a resident a day to market places, the average day)", "",
              "Domestic by centre distance; abroad at every distance. No touristy tilt, no trips to unzoned cells.", "",
              "| Country | People (M) | Domestic 100-300 before | after | Domestic 300+ before | after | 300+ change | Abroad before | after |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in sorted(m.codes, key=lambda c: -rb[c]["pop"]):
        b, a = rb[c], ra[c]
        ch = f"{a['300+'] / b['300+'] - 1:+.0%}" if b["300+"] > 0 else ""
        lines.append(f"| {c} | {b['pop'] / 1e6:,.1f} | {b['100-300']:.5f} | {a['100-300']:.5f} | {b['300+']:.5f} | "
                     f"{a['300+']:.5f} | {ch} | {b['abroad']:.5f} | {a['abroad']:.5f} |")
        out["countries"][c] = {"before": b, "after": a}
    return lines, out


# --- the per-country fit (Anita 2026-12-16: country by country, Europe bundled, then look for a trend) ---

def group_of(m, c):
    """The open area's pulled countries fit as one, Europe; every other country alone."""
    return "Europe" if c in m.rule["open_area"] and c not in m.rule["pull_off"] else c


def members(m, group):
    return sorted(set(m.rule["open_area"]) - set(m.rule["pull_off"])) if group == "Europe" else [group]


def live_gamma(m, cs):
    """A group's home gamma on master, one number (None: the pull is off there)."""
    R = m.rule
    got = {None if c in R["pull_off"] else round(R["pull_gamma"] * R["pull_country_gamma"].get(c, 1.0), 6) for c in cs}
    if len(got) != 1:
        raise ValueError(f"the countries {cs} have different home gammas on master: {got}")
    return got.pop()


def domestic_by_group(m):
    """{group: its domestic pair rows}."""
    out = {}
    for r in survey_targets.pairs("domestic"):
        out.setdefault(group_of(m, r["countries"][0]), []).append(r)
    return out


class Sweep:
    """One group's rows at its home gammas, each scenario's figures worked out once."""

    def __init__(self, m, cs, rows, log):
        self.m, self.cs, self.rows, self.log = m, cs, rows, log
        self.memo, self.t0 = {}, time.monotonic()

    def at(self, g):
        key = None if g is None else round(float(g), 4)
        if key not in self.memo:
            s = self.m.home(self.cs, key)
            self.memo[key] = {r["id"]: s.pair(r)[0] for r in self.rows}
            self.log(f"  home gamma {'off' if key is None else f'{key:.4f}'}: {len(self.rows)} rows, "
                     f"{len(self.memo)} gammas so far ({time.monotonic() - self.t0:.0f}s)")
        return self.memo[key]

    def root(self, f):
        """(The least home gamma in [0, GAMMA_CAP] at which f(figures) >= 0, to 0.005; 'under' when f is >= 0
        already at 0, 'over' when it is still under 0 at the cap, else None). f rises with gamma."""
        if f(self.at(0.0)) >= 0:
            return 0.0, "under"
        prev = 0.0
        for g in GRID[1:]:
            if f(self.at(g)) >= 0:
                a, b = prev, float(g)
                while b - a > 0.005:
                    mid = (a + b) / 2
                    a, b = (a, mid) if f(self.at(mid)) >= 0 else (mid, b)
                return b, None
            prev = float(g)
        return GAMMA_CAP, "over"


def logs(fig, rows):
    with np.errstate(divide="ignore"):
        return np.log(np.array([fig[r["id"]] / r["value"] for r in rows]))


def quantile(rows, p):
    return lambda fig: float(np.quantile(logs(fig, rows), p))


def weighted(rows):
    return lambda fig: math.log(max(sum(fig[r["id"]] for r in rows), 1e-12) / sum(r["value"] for r in rows))


def end_people(m, r):
    return [sum(m.pop[m.at[z]] for z in end) for end in r["places"]]


def fit_country(m, group, rows, log=print):
    """One group's home gamma: where the median over its votes of log(game / count) is 0 (half over, half under).
    A vote is an all-mode row the pull reaches (fade at least MIN_FADE on master's window) of at least MIN_DAY a day.
    Beside it: the band (where the upper and the lower quartile cross 0), the trip-weighted value, and the median of
    big-city pairs and of the rest apart. Fewer than MIN_VOTES votes: not fitted, every row a floor at the live value,
    each all-mode row reached with the least home gamma meeting it. Read-only."""
    cs = members(m, group)
    live = live_gamma(m, cs)
    p0, p1 = m.rule["pull_phase_km"]
    base = m.scenario()
    master, km = {}, {}
    for r in rows:
        master[r["id"]], km[r["id"]] = base.pair(r)
    fade = {k: min(1.0, max(0.0, (d - p0) / (p1 - p0))) for k, d in km.items()}
    votes = [r for r in rows if r["modes"] == "all" and fade[r["id"]] >= MIN_FADE and r["value"] >= MIN_DAY]
    log(f"{group} ({', '.join(cs) if len(cs) < 6 else f'{len(cs)} countries'}): {len(rows)} rows, {len(votes)} votes, "
        f"live home gamma {'off' if live is None else live}")
    sw = Sweep(m, cs, rows, log)
    out = {"group": group, "countries": cs, "live": live, "n_rows": len(rows), "n_votes": len(votes), "fitted": len(votes) >= MIN_VOTES}
    at = live
    if out["fitted"]:
        g, flag = sw.root(quantile(votes, 0.5))
        out.update(gamma=round(g, 3), flag=flag, band=[round(sw.root(quantile(votes, 0.75))[0], 3), round(sw.root(quantile(votes, 0.25))[0], 3)])
        w, wflag = sw.root(weighted(votes))
        out["weighted"] = {"gamma": round(w, 3), "flag": wflag}
        big = [r for r in votes if max(end_people(m, r)) >= BIG]
        rest = [r for r in votes if max(end_people(m, r)) < BIG]
        if len(big) >= MIN_VOTES and len(rest) >= MIN_VOTES:
            out["split"] = {k: {"n": len(v), "gamma": round(sw.root(quantile(v, 0.5))[0], 3), "flag": sw.root(quantile(v, 0.5))[1]}
                            for k, v in (("big", big), ("other", rest))}
        at = g
    fl, fa = sw.at(live), sw.at(at)
    out["stop"] = max((abs(fl[k] / master[k] - 1) for k in master if master[k] > 0), default=0.0)
    out["at"] = at
    if votes:
        out["median_live"] = float(np.exp(np.median(logs(fl, votes))))
        out["median_at"] = float(np.exp(np.median(logs(fa, votes))))
    out["rows"] = []
    vote_ids = {r["id"] for r in votes}
    for r in sorted(rows, key=lambda r: km[r["id"]]):
        k = r["id"]
        e = {"id": k, "modes": r["modes"], "km": round(km[k]), "value": r["value"], "people": [round(x) for x in end_people(m, r)],
             "live": fl[k], "at": fa[k], "vote": k in vote_ids, "set": r.get("set")}
        if not out["fitted"] and r["modes"] == "all" and fade[k] >= MIN_FADE:
            need, nflag = sw.root(lambda fig, k=k, v=r["value"]: math.log(max(fig[k], 1e-12) / v))
            e["least"] = {"gamma": round(need, 3), "flag": nflag}
        out["rows"].append(e)
    if out["fitted"]:
        log(f"  {group}: national rates before and after")
        before, after = base.rates(cs), m.home(cs, at).rates(cs)
        pop = sum(before[c]["pop"] for c in cs if c in before)
        rate = lambda rs: sum(rs[c]["300+"] * rs[c]["pop"] for c in cs if c in rs) / pop if pop > 0 else 0.0
        out["rate300"] = {"before": rate(before), "after": rate(after)}
    return out


def measures(m, cs):
    """A group's income a head (its countries' GDP a head at PPP, people-weighted) and people per populated km²,
    from the world field."""
    import h3
    wf = m.field().wf
    idx = [n for n, c in enumerate(wf.countries) if c["iso2"] in cs]
    sel = np.isin(wf.r5.country, idx)
    pop, gdp = wf.r5.pop[sel], wf.r5.gdp[sel]
    ok = np.isfinite(gdp)
    return {"income": float((pop[ok] * gdp[ok]).sum() / pop[ok].sum()),
            "density": float(pop.sum() / ((pop > 0).sum() * h3.average_hexagon_area(5, unit="km^2")))}


def trend(fits):
    """For each measure: whether the fitted gammas make a trend worth a rule (the plan's test: every two groups'
    bands apart, and the gammas in the measure's order, rising or falling, which then holds with any one dropped);
    with fewer than three groups, none."""
    out = {}
    for name in ("income", "density"):
        xs = sorted(fits, key=lambda f: f["measures"][name])
        apart = all(a["band"][1] < b["band"][0] or b["band"][1] < a["band"][0] for i, a in enumerate(fits) for b in fits[i + 1:])
        gs = [f["gamma"] for f in xs]
        ordered = gs == sorted(gs) or gs == sorted(gs, reverse=True)
        out[name] = {"holds": len(fits) >= 3 and apart and ordered, "bands_apart": apart, "ordered": ordered, "n": len(fits)}
    return out


def plot(fits, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name, label in zip(axes, ("income", "density"), ("GDP a head at PPP (world field)", "people per populated km² (world field)")):
        for f in fits:
            x, g, (lo, hi) = f["measures"][name], f["gamma"], f["band"]
            ax.errorbar([x], [g], yerr=[[g - lo], [hi - g]], fmt="o", color="#3b6ea8", capsize=4)
            ax.annotate(f["group"], (x, g), textcoords="offset points", xytext=(6, 4))
        ax.set_xlabel(label)
        ax.set_ylabel("fitted home gamma (bar: quartile band)")
        ax.set_ylim(-0.1, GAMMA_CAP + 0.1)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def country_table(m, fits, log=print):
    """The before/after table per group, markdown lines, and the trend."""
    fitted = [f for f in fits if f["fitted"]]
    for f in fitted:
        f["measures"] = measures(m, f["countries"])
    tr = trend(fitted)
    g0 = m.rule["pull_gamma"]
    show_g = lambda g: "off" if g is None else f"{g:.2f}"
    lines = ["# T-5960 per-country long-trip fit (read-only)", "",
             "Home gamma (the pull's strength for a country's own trips), fitted per country, Europe bundled. A vote is an "
             f"all-mode pair at least {MIN_FADE:.0%} into the 300-700 km window (400 km+) with at least {MIN_DAY:,.0f} trips a day; "
             "the fit is where half the votes have the game over the count and half under. Trips are one-way, both ways "
             "together, on the average day.", "",
             "| Group | Votes | Live gamma | Fitted gamma | Band | Trip-weighted | Big-city / other pairs | Median game / count, live | at the fit | Domestic 300+ trips change | Note |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for f in fits:
        if not f["fitted"]:
            continue
        note = {"under": "over the counts even with no pull: a level gap", "over": "under the counts even at the cap: a level gap", None: ""}[f["flag"]]
        sp = f.get("split")
        split = f"{sp['big']['gamma']:.2f} ({sp['big']['n']}) / {sp['other']['gamma']:.2f} ({sp['other']['n']})" if sp else ""
        r3 = f["rate300"]
        ch = f"{r3['after'] / r3['before'] - 1:+.0%}" if r3["before"] > 0 else ""
        unmet = [e["id"] for e in f["rows"] if e["modes"] != "all" and e["at"] < e["value"]]
        if unmet:
            note = (note + "; " if note else "") + f"floors unmet: {', '.join(unmet)}"
        lines.append(f"| {f['group']} | {f['n_votes']} | {show_g(f['live'])} | {f['gamma']:.2f} | {f['band'][0]:.2f}-{f['band'][1]:.2f} | "
                     f"{f['weighted']['gamma']:.2f} | {split} | {f['median_live']:.2f} | {f['median_at']:.2f} | {ch} | {note} |")
    lines += ["", "## Trend", ""]
    for name, t in tr.items():
        lines.append(f"- {name}: {'a trend worth a rule' if t['holds'] else 'no trend'} ({t['n']} fitted groups; bands apart: "
                     f"{'yes' if t['bands_apart'] else 'no'}; gammas in order: {'yes' if t['ordered'] else 'no'})")
    for f in fitted:
        lines.append(f"- {f['group']}: income {f['measures']['income']:,.0f}, density {f['measures']['density']:,.0f} a km²")
    med = float(np.median([f["gamma"] for f in fitted])) if fitted else None
    lines += ["", "## For countries with no counts", "", f"- keep the live {g0}",
              f"- the fitted groups' median, {med:.2f}" if med is not None else "- no fitted groups for a median",
              "- a trend's value: none holds" if not any(t["holds"] for t in tr.values()) else "- a trend's value: see above"]
    lines += ["", "## Hand rows that don't vote, and unfitted groups (game / count; at the fit, else live)", "",
              "Partial-mode rows are floors; all-mode rows the pull doesn't reach are reported only. A pair set's rows "
              "that don't vote are in fit.json.", "",
              "| Group | Row | Modes | km | Count | Live | At the fit | Least gamma meeting it |", "|---|---|---|---:|---:|---:|---:|---:|"]
    for f in fits:
        for e in f["rows"]:
            if f["fitted"] and (e["vote"] or e["set"]):
                continue
            modes = e["modes"] if e["modes"] == "all" else "+".join(e["modes"])
            least = e.get("least")
            ls = "" if not least else {"under": "0 (over unpulled)", "over": "over the cap", None: f"{least['gamma']:.2f}"}[least["flag"]]
            lines.append(f"| {f['group']} | {e['id']} | {modes} | {e['km']:,} | {e['value']:,} | {e['live'] / e['value']:.2f} | "
                         f"{e['at'] / e['value']:.2f} | {ls} |")
    lines += ["", "## Votes (game / count)", ""]
    for f in fitted:
        vs = sorted((e for e in f["rows"] if e["vote"]), key=lambda e: -e["value"])
        lines += [f"### {f['group']}: {len(vs)} votes" + (", the 25 biggest (the rest in fit.json)" if len(vs) > 25 else ""), "",
                  "| Row | km | Count | People at the ends (M) | Live | At the fit |", "|---|---:|---:|---|---:|---:|"]
        for e in vs[:25]:
            lines.append(f"| {e['id']} | {e['km']:,} | {e['value']:,} | {e['people'][0] / 1e6:.1f} / {e['people'][1] / 1e6:.1f} | "
                         f"{e['live'] / e['value']:.2f} | {e['at'] / e['value']:.2f} |")
        lines.append("")
    return lines, {"trend": tr, "fallback_median": med}


def by_country(m, out=None, log=print):
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
    fits = []
    for group, rows in sorted(domestic_by_group(m).items(), key=lambda e: -len(e[1])):
        fits.append(fit_country(m, group, rows, log))
        f = fits[-1]
        log(f"  {group}: " + (f"gamma {f['gamma']:.3f} ({f['flag'] or 'in range'}), band {f['band']}, stop rule {f['stop']:.1e}"
                              if f["fitted"] else f"not fitted ({f['n_votes']} votes), stop rule {f['stop']:.1e}"))
    lines, doc = country_table(m, fits, log)
    print("\n".join(lines))
    if out:
        out = Path(out)
        (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (out / "fit.json").write_text(json.dumps({"groups": fits, **doc}, indent=1, default=float) + "\n", encoding="utf-8")
        fitted = [f for f in fits if f["fitted"]]
        if fitted:
            plot(fitted, out / "trend.png")
        print("wrote", out / "table.md", out / "fit.json", "and trend.png")
    bad = [f["group"] for f in fits if f["stop"] >= 5e-4]
    if bad:
        log(f"FAIL: the stop rule (each group's live value through the per-country path: 1.000) in {', '.join(bad)}")
    return 0 if not bad else 1


def check(m, log=print):
    """The stop rule: master's own values through the scenario path (normalisers worked out again with
    `Field.with_rule`) give 1.000 on every pair row; and the registry's rule is the config files' own, so master's
    figures are on the rule `--write` changes."""
    import market_zones
    files = {**{k: v for k, v in market_zones.RULE.items() if k not in ("task", "date", "form", "notes")}, **market_zones.pull_rule()}
    drift = sorted(k for k, v in files.items() if m.rule.get(k) != v)
    ok = not drift
    if drift:
        log(f"FAIL: the registry's rule is not the config files' in {', '.join(drift)}")
    base, same = m.scenario(), m.scenario(**{k: m.rule[k] for k in KNOBS})
    every = rows_of(m)[-1]
    for r in every:
        b, d = base.pair(r)
        s, _ = same.pair(r)
        weekday = sum(base.both_ways(m.at[x], m.at[y])[0] for x in r["places"][0] for y in r["places"][1])
        good = b > 0 and abs(s / b - 1) < 5e-4
        ok = ok and good
        log(f"{r['id']:<36} {d:6.0f} km  weekday {weekday:9,.0f}  average day {b:9,.0f}  scenario {s:9,.0f}  "
            f"{s / b if b > 0 else float('nan'):.3f}{'' if good else '  FAIL'}")
    return ok


def write(values):
    """The fitted values into market_pull.json (gamma, phase_km) and longhaul.json (open_area_border), each file's
    layout kept; nothing written unless every key is found."""
    sub = lambda text, pat, new: re.subn(pat, new, text, count=1)
    p = PULL_FILE.read_text(encoding="utf-8")
    p, n1 = sub(p, r'"gamma": [-\d.e]+', f'"gamma": {values["pull_gamma"]}')
    s, e = values["pull_phase_km"]
    p, n2 = sub(p, r'"phase_km": \[\s*[-\d.e]+,\s*[-\d.e]+\s*\]', f'"phase_km": [\n  {float(s)},\n  {float(e)}\n ]')
    lh = LONGHAUL_FILE.read_text(encoding="utf-8")
    lh, n3 = sub(lh, r'"open_area_border": [-\d.e]+', f'"open_area_border": {values["open_area_border"]}')
    if (n1, n2, n3) != (1, 1, 1):
        raise ValueError("market_pull.json or longhaul.json lacks a key the write sets: nothing written")
    for path, text in ((PULL_FILE, p), (LONGHAUL_FILE, lh)):
        json.loads(text)
    import shared_lock
    for path, text in ((PULL_FILE, p), (LONGHAUL_FILE, lh)):
        shared_lock.write_atomic(path, text)
        print("wrote", path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    how = ap.add_mutually_exclusive_group(required=True)
    how.add_argument("--check", action="store_true")
    how.add_argument("--fit", action="store_true")
    how.add_argument("--write", action="store_true")
    ap.add_argument("--by-country", action="store_true", help="with --fit: the per-country fit, read-only")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.by_country and not a.fit:
        ap.error("--by-country goes with --fit only: it writes no config")
    m = Market()
    if a.check:
        return 0 if check(m) else 1
    if a.by_country:
        return by_country(m, a.out, log=lambda s: print(s, flush=True))
    got = fit(m)
    if a.write:
        write(got["values"])
        return 0
    lines, doc = table(m, got["values"])
    print("\n".join(lines))
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (out / "fit.json").write_text(json.dumps({"fit": got, **doc}, indent=1, default=float) + "\n", encoding="utf-8")
        print("wrote", out / "table.md", "and", out / "fit.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
