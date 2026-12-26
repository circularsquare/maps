"""T-6845, T-7609, T-7798 (T-6730): one number per directed country pair, fitted to trips abroad, in border_factors.json.

    venv/Scripts/python.exe trainworld/pipeline/border_fit.py              fit and write border_factors.json (about 8 min)
    venv/Scripts/python.exe trainworld/pipeline/border_fit.py --dry        fit and print, write nothing
      --rows PATH   read this market-rows.json in place of the app's
      --unknown N   also list, for the hand table, the N pairs with the most trips that no figure fits

Long trips abroad are the domestic rule over the whole world as one country, times the pair's number. With no border,
residents of place i make in place j, a weekday:
  nearby   g_i x near_open_i x ground(d) x a_j            its share of the trips to the people around it, foreigners whole
  faraway  people_i x fx_i x far_curve(d) x ta_j x tx_B   (market_zones.far_rate, Field.country_draw), centres `near_km` apart
A border lets NEAR_ABROAD of the nearby ones through, so the pair's unit trips U[A, B], its trips at number 1, are
NEAR_ABROAD x nearby + faraway, and its trips with no border nearby + faraway in full. A number so moves its own pair's
trips only, and trips at home stay as they are. Both are counted as the game makes them: places under `near_km` apart
zone by zone from the zone files, with the zone pairs under `min_trips` at the pair's fitted numbers left out (`near_trips`;
the rows' near totals leave them out at today's border weights), the rest place to place from the rows.
Every figure below is in legs on the average day, a weekday's times `m.day`.

A pair's real number is its target / U, the target being the first that applies (`targets`; why each:
notes/T-6730-targets.md), scaled to the people and the part of B the market's places hold:
  1. her hand table (border_targets.json `guesses`): a written guess
  2. a closed border (borders.json commute factor 0): 0, whatever other figures say
  3. an official count of the pair (border_targets.json `official`), overnight or of all visitors
  4. a survey's overnight count (border_targets.json `overnight`, then Eurostat tour_dem_ttw scaled up for children)
  5. GTMD 2.0's own 2019 figure for the direction, on a land border (touching outlines or a fixed link,
     border_table.land_pairs) at most the pair's legs with no border
  6. no land border: a similar pair's GTMD figure (`similar_pairs`), at most the pair's legs with no border
  7. none of these: 0, and the lift does the work
An overnight count is multiplied by the pair's day-trip multiple, its unit trips over those `overnight_share` puts on a
trip with a night away, held to an official count of all visitors where there is one, never under the count itself.
Flights (FR24 by country pair / 1.3, split by GTMD's direction shares, less each end's connecting share) are a floor
under 3 to 7 where there is no land border.

The level abroad is applied after the fit, in `at_level`, the one place: every pair rises a share of the way from its
real figure toward no border, the share being LIFT x the origin's income ^ LIFT_POWER; then every pair is multiplied by
MULTIPLIER, the last step, which nothing before it reads. A real figure above no border gets no lift (her 12-17: keep the
jumps at the border). Commutes and outings over a closed border stay 0.
The international survey pair floors (London-Paris and five more) are checks: the run reports each one's trips. With
SURVEY_FLOORS on they raise both ways of their border until met, before the multiplier, stored as the least number the
border may take.
A country with no place in the rows has no number: once its zones are in, this is run again.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import border_table  # noqa: E402
import borders  # noqa: E402
import longtrip_fit as fit  # noqa: E402
import market_zones as zones  # noqa: E402
import shared_lock  # noqa: E402
import survey_targets  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "border_factors.json"
TARGETS = HERE / "border_targets.json"
GTMD = ROOT / "data/raw/gtmd2/GTMD2_trips.csv"
EUROSTAT = ROOT / "data/raw/eurostat/tour_dem_ttw_2019.json"
# her 12-23: "a mild shift" with the origin's income, 0.07527 being what makes the world's lift a flat 5% of the way
LIFT, LIFT_POWER = 0.07527, 0.5
MULTIPLIER = 1.2      # her 12-23, on every pair, "just a final tune"
NEAR_ABROAD = zones.NEAR_ABROAD
NEAR_BLOCK = 4_000_000   # zone pairs worked out at once
CUT_ROUNDS = 5           # fits with the zone pairs too small to be made left out; each is about a third as far off as the last
# The share of long legs on a trip with a night away: half at this many km, and how steeply it rises. Fitted to France's
# EMP 2019 (voyages in France, 80 km up) and the US NHTS 2017 (25 to 280 km) together, commutes left out of both.
NIGHT_KM, NIGHT_POWER = 145.76, 1.60
SURVEY_FLOORS = False  # orchestrator 12-17, while her answer is open: city pair floors are checks and lift no border
AIR_HIGH = 1.3      # FR24's May weekend sample against ONS (research/trips-abroad-by-border.md)
AIR_HUB_MIN = 1000  # legs a day abroad by air before a country's connecting share is read
# A similar pair: the middle of this many destinations nearest the pair's, each scaled by the visitors both get from the
# same origins, of which there must be this many; one needing more scaling than the last goes where two others are left.
SIMILAR_NEAREST, SIMILAR_ORIGINS, SIMILAR_SCALE = 10, 3, 6.0
EUROSTAT_CODES = {"EL": "GR", "UK": "GB"}
GTMD_FOLD = {"BES": "NLD", "CCK": "AUS", "CXR": "AUS", "GLP": "FRA", "GUF": "FRA", "MTQ": "FRA", "REU": "FRA",
             "SJM": "NOR"}
# what set a pair's number; "official" is an overnight count, "visitors" one of all visitors
SOURCES = ["hand", "closed", "official", "visitors", "survey", "eurostat", "gtmd", "similar", "air", "none", "survey-pair"]
SRC = {k: n for n, k in enumerate(SOURCES)}
REPORT_PAIRS = ("CA>US US>CA MX>US US>MX DE>AT AT>DE DE>NL FR>ES NL>AT DE>ES GB>FR SI>HR HR>SI TH>MY MY>TH SG>MY HK>CN "
                "CN>HK IN>CN IN>BD RU>CN AF>CN AR>BR BD>CN EG>JP JP>CN ZA>ZW MD>UA RS>ME CN>MO MO>CN GE>AM SA>BH GB>IE "
                "UA>PL EG>FR RS>DE SA>DE").split()
SMALL = "HK MO LU BH".split()  # places whose coarse field cell is a neighbour's, listed in the report
UNIT_PAIRS = "MO>CN CD>CG LS>ZA KH>VN".split()   # borders of many small zone pairs or shared cells, listed in the report
BOTH_WAYS = "FI RU,KP KR,IN PK,RU UA,BY UA,AZ RU,AZ GE,DZ MA,LS ZA,KH VN,US MX".split(",")
PARTLY_BUILT = "NG IS PS".split()


def found(rel):
    return next(r / rel for r in ROOT.parents if (r / rel).exists())


def log(*a):
    print(*a, flush=True)


# --- the rules, on country x country arrays (test_border_fit.py feeds small ones) ---

def overnight_share(km):
    """The share of long legs this far that belong to a trip with a night away."""
    x = km ** NIGHT_POWER
    return x / (x + NIGHT_KM ** NIGHT_POWER)


def similar_pairs(real, land, km, want):
    """A's visits to B from its own figure for a destination like B, for the pairs `want` marks, none of which has a real
    figure or a land border: (visits, the destination it is read from, the scaling), NaN and -1 where there is none.
    `real` holds the known visits (NaN elsewhere), `km` the distances between countries. The scaling is B's visitors over
    the other destination's from every origin that has a figure for both and touches neither; A has none for B, so it is
    never one of them."""
    n = len(real)
    known = (real > 0) & ~land
    v, has = np.where(known, real, 0.0), known.astype(float)
    num = v.T @ has                     # [b, r]: b's visitors from the origins that have a figure for r too
    enough = (has.T @ has >= SIMILAR_ORIGINS - 0.5) & (num > 0) & (num.T > 0)
    scale = np.where(enough, num / np.where(enough, num.T, 1.0), np.nan)
    out, ref, by = np.full((n, n), np.nan), np.full((n, n), -1), np.full((n, n), np.nan)
    for a, b in np.argwhere(want):
        r = np.flatnonzero(known[a] & enough[b] & np.isfinite(km[b]))
        if not len(r):
            continue
        r = r[np.argsort(km[b, r])][:SIMILAR_NEAREST]
        ok = (scale[b, r] <= SIMILAR_SCALE) & (scale[b, r] >= 1 / SIMILAR_SCALE)
        if ok.sum() >= 2:
            r = r[ok]
        x = real[a, r] * scale[b, r]
        k = np.argsort(x)[(len(x) - 1) // 2]
        out[a, b], ref[a, b], by[a, b] = x[k], r[k], scale[b, r[k]]
    return out, ref, by


def targets(nb, multiple, land, closed, gtmd, night, night_src, cap, visitors, similar, air, hand):
    """(target, source index) per directed pair, every figure in legs a day scaled to what the unit trips count and NaN
    where there is none: nb (legs with no border), multiple (the day-trip multiple), gtmd, night (an overnight count,
    `night_src` its source, `cap` the official count of all visitors it may not pass), visitors (an official count of all
    visitors), similar, air, hand."""
    overnight = np.fmax(np.fmin(night * multiple, cap), night)
    rules = [("hand", np.isfinite(hand), hand),
             ("closed", closed, np.zeros_like(nb)),
             ("visitors", np.isfinite(visitors), visitors),
             (None, np.isfinite(night), overnight),
             ("gtmd", np.isfinite(gtmd), np.where(land, np.minimum(gtmd, nb), gtmd)),
             ("similar", ~land & np.isfinite(similar), np.minimum(similar, nb))]
    when = [w for _, w, _ in rules]
    T = np.select(when, [x for _, _, x in rules], 0.0)
    src = np.select(when, [night_src if k is None else SRC[k] for k, _, _ in rules], SRC["none"])
    flown = ~land & (src != SRC["hand"]) & (src != SRC["closed"]) & (air > T)
    return np.where(flown, air, T), np.where(flown, SRC["air"], src)


def lift_share(income):
    """The share of its room each origin's pairs rise, from its income over the US's (at most 1)."""
    return LIFT * income ** LIFT_POWER


def real_and_room(T, nb, U):
    """Each pair's number at its target T, and how far it may rise toward no border (never below 0), its trips at number 1
    being U. A pair with none is taken as all far, where no border is 1."""
    some = U > 0
    f = np.divide(T, U, out=np.zeros_like(U), where=some)
    room = np.divide(np.maximum(0.0, nb - T), U, out=np.ones_like(U), where=some)
    np.fill_diagonal(room, 0.0)
    return f, room


def lifted(f, room, share, floors=0.0):
    """The real numbers risen each origin's `share` of their room, at least the survey pair floors'."""
    return np.maximum(f + share[:, None] * room, floors)


def at_level(f, room, share, floors=0.0):
    """The numbers the game uses: MULTIPLIER x everything else."""
    return MULTIPLIER * lifted(f, room, share, floors)


# --- the inputs ---

def field_legs(F, m, ci, closed, near_open):
    """(Ug, Ut, Un, M0, fx) at field level, from each place's centre: the nearby and faraway legs with no border by
    country pair, those of the unit trips that `overnight_share` puts on a trip with a night away, today's legs abroad
    (today's rates, border weight and far curve, 0 over a closed border), and each place's faraway rate."""
    n, t0 = len(closed), time.monotonic()
    Ug, Ut, Un, M0 = np.zeros((4, n, n))
    fx = np.zeros(len(ci))
    for i, a in enumerate(ci):
        parts = F.cells(m.lon[i], m.lat[i], split=True)
        # the last bin is the cells with no country
        g, t, gn, tn, old = (x[:n] for x in F.trip_terms(parts, a, m.inc[i], overnight_share)[1:])
        fx[i] = zones.far_rate(F, parts, m.inc[i])
        near, far = m.g[i] * near_open[i] * m.day, m.pop[i] * fx[i] * m.day
        Ug[a] += near * g
        Ut[a] += far * t
        Un[a] += NEAR_ABROAD * near * gn + far * tn
        border = np.where(closed[a], 0.0, F.border_weights(a, m.inc[i]))
        border[a] = 0.0
        M0[a] += border * m.day * (m.g[i] * g + m.t[i] * old)
        if i % 500 == 499:
            log(f"on the field: {i + 1} of {len(ci)} places ({time.monotonic() - t0:.0f}s)")
    return Ug, Ut, Un, M0, fx


def zone_sides(z, rule):
    """A zone file's 6 km zones as nearby trips see them, worked out as the game does (intercity/build.rs): each one's
    centre on the unit sphere, its leaving rate `g` and its attraction `a`."""
    s = np.array([r[:5] for r in z["sites"]], float)
    k, nz = s[:, 4].astype(int), len(z["zones"])
    people, jobs = s[:, 2], s[:, 3]
    inc = min(z["inc"], 1.0) ** rule["eps"]
    draw = people + 2 * jobs
    w = people + draw
    mid = [np.bincount(k, w * s[:, c], nz) / np.maximum(np.bincount(k, w, nz), 1e-12) for c in (0, 1)]
    _, to_ll = zones.equirect(z["frame"]["lon"], z["frame"]["lat"])
    a = np.bincount(k, draw, nz) * (people.sum() / draw.sum() * inc if draw.sum() > 0 else 0.0)
    if z.get("zone_tw"):
        a = a + np.array(z["zone_tw"], float) * inc
    ng = np.array(z["zone_ng"], float)
    g = np.divide(np.bincount(k, people, nz) * rule["R"] * inc, ng, out=np.zeros(nz), where=ng > 0)
    return fit.W._unit(*to_ll(*mid)), g, a


def near_trips(sides, pairs, ci, n, rule, number=None):
    """Nearby legs a weekday with no border, by country pair, between the places `pairs` ({i: places j}), each
    zone pair at its own distance from `sides` ({place: `zone_sides`, its rate x near_open}). With `number`, only the zone
    pairs the game would make at those numbers: `min_trips` a day or more, the mean of the two directions."""
    N = np.zeros((n, n))
    for i, js in pairs.items():
        a = ci[i]
        xyz, g, draw = sides[i]
        there = [sides[j] for j in js]
        to_xyz, to_g, to_draw = (np.concatenate([t[c] for t in there]) for c in range(3))
        to = np.repeat(ci[js], [len(t[1]) for t in there])
        step = max(1, NEAR_BLOCK // len(to))
        for lo in range(0, len(g), step):
            at = slice(lo, lo + step)
            d = 2 * fit.W.R_KM * np.arcsin(np.sqrt(np.clip((1 - xyz[at] @ to_xyz.T) / 2, 0, 1)))
            curve = zones.ground(d, rule) * (1.0 - zones.handover(d, rule))
            out, back = g[at, None] * curve * to_draw, draw[at, None] * curve * to_g
            if number is not None:
                made = NEAR_ABROAD * (out * number[a, to] + back * number[to, a]) / 2 >= rule["min_trips"]
                out, back = out * made, back * made
            N[a] += np.bincount(to, out.sum(0), n)
            N[:, a] += np.bincount(to, back.sum(0), n)
    return N


def country_km(r5, n):
    """Km between every two countries' people-weighted centres (NaN for one with no people on the field)."""
    ok = (r5.country >= 0) & (r5.pop > 0)
    lon, lat = np.radians(r5.lon[ok]), np.radians(r5.lat[ok])
    xyz = np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)
    c = np.stack([np.bincount(r5.country[ok], r5.pop[ok] * x, n) for x in xyz], 1)
    size = np.linalg.norm(c, axis=1, keepdims=True)
    c = np.where(size > 0, c / np.where(size > 0, size, 1), np.nan)
    return 6371 * np.arccos(np.clip(c @ c.T, -1, 1))


class Inputs:
    """The market's legs with no border (nearby `Ug`, faraway `Ut`), unit trips and day-trip multiples and today's legs by
    country pair, income, people, land borders, closed borders and every figure, in legs a day of each origin's
    residents."""

    def __init__(self, m=None):
        t0 = time.monotonic()
        self.m = m = fit.Market() if m is None else m
        F = m.field()
        self.wf = wf = F.wf
        # a country's key: its ISO-2 code, else (Northern Cyprus, Somaliland) its ISO-3
        self.iso2 = [c["iso2"] or c["iso3"] for c in wf.countries]
        self.iso3 = [c.get("iso3") or c["iso2"] for c in wf.countries]
        self.of2 = {c: k for k, c in enumerate(self.iso2)}
        n = self.n = len(self.iso2)
        bd = borders.load()
        self.closed = np.array([[a != b and borders.national(a, b, bd) == 0.0 for b in self.iso2] for a in self.iso2])
        self.share = lift_share(np.minimum(np.array([c["gdp"] for c in wf.countries]) / F.rule["y_us"], 1.0))
        self.ci = np.array([self.of2[m.codes[c]] for c in m.c])
        self.near_open = np.array([float(m.rows[z].get("near_open", 0.0)) for z in m.ids])
        if not (self.near_open > 0).all():
            raise SystemExit(f"{(self.near_open <= 0).sum()} market rows have no near_open: run market_zones.py --rows")
        Fg, Ft, Un, self.M0, self.fx = field_legs(F, m, self.ci, self.closed, self.near_open)
        self.field_U = NEAR_ABROAD * Fg + Ft
        self.multiple = np.divide(self.field_U, Un, out=np.full((n, n), np.nan), where=Un > 0)
        self.tx = F.country_draw[self.ci]
        self.read_near()
        self.far_legs()
        self.Ug = self.Ug_far + m.day * near_trips(self.sides, self.near, self.ci, n, m.rule)
        self.U = NEAR_ABROAD * self.Ug + self.Ut
        self.nb = self.Ug + self.Ut
        log(f"trips with no border counted ({time.monotonic() - t0:.0f}s)")
        self.pp = np.bincount(self.ci, weights=m.pop, minlength=n)
        fieldpop = np.bincount(wf.r5.country[wf.r5.country >= 0], weights=wf.r5.pop[wf.r5.country >= 0], minlength=n)
        wb = np.array([c.get("wb_pop") or 0.0 for c in wf.countries])
        self.popA = np.where(wb > 0, wb, fieldpop)
        # figures are of every resident of A and all of B; the market's places hold these shares of them
        self.scale = np.where(self.popA > 0, self.pp / np.where(self.popA > 0, self.popA, 1), 0.0)
        self.land = np.zeros((n, n), bool)
        for k in border_table.land_pairs():
            a, b = k.split("|")
            if a in self.of2 and b in self.of2:
                self.land[self.of2[a], self.of2[b]] = self.land[self.of2[b], self.of2[a]] = True
        given = json.loads(TARGETS.read_text(encoding="utf8"))
        self.gtmd = self.read_gtmd()
        self.air = self.read_air()
        self.read_counts(given)
        self.hand = self.legs(self.pairs({k: r["visits"] for k, r in given["guesses"].items()}))
        want = (self.pp > 0)[:, None] & ~np.eye(n, dtype=bool) & ~self.land & np.isnan(self.gtmd_visits)
        similar, self.similar_to, self.similar_by = similar_pairs(self.gtmd_visits, self.land, country_km(wf.r5, n), want)
        self.similar = self.legs(similar)
        log(f"inputs read ({time.monotonic() - t0:.0f}s): {len(m.ids)} places, {n} countries, "
            f"{self.land.sum() // 2} land borders, {self.closed.sum() // 2} closed")

    def read_near(self):
        """The places under `near_km` of one in another country (`near`: {i: places j > i}) and their zones (`sides`)."""
        m, every = self.m, np.arange(len(self.ci))
        self.near = {}
        for i in every:
            js = every[(every > i) & (self.ci != self.ci[i]) & (m.km(i, every) < m.rule["near_km"])]
            if len(js):
                self.near[i] = js
        self.sides, t0 = {}, time.monotonic()
        need = sorted(set(self.near).union(*self.near.values()))
        for k, i in enumerate(need):
            xyz, g, a = zone_sides(shared_lock.read_json(zones.PACKS / f"{m.ids[i]}.market.json"), m.rule)
            self.sides[i] = xyz, g * self.near_open[i], a
            if k % 500 == 499:
                log(f"zone files near a border: {k + 1} of {len(need)} ({time.monotonic() - t0:.0f}s)")

    def place_legs(self, i, js, d):
        """(Nearby, faraway) legs a weekday with no border from place i's residents to places js abroad, `d` km away, at
        least `near_km`."""
        m, R = self.m, self.m.rule
        near = m.g[i] * self.near_open[i] * zones.ground(d, R) * (1.0 - zones.handover(d, R)) * m.a[js]
        return near, m.pop[i] * self.fx[i] * zones.far_curve(d, R) * m.ta[js] * self.tx[js]

    def far_legs(self):
        """Nearby (`Ug_far`) and faraway (`Ut`) legs with no border by country pair, between places at least `near_km`
        apart."""
        m, every = self.m, np.arange(len(self.ci))
        self.Ug_far, self.Ut = np.zeros((2, self.n, self.n))
        for i, a in enumerate(self.ci):
            d = m.km(i, every)
            js = every[(self.ci != a) & (d >= m.rule["near_km"])]
            for X, x in zip((self.Ug_far, self.Ut), self.place_legs(i, js, d[js])):
                X[a] += np.bincount(self.ci[js], x * m.day, self.n)

    def kept(self, number):
        """The unit trips that are left at the numbers `number` once the zone pairs under `min_trips` are out."""
        near = self.Ug_far + self.m.day * near_trips(self.sides, self.near, self.ci, self.n, self.m.rule, number)
        return NEAR_ABROAD * near + self.Ut

    def legs(self, visits):
        """Visits a year by A's residents to B as legs a day of the market's people to its part of B."""
        return visits * 2 / 365 * self.scale[:, None] * self.scale[None, :]

    def pairs(self, rows):
        """{"A>B": x} as an array, NaN elsewhere and where x is None."""
        X = np.full((self.n, self.n), np.nan)
        for k, x in rows.items():
            a, b = k.split(">")
            X[self.of2[a], self.of2[b]] = np.nan if x is None else x
        return X

    def read_gtmd(self):
        """GTMD 2.0's 2019 vflow (residents of A visiting B a year), its own figures only, as legs a day; and, for the
        flights' split alone (`gtmd_filled`), with a missing direction filled from its crossings: trips_s2[B, A] counts
        B's residents going and A's coming home. Territories GTMD lists apart and the field holds in their country
        (GTMD_FOLD) are added in."""
        of3 = {c: k for k, c in enumerate(self.iso3)}
        of3.update({a: of3[b] for a, b in GTMD_FOLD.items()})
        n = self.n
        v, s2 = np.full((n, n), np.nan), np.full((n, n), np.nan)
        add = lambda X, a, b, x: X.__setitem__((a, b), x if np.isnan(X[a, b]) else X[a, b] + x)
        with open(GTMD, encoding="utf8", newline="") as f:
            r = csv.reader(f)
            h = next(r)
            ix = {k: h.index(k) for k in ("year", "iso3code_i", "iso3code_j", "gtmd2_vflow_int", "gtmd2_trips_s2")}
            for row in r:
                if row[ix["year"]] != "2019":
                    continue
                a, b = of3.get(row[ix["iso3code_i"]]), of3.get(row[ix["iso3code_j"]])
                if a is None or b is None or a == b:
                    continue
                if row[ix["gtmd2_vflow_int"]]:
                    add(v, a, b, float(row[ix["gtmd2_vflow_int"]]))
                if row[ix["gtmd2_trips_s2"]]:
                    add(s2, a, b, float(row[ix["gtmd2_trips_s2"]]))
        fill = np.isnan(v) & np.isfinite(v.T) & np.isfinite(s2.T)
        self.gtmd_filled = np.where(fill, np.maximum(0.0, s2.T - v.T), v)
        self.gtmd_visits = np.where(v > 0, v, np.nan)
        return self.legs(self.gtmd_visits)

    def read_air(self):
        """FR24 legs a day by country pair / AIR_HIGH, split by GTMD's direction shares (else by people), less each
        end's connecting share: 1 - GTMD / air over its pairs with no land border."""
        fr = json.loads(found("flights/routes_fr24.json").read_text(encoding="utf8"))
        where = {k: self.wf.locate(lon, lat)[0] for k, (lon, lat, *_) in fr["airports"].items()}
        n = self.n
        A = np.zeros((n, n))
        for a, b, k, *_ in fr["routes"]:
            ca, cb = where.get(a, -1), where.get(b, -1)
            if ca >= 0 and cb >= 0 and ca != cb:
                A[ca, cb] += k / 365 / AIR_HIGH
                A[cb, ca] += k / 365 / AIR_HIGH
        real = np.nan_to_num(self.gtmd_filled) * 2 / 365
        tot = real + real.T
        far = ~self.land & ~np.eye(n, dtype=bool)
        air_far = (A * far).sum(1)
        gt_far = (tot * far).sum(1)
        tau = np.where(air_far >= AIR_HUB_MIN, np.clip(1 - gt_far / np.where(air_far > 0, air_far, 1), 0, 0.9), 0.0)
        self.tau = tau
        share = np.where(tot > 0, real / np.where(tot > 0, tot, 1),
                         self.popA[:, None] / (self.popA[:, None] + self.popA[None, :] + 1e-9))
        return A * share * (1 - tau)[:, None] * (1 - tau)[None, :] * self.scale[:, None] * self.scale[None, :]

    def read_counts(self, given):
        """The counts, on any pair: `night`, trips with a night away, border_targets.json's official ones, then its
        surveys' (StatCan, INEGI), then Eurostat's tour_dem_ttw 2019 (residents 15+, all purposes) over its reporters'
        share of people 15 and over; `night_src`, whose each is; `cap`, the official count of all visitors; `visitors`,
        those of them used as they stand."""
        official = given["official"]
        eurostat = self.pairs(self.read_eurostat(given["under15"]))
        survey = self.pairs({k: r["visits"] for k, r in given["overnight"].items()})
        stays = self.pairs({k: r["overnight"] for k, r in official.items() if r["kind"] == "overnight"})
        everyone = self.pairs({k: r["all_visitors"] for k, r in official.items()})
        first = lambda xs, last: np.select([np.isfinite(x) for x, _ in xs], [y for _, y in xs], last)
        self.night = self.legs(first([(x, x) for x in (stays, survey, eurostat)], np.nan))
        self.night_src = first([(stays, SRC["official"]), (survey, SRC["survey"])], SRC["eurostat"])
        self.cap = self.legs(everyone)
        self.visitors = self.legs(self.pairs({k: r["all_visitors"] for k, r in official.items() if r["kind"] == "all"}))

    def read_eurostat(self, under15):
        """{"A>B": overnight trips a year by residents of A of every age}."""
        d = json.loads(EUROSTAT.read_text(encoding="utf8"))
        dims = d["id"]
        stride = np.cumprod([1] + d["size"][::-1])[::-1][1:]
        cat = {k: d["dimension"][k]["category"]["index"] for k in dims}
        pick = {"freq": "A", "purpose": "TOTAL", "duration": "N_GE1", "unit": "NR", "time": "2019"}
        out = {}
        for geo, gi in cat["geo"].items():
            a = EUROSTAT_CODES.get(geo, geo)
            if a not in self.of2:
                continue
            for dest, di in cat["c_dest"].items():
                b = EUROSTAT_CODES.get(dest, dest)
                at = {**{k: cat[k][v] for k, v in pick.items()}, "geo": gi, "c_dest": di}
                x = d["value"].get(str(int(sum(at[k] * s for k, s in zip(dims, stride)))))
                if b in self.of2 and a != b and x is not None:
                    out[f"{a}>{b}"] = x / (1 - under15[a] / 100)
        return out


def fit_all(inp):
    """The game's numbers and the real ones, what set each and its target, with the survey pair floors (zero unless
    SURVEY_FLOORS), the unit trips the numbers were fitted on and each survey pair's trips, real and lifted."""
    T, src = targets(inp.nb, inp.multiple, inp.land, inp.closed, inp.gtmd, inp.night, inp.night_src, inp.cap, inp.visitors,
                     inp.similar, inp.air, inp.hand)
    met = ~np.eye(len(T), dtype=bool) & (inp.U > 0)     # a target needs legs to meet it with
    T, src = np.where(met, T, 0.0), np.where(met | (src == SRC["closed"]), src, SRC["none"])
    U = inp.U
    f, room = real_and_room(T, inp.nb, U)
    for k in range(CUT_ROUNDS):
        # the zone pairs too small to be made leave the unit trips, and the rest make up for them, which brings some back
        U = inp.kept(lifted(f, room, inp.share))
        U = np.where(U > 0, U, inp.U)
        f, room = real_and_room(T, inp.nb, U)
        log(f"fitted with the zone pairs too small to be made left out: {k + 1} of {CUT_ROUNDS}")
    real =survey_trips(inp, f)
    floors = survey_floors(real, f) if SURVEY_FLOORS else np.zeros_like(f)
    g = at_level(f, room, inp.share, floors)
    src = np.where(lifted(f, room, inp.share) < floors, SRC["survey-pair"], src)
    risen = survey_trips(inp, lifted(f, room, inp.share, floors))
    info = dict(U=U, room=room, floors=floors, survey=[(r[0], r[1], r[2], s[2]) for r, s in zip(real, risen)])
    return g, f, src, T, info


def pair_legs(inp, f, i, j):
    """Places i and j's trips both ways on the average day with the numbers f, as the game makes them."""
    m = inp.m
    a, b, d = inp.ci[i], inp.ci[j], m.km(i, np.array([j]))
    if d[0] < m.rule["near_km"]:
        i, j = min(i, j), max(i, j)
        N = NEAR_ABROAD * near_trips(inp.sides, {i: np.array([j])}, inp.ci, inp.n, m.rule, f)
        now = N[a, b] * f[a, b] + N[b, a] * f[b, a]
    else:
        unit = lambda x, y: NEAR_ABROAD * x[0] + y[0]
        now = unit(*inp.place_legs(i, np.array([j]), d)) * f[a, b] + unit(*inp.place_legs(j, np.array([i]), d)) * f[b, a]
    return now * m.average_day(m.tour(i), m.tour(j))


def survey_trips(inp, f):
    """Each international survey pair row: (id, its floor, its places' trips both ways with the numbers f, the two
    countries)."""
    out = []
    for r in survey_targets.pairs("international"):
        now = sum(pair_legs(inp, f, inp.m.at[x], inp.m.at[y]) for x in r["places"][0] for y in r["places"][1])
        out.append((r["id"], r["value"], now, tuple(inp.of2[c] for c in r["countries"])))
    return out


def survey_floors(rows, f):
    """The least number both ways of each survey pair's border that meets its floor: the real numbers times what
    meets it ((n, n), 0 elsewhere)."""
    floors = np.zeros_like(f)
    for _, value, now, (a, b) in rows:
        k = value / now if now > 0 else 0.0
        for p, q in ((a, b), (b, a)):
            floors[p, q] = max(floors[p, q], f[p, q] * k)
    return floors


def g3(x):
    return float(f"{float(x):.3g}")


def table(inp, g, f, src, T, info):
    """border_factors.json: every game country's number to every other as the game uses it, its real one, its source, its
    target in legs a day per million residents where a figure set it, and the level's numbers."""
    game = np.nonzero(inp.pp > 0)[0]
    factors, fitted, sources, aims, floors = {}, {}, {}, {}, {}
    for a in game:
        for b in game:
            if a == b:
                continue
            k = f"{inp.iso2[a]}>{inp.iso2[b]}"
            factors[k], fitted[k], sources[k] = g3(g[a, b]), g3(f[a, b]), SOURCES[src[a, b]]
            if T[a, b] > 0:
                aims[k] = g3(T[a, b] / inp.pp[a] * 1e6)
            if info["floors"][a, b] > 0:
                floors[k] = g3(info["floors"][a, b])
    return {"note": "T-6845, T-7798: one number per directed country pair (residents of A to B), written by "
                    "border_fit.py (its doc has the rules). `factors` are the game's; `fitted` the real ones (a "
                    "target over the pair's trips at number 1); each factor is `multiplier` x its real one "
                    "lifted `lift` x A's income (over the US's, at most 1) ^ `lift_power` of the way toward no border "
                    "and held to at least `floors` (survey pair floors, when on). A closed border's real one is 0, unless "
                    "set by hand. Targets are legs a day per million residents of A to B's places in the game, for pairs a "
                    "figure set. A country with no place in the game has no number.",
            "lift": LIFT, "lift_power": LIFT_POWER, "multiplier": MULTIPLIER,
            "factors": factors, "fitted": fitted, "floors": floors, "sources": sources, "targets": aims}


def today_from_rows(inp):
    """Today's legs abroad a day by country pair as the game makes them, place to place from the market rows: what the
    fit's own today (`M0`, on the field) is checked against."""
    m, P = inp.m, np.zeros((inp.n, inp.n))
    base, t0 = m.scenario(), time.monotonic()
    for i, a in enumerate(inp.ci):
        js, _, home, legs, _ = base.legs(i)
        P[a] += np.bincount(inp.ci[js], np.where(home, 0.0, fit.whole(legs)), inp.n) * m.day
        if i % 500 == 499:
            log(f"place to place: {i + 1} of {len(inp.ci)} places ({time.monotonic() - t0:.0f}s)")
    return P


def report(inp, g, f, src, T, info, unknown=0):
    U, M0, pp, nb = info["U"], inp.M0, inp.pp, inp.nb
    off = ~np.eye(inp.n, dtype=bool)
    game = pp > 0
    G = off & game[:, None] & game
    number = lifted(f, info["room"], inp.share, info["floors"])
    before = number * U          # her 12-25: totals are read before the last step
    pair = lambda k: tuple(inp.of2[c] for c in k.replace(">", " ").split())
    name = lambda a, b: f"{inp.iso2[a]}>{inp.iso2[b]}"
    num = lambda x: f"{x:,.0f}" if np.isfinite(x) else "none"
    by_size = lambda sel, X: sorted(map(tuple, np.argwhere(sel & G)), key=lambda q: -X[q])
    counted = np.isin(src, [SRC[k] for k in ("official", "survey", "eurostat")])

    def why(a, b):
        s = SOURCES[src[a, b]]
        if counted[a, b]:
            s += f" x {inp.multiple[a, b]:.2f}"
            held = min(inp.night[a, b] * inp.multiple[a, b], np.nan_to_num(inp.cap[a, b], nan=np.inf))
            if held < inp.night[a, b]:
                s += ", held up at the count"
            elif held == inp.cap[a, b]:
                s += ", held to the count of all visitors"
        elif s == "similar":
            s += f" {name(a, inp.similar_to[a, b])} x {inp.similar_by[a, b]:.2f}"
        if s.startswith(("gtmd", "similar")) and inp.land[a, b] | (s[0] == "s") and T[a, b] == nb[a, b]:
            s += ", held to no border"
        return s

    shares = sorted((inp.share[a], inp.iso2[a]) for a in np.nonzero(game)[0])
    log(f"lift {shares[0][0]:.2%} to {shares[-1][0]:.2%} of the way to no border, by origin: "
        + " ".join(f"{c} {s:.2%}" for s, c in shares))
    x = inp.multiple[counted & inp.land & G]
    log(f"day-trip multiples of the {len(x)} land pairs with an overnight count: {x.min():.2f} to {x.max():.2f}, median "
        f"{np.median(x):.2f}, quartiles {np.percentile(x, 25):.2f} to {np.percentile(x, 75):.2f}")
    log("every figure below is before the last step (the multiplier), which only the written table has")
    log("source: pairs, legs a day today, target, lifted")
    row = lambda k, sel: log(f"  {k:22s} {sel.sum():6d} " + " ".join(f"{X[sel].sum():12,.0f}" for X in (M0, T, before)))
    for k in SOURCES:
        for where, sel in ((", land", inp.land), (", no land", ~inp.land)):
            if (sel & G & (src == SRC[k])).any():
                row(k + where, sel & G & (src == SRC[k]))
    row("all", G)
    tot = lambda X: X[G].sum()
    log(f"world legs abroad a day: today {tot(M0):,.0f}, no border {tot(nb):,.0f}, targets {tot(T):,.0f}, lifted "
        f"{tot(before):,.0f} ({tot(before) / tot(M0) - 1:+.1%})")
    want = T + inp.share[:, None] * np.maximum(0.0, nb - T)
    aimed = G & (want > 0) & (inp.U > 0)
    log(f"pairs {aimed.sum()} at target + lift, worst {np.abs(before[aimed] / want[aimed] - 1).max():.2%}")
    made = number * inp.kept(number)
    miss = np.where(aimed, made - want, 0.0)
    apart = aimed & (np.abs(miss) > 0.01 * want)
    log(f"counted again with the zone pairs left out at the final numbers: {tot(made):,.0f}; pairs over 1% off "
        f"{apart.sum()}, {np.abs(miss[apart]).sum():,.0f} legs a day in all: "
        + ", ".join(f"{name(*q)} {want[q]:,.1f} made {made[q]:,.1f}" for q in by_size(apart, np.abs(miss))[:12]))
    more = number * inp.kept(g) - made
    log(f"the last step keeps some of them in the game: {tot(more):,.0f} a day more, before it, most: "
        + ", ".join(f"{name(*q)} {more[q]:,.0f} ({more[q] / made[q]:.1%})" for q in by_size(made > 0, more)[:8]))
    shut = (src == SRC["closed"]) & G
    log(f"closed borders {shut.sum()}: {before[shut].sum():,.0f} legs a day, targets {T[shut].sum():,.0f}")
    above = G & (T > nb) & (U > 0)
    log(f"pairs at or above no border (no lift; jumps at the border): {above.sum()}, {before[above].sum():,.0f} legs a "
        f"day, of them land {(above & inp.land).sum()}, {before[above & inp.land].sum():,.0f}")
    log("both ways, legs a day: today, target, lifted, no border")
    for p in BOTH_WAYS:
        a, b = pair(p)
        log(f"  {p}  " + "  ".join(num(X[a, b] + X[b, a]) for X in (M0, T, before, nb)))
    log("unit trips by zones and places, the same on the field, the zone pairs left out: into and out of a place, pairs")
    unit = lambda what, sel: log(f"  {what}  {inp.U[sel].sum():,.0f}  {inp.field_U[sel].sum():,.0f} "
                                 f"({inp.U[sel].sum() / max(inp.field_U[sel].sum(), 1e-9):.2f})  {1 - U[sel].sum() / max(inp.U[sel].sum(), 1e-9):.1%}")
    for c in SMALL:
        k = np.arange(inp.n) == inp.of2[c]
        unit(f"into {c}", G & k)
        unit(f"from {c}", G & k[:, None])
    for p in UNIT_PAIRS:
        unit(p, pair(p))
    log("partly built countries: share built, targets into it, the same at its whole size")
    for c in PARTLY_BUILT:
        b = inp.of2[c]
        log(f"  {c}  {inp.scale[b]:.2f}  {(T * G)[:, b].sum():,.0f}  {(T * G)[:, b].sum() / max(inp.scale[b], 1e-9):,.0f}")
    log("countries with no number (no place in the rows): " + " ".join(np.array(inp.iso2)[~game]))
    lone = G & (inp.U <= 0)
    log(f"pairs with a number and no trips to set it by: {lone.sum()} " + " ".join(name(*q) for q in np.argwhere(lone)[:40]))
    log("official counts: pair, kind, year, read, all visitors, overnight, no border, today, target, lifted")
    for k, r in json.loads(TARGETS.read_text(encoding="utf8"))["official"].items():
        q = tuple(inp.of2[c] for c in k.split(">"))
        cells = [inp.cap[q], inp.night[q], nb[q], M0[q], T[q], before[q]]
        log(f"  {k}  {r['kind']}  {r['year']}  {r['read']}  " + "  ".join(num(x) for x in cells) + f"  ({why(*q)})")
    for what, k in (("similar pairs", "similar"), ("pairs flights set", "air")):
        log(f"biggest {what}: " + ", ".join(f"{name(*q)} {T[q]:,.0f} ({why(*q)})" for q in by_size(src == SRC[k], T)[:15]))
    for rid, v, now1, now in info["survey"]:
        log(f"  survey pair {rid}: floor {v:,.0f}; real {now1:,.0f}, lifted {now:,.0f} ({now / v:.0%} of the floor)"
            + ("" if SURVEY_FLOORS else ", a check only"))
    P = today_from_rows(inp)
    log(f"today's place to place, from the rows: {tot(P):,.0f} (the field's is {tot(M0) / tot(P) - 1:+.1%})")
    lost = G & (U <= 0) & ((P > 0) | (np.fmax(np.nan_to_num(inp.gtmd), inp.air) > 0))
    log(f"pairs with trips or a real figure and no unit legs: {lost.sum()}, {P[lost].sum():,.0f} legs a day today "
        + " ".join(name(*q) for q in np.argwhere(lost)[:40]))
    log("small places' biggest pairs, legs a day: today from the rows, today on the field, no border, lifted")
    for c in SMALL:
        k = inp.of2[c]
        log(f"  {c}: the rows' over the field's, into it {P[:, k].sum() / max((M0 * G)[:, k].sum(), 1e-9):.2f}, from it "
            f"{P[k].sum() / max((M0 * G)[k].sum(), 1e-9):.2f}")
        for q in [(a, k) for a in np.argsort(-P[:, k])[:6]] + [(k, b) for b in np.argsort(-P[k])[:6]]:
            log(f"    {name(*q)}  {P[q]:9,.0f}  {M0[q]:9,.0f}  {nb[q]:9,.0f}  {before[q]:9,.0f}")
    log("pairs, legs a day: today, lifted, target, GTMD, overnight count, no border (what set the target)")
    for q in [pair(p) for p in REPORT_PAIRS] + by_size(inp.land, before)[:30]:
        log(f"  {name(*q)}  " + "  ".join(num(X[q]) for X in (M0, before, T, inp.gtmd, inp.night, nb)) + f"  ({why(*q)})")
    log("origin: legs abroad a day today, lifted (lifted over today); a person a year today, target, lifted, GTMD; top "
        "destinations")
    for c in "NL FR GB NO US JP CN IN EG DE ES IT PL RS ME AL ID BD BR MX CA KR RU TR IR SG MY NG ZA SY JO LB".split():
        a = inp.of2[c]
        if not game[a]:
            continue
        x, t, y = ((X[a] * G[a]).sum() for X in (M0, T, before))
        year = lambda v: f"{v / pp[a] * 365:6.2f}"
        top = np.argsort(-before[a] * G[a])[:4]
        log(f"  {c}  {x:9,.0f}  {y:9,.0f} ({y / max(x, 1e-9):.2f})  {year(x)}  {year(t)}  {year(y)}  "
            f"{np.nansum(inp.gtmd_visits[a]) * 2 / inp.popA[a]:6.2f}  "
            + " ".join(f"{inp.iso2[k]}:{before[a, k] / max(y, 1e-9):.0%}({SOURCES[src[a, k]]})" for k in top))
    if unknown:
        log(f"\nthe {unknown} pairs with the most trips and no figure: legs a day today, lifted, no border")
        for q in by_size(src == SRC["none"], before)[:unknown]:
            log(f"  {name(*q)}  {M0[q]:,.0f}  {before[q]:,.0f}  {nb[q]:,.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--rows", type=Path)
    ap.add_argument("--unknown", type=int, default=0)
    args = ap.parse_args()
    inp = Inputs(fit.Market(rows=json.loads(args.rows.read_text(encoding="utf8"))) if args.rows else None)
    g, f, src, T, info = fit_all(inp)
    report(inp, g, f, src, T, info, args.unknown)
    if not args.dry:
        OUT.write_text(json.dumps(table(inp, g, f, src, T, info), indent=0, sort_keys=True) + "\n", encoding="utf8")
        log(f"wrote {OUT.name}: {OUT.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
