"""T-6845, T-7609 (T-6730): one long-trip factor per directed country pair, fitted to trips abroad, in border_factors.json.

    venv/Scripts/python.exe trainworld/pipeline/border_fit.py              fit and write border_factors.json (about 3 min)
    venv/Scripts/python.exe trainworld/pipeline/border_fit.py --dry        fit and print, write nothing
    venv/Scripts/python.exe trainworld/pipeline/border_fit.py --unknown N  also list, for the hand table, the N pairs with
                                                                          the most trips that no figure fits

A border's long trips are its factor times what would cross it with no border: the unit legs U[A, B], residents of A's
places to B on the average day at factor 1 (ground legs Ug plus far legs Ut), each place's budget shared over every cell
of the world with no border weight. A factor so moves its own pair's trips only, and trips at home stay as they are. A
pair's real factor is its target / U, the target being the first that applies (`targets`; why each: notes/T-6730-plan.md),
all in legs a day of A's residents to B:
  1. her hand table (border_targets.json `guesses`): a written guess
  2. an official count of the pair (border_targets.json `official`), overnight or of all visitors
  3. a survey's overnight count (border_targets.json `overnight`, then Eurostat tour_dem_ttw scaled up for children)
  4. GTMD 2.0's own 2019 figure for the direction, on a land border (touching outlines or a fixed link,
     border_table.land_pairs) at most the pair's legs with no border
  5. no land border: a similar pair's GTMD figure (`similar_pairs`), at most the pair's legs with no border
  6. none of these: 0, and the lift does the work
An overnight count is multiplied by the pair's day-trip multiple, its unit legs over those `overnight_share` puts on a
trip with a night away, held to the count of all visitors (GTMD's where no official one), never under the count itself.
Flights (FR24 by country pair / 1.3, split by GTMD's direction shares, less each end's connecting share) are a floor
under 2 to 6 where there is no land border.

The level abroad is applied after the fit, in `at_level`, the one place: every pair rises a share of the way from its
real factor toward no border, the origin's level (kR on ground legs, kT on far ones) for its own mix of legs, the share
being LIFT x the origin's income ^ LIFT_POWER; then every pair is multiplied by MULTIPLIER. A real figure above no
border gets no lift (her 12-17: keep the jumps at the border). A closed border (borders.json commute factor 0) takes
CLOSED of its open target and lift unless rule 1 sets the target. Its commutes and outings stay 0.
The international survey pair floors (London-Paris and five more) are checks: the run reports each one's trips. With
SURVEY_FLOORS on they raise both ways of their border until met, stored as the least factor the border may take.
The fit reads the field as it is, so a change to the far weights (L2's visitors) is followed by running this again
before the pass.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import border_table  # noqa: E402
import borders  # noqa: E402
import longtrip_fit as fit  # noqa: E402
import survey_targets  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "border_factors.json"
TARGETS = HERE / "border_targets.json"
GTMD = ROOT / "data/raw/gtmd2/GTMD2_trips.csv"
EUROSTAT = ROOT / "data/raw/eurostat/tour_dem_ttw_2019.json"
CLOSED = 0.1          # her 12-17: a closed border's long trips are "10% of what they would be otherwise"
# her 12-23: "a mild shift" with the origin's income, 0.07527 being what makes the world's lift a flat 5% of the way
LIFT, LIFT_POWER = 0.07527, 0.5
MULTIPLIER = 1.2      # her 12-23, on every pair, "just a final tune"
# No border's near and far levels, T-6732's fitted ones. Its own numbers, not the registry rule's: holding a country's
# trips at home back or replacing those levels (T-7600) must not move its trips abroad.
NEAR_LEVEL = {"US": 0.910, "JP": 0.802}
NEAR_OPEN_AREA, NEAR_DEFAULT = 1.149, 0.856
FAR_LEVEL = {"US": 2.001, "JP": 1.833}
FAR_OPEN_AREA, FAR_DEFAULT = 3.899, 1.917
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
# what set a pair's factor; "official" is an overnight count, "visitors" one of all visitors
SOURCES = ["hand", "closed", "official", "visitors", "survey", "eurostat", "gtmd", "similar", "air", "none", "survey-pair"]
SRC = {k: n for n, k in enumerate(SOURCES)}
REPORT_PAIRS = ("CA>US US>CA MX>US US>MX DE>AT AT>DE DE>NL FR>ES NL>AT DE>ES GB>FR SI>HR HR>SI TH>MY MY>TH SG>MY HK>CN "
                "CN>HK IN>CN IN>BD RU>CN AF>CN AR>BR BD>CN EG>JP JP>CN ZA>ZW MD>UA RS>ME CN>MO MO>CN GE>AM SA>BH GB>IE "
                "UA>PL EG>FR RS>DE SA>DE").split()
SMALL = "HK MO LU BH".split()  # places whose coarse field cell is a neighbour's, listed in the report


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


def targets(nb, multiple, land, gtmd, night, night_src, cap, visitors, similar, air, hand):
    """(target, source index) per directed pair, were every border open, every figure in legs a day scaled to the people
    the unit legs count and NaN where there is none: nb (legs with no border), multiple (the day-trip multiple), gtmd,
    night (an overnight count, `night_src` its source, `cap` the most its pair's trips may be), visitors (an official
    count of all visitors), similar, air, hand."""
    overnight = np.fmax(np.fmin(night * multiple, cap), night)
    rules = [("hand", np.isfinite(hand), hand),
             ("visitors", np.isfinite(visitors), visitors),
             (None, np.isfinite(night), overnight),
             ("gtmd", np.isfinite(gtmd), np.where(land, np.minimum(gtmd, nb), gtmd)),
             ("similar", ~land & np.isfinite(similar), np.minimum(similar, nb))]
    when = [w for _, w, _ in rules]
    T = np.select(when, [x for _, _, x in rules], 0.0)
    src = np.select(when, [night_src if k is None else SRC[k] for k, _, _ in rules], SRC["none"])
    flown = ~land & (src != SRC["hand"]) & (air > T)
    return np.where(flown, air, T), np.where(flown, SRC["air"], src)


def near_levels(iso2, open_area):
    """Each country's near level with no border (kR)."""
    return np.array([NEAR_OPEN_AREA if c in open_area else NEAR_LEVEL.get(c, NEAR_DEFAULT) for c in iso2])


def far_levels(iso2, open_area):
    """Each country's far level with no border (kT)."""
    return np.array([FAR_OPEN_AREA if c in open_area else FAR_LEVEL.get(c, FAR_DEFAULT) for c in iso2])


def lift_share(income):
    """The share of its room each origin's pairs rise, from its income over the US's (at most 1)."""
    return LIFT * income ** LIFT_POWER


def no_border(Ug, Ut, kR, kT):
    """Each pair's factor with no border: the origin's level for the pair's mix of ground and far unit legs (kR x Ug +
    kT x Ut over U)."""
    U = Ug + Ut
    return np.divide(kR[:, None] * Ug + kT[:, None] * Ut, U,
                     out=np.broadcast_to(kT[:, None], U.shape).astype(float), where=U > 0)


def lift_room(f, level):
    """How far each pair's factor may rise toward `level`, never below 0."""
    room = np.maximum(0.0, level - f)
    np.fill_diagonal(room, 0.0)
    return room


def closed_share(f, room, closed):
    """A closed border's real factor and room, CLOSED of what it would have open, so at any lift it carries CLOSED of
    the open border's trips."""
    k = np.where(closed, CLOSED, 1.0)
    return f * k, room * k


def at_level(f, room, share, floors=0.0):
    """The factors the game uses: MULTIPLIER x the real ones lifted each origin's `share` of their room, at least the
    survey pair floors'."""
    return np.maximum(MULTIPLIER * (f + share[:, None] * room), floors)


# --- the inputs ---

def unit_legs(F, m, ci, closed, kR, kT):
    """(Ug, Ut, Un, M0, world) at field level, from each place's centre: the ground and far unit legs by country pair,
    those of both that `overnight_share` puts on a trip with a night away, today's legs by country pair (today's
    normalisers and border weight, 0 over a closed border, at the levels kR and kT at home), and each place's two
    normalisers over the sums with no border, which turn its rates today into rates abroad."""
    n, t0 = len(closed), time.monotonic()
    Ug, Ut, Un, M0 = np.zeros((4, n, n))
    world = np.zeros((len(ci), 2))
    for i, a in enumerate(ci):
        at = m.lon[i], m.lat[i], a, m.inc[i]
        now = F.normalisers(*at)
        wg, wt, *parts = F.trip_terms(*at, overnight_share)
        world[i] = [x / y if y > 0 else 0.0 for x, y in zip(now, (wg, wt))]
        rates = np.array([m.g[i], m.t[i]] * 2) * m.day
        g, t, gn, tn = (r * x[:n] for r, x in zip(rates, parts))   # the last bin is the cells with no country
        Ug[a] += g * world[i, 0]
        Ut[a] += t * world[i, 1]
        Un[a] += gn * world[i, 0] + tn * world[i, 1]
        border = np.where(closed[a], 0.0, F.border_weights(a, m.inc[i]))
        today = border * (g + t)
        today[a] = kR[a] * g[a] + kT[a] * t[a]
        M0[a] += today
        if i % 500 == 499:
            log(f"unit legs: {i + 1} of {len(ci)} places ({time.monotonic() - t0:.0f}s)")
    return Ug, Ut, Un, M0, world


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
    """The market's unit legs (ground and far apart) and today's legs by country pair (`unit_legs`), the legs with no
    border and day-trip multiples, income, people, land borders, closed borders and every figure, in legs a day of each
    origin's residents."""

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
        R = m.rule
        bd = borders.load()
        self.closed = np.array([[a != b and borders.national(a, b, bd) == 0.0 for b in self.iso2] for a in self.iso2])
        kR = near_levels(self.iso2, R["open_area"])
        kT = far_levels(self.iso2, R["open_area"])
        self.share = lift_share(np.minimum(np.array([c["gdp"] for c in wf.countries]) / F.rule["y_us"], 1.0))
        self.ci = np.array([self.of2[m.codes[c]] for c in m.c])
        Ug, Ut, Un, self.M0, self.world = unit_legs(F, m, self.ci, self.closed, kR, kT)
        self.U = Ug + Ut
        self.level = no_border(Ug, Ut, kR, kT)
        self.nb = self.level * self.U
        self.multiple = np.divide(self.U, Un, out=np.full((n, n), np.nan), where=Un > 0)
        self.pp = np.bincount(self.ci, weights=m.pop, minlength=n)
        fieldpop = np.bincount(wf.r5.country[wf.r5.country >= 0], weights=wf.r5.pop[wf.r5.country >= 0], minlength=n)
        wb = np.array([c.get("wb_pop") or 0.0 for c in wf.countries])
        self.popA = np.where(wb > 0, wb, fieldpop)
        # targets are of every resident; the market's places hold pp of them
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

    def legs(self, visits):
        """Visits a year by A's residents to B as legs a day of the market's people."""
        return visits * 2 / 365 * self.scale[:, None]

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
        return A * share * (1 - tau)[:, None] * (1 - tau)[None, :] * self.scale[:, None]

    def read_counts(self, given):
        """The counts, on any pair: `night`, trips with a night away, border_targets.json's official ones, then its
        surveys' (StatCan, INEGI), then Eurostat's tour_dem_ttw 2019 (residents 15+, all purposes) over its reporters'
        share of people 15 and over; `night_src`, whose each is; `cap`, all visits: the official count of all visitors,
        else GTMD's own figure; `visitors`, the official counts of all visitors used as they stand."""
        official = given["official"]
        eurostat = self.pairs(self.read_eurostat(given["under15"]))
        survey = self.pairs({k: r["visits"] for k, r in given["overnight"].items()})
        stays = self.pairs({k: r["overnight"] for k, r in official.items() if r["kind"] == "overnight"})
        everyone = self.pairs({k: r["all_visitors"] for k, r in official.items()})
        first = lambda xs, last: np.select([np.isfinite(x) for x, _ in xs], [y for _, y in xs], last)
        self.night = self.legs(first([(x, x) for x in (stays, survey, eurostat)], np.nan))
        self.night_src = first([(stays, SRC["official"]), (survey, SRC["survey"])], SRC["eurostat"])
        self.cap = np.where(np.isfinite(everyone), self.legs(everyone), self.gtmd)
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
    """The game's factors and the real ones, what set each (a closed border's is "closed") and its target, with the
    survey pair floors (zero unless SURVEY_FLOORS), each survey pair's trips at both, and the factors with every border
    open."""
    T, src = targets(inp.nb, inp.multiple, inp.land, inp.gtmd, inp.night, inp.night_src, inp.cap, inp.visitors,
                     inp.similar, inp.air, inp.hand)
    met = ~np.eye(len(T), dtype=bool) & (inp.U > 0)     # a target needs legs to meet it with
    T, src = np.where(met, T, 0.0), np.where(met, src, SRC["none"])
    f0 = np.divide(T, inp.U, out=np.zeros_like(inp.U), where=met)
    room0 = lift_room(f0, inp.level)
    shut = inp.closed & (src != SRC["hand"])
    f, room = closed_share(f0, room0, shut)
    T, src = np.where(shut, CLOSED * T, T), np.where(shut, SRC["closed"], src)
    real = survey_trips(inp, f)
    floors = survey_floors(real, f) if SURVEY_FLOORS else np.zeros_like(f)
    g = at_level(f, room, inp.share, floors)
    src = np.where(at_level(f, room, inp.share) < floors, SRC["survey-pair"], src)
    info = dict(room=room, floors=floors, opened=at_level(f0, room0, inp.share),
                survey=[(r[0], r[1], r[2], s[2]) for r, s in zip(real, survey_trips(inp, g))])
    return g, f, src, T, info


def pair_legs(inp, f, i, j):
    """Places i and j's trips both ways on the average day with the factors f: each direction today's at the place's
    rates abroad, times the factor over today's border weight; a near pair its rows' near total times the same change."""
    m, R = inp.m, inp.m.rule
    d = m.km(i, np.array([j]))
    was, now = 0.0, 0.0
    for x, y in ((i, j), (j, i)):
        a, b = inp.ci[x], inp.ci[y]
        legs = lambda g, t: fit.whole(m.directed(R, x, np.array([y]), d, g, t))[0]
        old = borders.long_factor(R, inp.iso2[a], m.inc[x], inp.iso2[b])
        was += legs(m.g[x], m.t[x])
        now += legs(m.g[x] * inp.world[x, 0], m.t[x] * inp.world[x, 1]) * f[a, b] / old
    if d[0] < R["near_km"]:
        v = m.near[i].get(int(m.rows[m.ids[j]]["place"]))
        if v is None:
            v = m.near[j].get(int(m.rows[m.ids[i]]["place"]), 0.0)
        now = 2 * v * now / was if was > 0 else 0.0
    return now * m.average_day(m.tour(i), m.tour(j))


def survey_trips(inp, f):
    """Each international survey pair row: (id, its floor, its places' trips both ways with the factors f, the two
    countries)."""
    out = []
    for r in survey_targets.pairs("international"):
        now = sum(pair_legs(inp, f, inp.m.at[x], inp.m.at[y]) for x in r["places"][0] for y in r["places"][1])
        out.append((r["id"], r["value"], now, tuple(inp.of2[c] for c in r["countries"])))
    return out


def survey_floors(rows, f):
    """The least factor both ways of each survey pair's border that meets its floor: the real factors times what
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
    """border_factors.json: every game origin's factor to every field country as the game uses it, its real factor
    (level 1), its source, its target in legs a day per million residents where a figure set it, and the level's
    numbers."""
    game = np.nonzero(inp.pp > 0)[0]
    factors, fitted, sources, aims, floors = {}, {}, {}, {}, {}
    for a in game:
        for b in range(inp.n):
            if a == b:
                continue
            k = f"{inp.iso2[a]}>{inp.iso2[b]}"
            factors[k], fitted[k], sources[k] = g3(g[a, b]), g3(f[a, b]), SOURCES[src[a, b]]
            if T[a, b] > 0:
                aims[k] = g3(T[a, b] / inp.pp[a] * 1e6)
            if info["floors"][a, b] > 0:
                floors[k] = g3(info["floors"][a, b])
    return {"note": "T-6845: one long-trip factor per directed country pair (residents of A to B), written by "
                    "border_fit.py (its doc has the rules). `factors` are the game's; `fitted` the real ones (a "
                    "target over the market's unit legs with no border); each factor is `multiplier` x its real one "
                    "lifted `lift` x A's income (over the US's, at most 1) ^ `lift_power` of the way toward no border, "
                    "a closed border a tenth of that (its real one a tenth of open too, unless set by hand), then at "
                    "least `floors` (survey pair floors, when on). Targets are legs a day per million residents of A, "
                    "for pairs a figure set.",
            "lift": LIFT, "lift_power": LIFT_POWER, "multiplier": MULTIPLIER,
            "factors": factors, "fitted": fitted, "floors": floors, "sources": sources, "targets": aims}


def place_legs(inp):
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
    U, M0, pp, nb = inp.U, inp.M0, inp.pp, inp.nb
    off = ~np.eye(inp.n, dtype=bool)
    game = pp > 0
    G = off & game[:, None]
    after = g * U
    lifted = after / MULTIPLIER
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
                s += ", held to all visits"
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
    log("source: pairs, legs a day today, target, lifted, after the multiplier")
    row = lambda k, sel: log(f"  {k:22s} {sel.sum():6d} " + " ".join(f"{X[sel].sum():12,.0f}" for X in (M0, T, lifted, after)))
    for k in SOURCES:
        for where, sel in ((", land", inp.land), (", no land", ~inp.land)):
            if (sel & G & (src == SRC[k])).any():
                row(k + where, sel & G & (src == SRC[k]))
    row("all", G)
    tot = lambda X: X[G].sum()
    log(f"world legs abroad a day: today {tot(M0):,.0f}, targets {tot(T):,.0f}, lifted {tot(lifted):,.0f}, x {MULTIPLIER} "
        f"{tot(after):,.0f} ({tot(after) / tot(M0) - 1:+.1%})")
    want = MULTIPLIER * (T + inp.share[:, None] * info["room"] * U)
    aimed = G & (want > 0)
    log(f"pairs {aimed.sum()} at {MULTIPLIER} x (target + lift), worst {np.abs(after[aimed] / want[aimed] - 1).max():.2%}")
    shut = (src == SRC["closed"]) & G
    log(f"closed borders {shut.sum()}: {after[shut].sum():,.0f} legs a day after, {(info['opened'] * U)[shut].sum():,.0f} "
        "were they open")
    above = G & ~inp.closed & (U > 0) & (info["room"] == 0)
    log(f"pairs at or above no border (no lift; jumps at the border): {above.sum()}, {after[above].sum():,.0f} legs a "
        f"day, of them land {(above & inp.land).sum()}, {after[above & inp.land].sum():,.0f}")
    log("official counts: pair, kind, year, read, all visitors, overnight, no border, today, target, after")
    for k, r in json.loads(TARGETS.read_text(encoding="utf8"))["official"].items():
        q = tuple(inp.of2[c] for c in k.split(">"))
        cells = [inp.cap[q] if r["all_visitors"] else np.nan, inp.night[q], nb[q], M0[q], T[q], after[q]]
        log(f"  {k}  {r['kind']}  {r['year']}  {r['read']}  " + "  ".join(num(x) for x in cells) + f"  ({why(*q)})")
    for what, k in (("similar pairs", "similar"), ("pairs flights set", "air")):
        log(f"biggest {what}: " + ", ".join(f"{name(*q)} {T[q]:,.0f} ({why(*q)})" for q in by_size(src == SRC[k], T)[:15]))
    for rid, v, now1, now in info["survey"]:
        log(f"  survey pair {rid}: floor {v:,.0f}; real {now1:,.0f}, after {now:,.0f} ({now / v:.0%} of the floor)"
            + ("" if SURVEY_FLOORS else ", a check only"))
    P = place_legs(inp)
    log(f"today's place to place, from the rows: {tot(P):,.0f} (the field's is {tot(M0) / tot(P) - 1:+.1%})")
    lost = G & (U <= 0) & ((P > 0) | (np.fmax(np.nan_to_num(inp.gtmd), inp.air) > 0))
    log(f"pairs with trips or a real figure and no unit legs: {lost.sum()}, {P[lost].sum():,.0f} legs a day today "
        + " ".join(name(*q) for q in np.argwhere(lost)[:40]))
    log("small places' biggest pairs, legs a day: today from the rows, today on the field, no border, after")
    for c in SMALL:
        k = inp.of2[c]
        log(f"  {c}: the rows' over the field's, into it {P[:, k].sum() / max((M0 * G)[:, k].sum(), 1e-9):.2f}, from it "
            f"{P[k].sum() / max((M0 * G)[k].sum(), 1e-9):.2f}")
        for q in [(a, k) for a in np.argsort(-P[:, k])[:6]] + [(k, b) for b in np.argsort(-P[k])[:6]]:
            log(f"    {name(*q)}  {P[q]:9,.0f}  {M0[q]:9,.0f}  {nb[q]:9,.0f}  {after[q]:9,.0f}")
    log("pairs, legs a day: today, after, target, all visits, overnight count, no border (what set the target)")
    for q in [tuple(inp.of2[c] for c in p.split(">")) for p in REPORT_PAIRS] + by_size(inp.land, after)[:30]:
        log(f"  {name(*q)}  " + "  ".join(num(X[q]) for X in (M0, after, T, inp.cap, inp.night, nb)) + f"  ({why(*q)})")
    per_m = lambda x, a: x / pp[a] * 1e6
    log("origin: legs abroad a day today, after (after over today), per million residents today, after, GTMD; top "
        "destinations after")
    for c in "US JP GB FR DE ES IT NL PL RS ME AL CN IN ID BD BR MX CA KR RU TR EG IR SG MY NG ZA SY JO LB".split():
        a = inp.of2[c]
        x, y = (M0[a] * G[a]).sum(), (after[a] * G[a]).sum()
        top = np.argsort(-after[a] * G[a])[:4]
        log(f"  {c}  {x:9,.0f}  {y:9,.0f} ({y / max(x, 1e-9):.2f})  {per_m(x, a):9,.0f}  {per_m(y, a):9,.0f}  "
            f"{np.nansum(inp.gtmd_visits[a]) * 2 / 365 / inp.popA[a] * 1e6:9,.0f}  "
            + " ".join(f"{inp.iso2[k]}:{after[a, k] / max(y, 1e-9):.0%}({SOURCES[src[a, k]]})" for k in top))
    if unknown:
        log(f"\nthe {unknown} pairs with the most trips and no figure: legs a day today, after, no border")
        for q in by_size(src == SRC["none"], after)[:unknown]:
            log(f"  {name(*q)}  {M0[q]:,.0f}  {after[q]:,.0f}  {nb[q]:,.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--unknown", type=int, default=0)
    args = ap.parse_args()
    inp = Inputs()
    g, f, src, T, info = fit_all(inp)
    report(inp, g, f, src, T, info, args.unknown)
    if not args.dry:
        OUT.write_text(json.dumps(table(inp, g, f, src, T, info), indent=0, sort_keys=True) + "\n", encoding="utf8")
        log(f"wrote {OUT.name}: {OUT.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
