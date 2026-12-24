"""T-6845 (T-6730 L1): one long-trip factor per directed country pair, fitted to trips abroad, in border_factors.json.

    venv/Scripts/python.exe trainworld/pipeline/border_fit.py              fit and write border_factors.json (about 3 min)
    venv/Scripts/python.exe trainworld/pipeline/border_fit.py --dry        fit and print, write nothing
    venv/Scripts/python.exe trainworld/pipeline/border_fit.py --unknown N  also list, for the hand table, the N pairs with
                                                                          the most trips that no figure fits (rule 5)
                                                                          and the N with a figure ODD x their origin's median

A border's long trips are its factor times what would cross it with no border: the unit legs U[A, B], residents of A's
places to B on the average day at factor 1 (ground legs Ug plus far legs Ut), each place's budget shared over every cell
of the world with no border weight. A factor so moves its own pair's trips only, and trips at home stay as they are. A
pair's real factor is its target / U, the target being the first that applies (notes/T-6730-plan.md), all in legs a day
of A's residents to B:
  1. her hand table (border_targets.json `guesses`): a written guess
  2. a land border (touching outlines or a fixed link, border_table.land_pairs): the smaller of GTMD and its overnight trips (border_targets.json `overnight`, then Eurostat
     tour_dem_ttw) x the origin's home ratio, the game's long trips at home over the country's surveyed overnight trips
     at home; GTMD x the land share where the overnight figure or the home ratio is missing, the share being the median
     of that smaller over GTMD where both are known (GTMD's same-day visits hold hops under 25 km)
  3. GTMD 2.0 (2019) on pairs with no land border, a missing direction filled from its crossings
  4. the air floor on pairs with no land border: FR24 by country pair / 1.3, split by GTMD's direction shares, less each
     end's connecting share
  5. no figure: the origin's median x the destination's inbound median / the world median, at most 1
The medians are of the factors fitted to GTMD and air (rules 3 and 4), weighted by unit legs, so each is about the
origin's (or destination's) trips over its unit legs.

The level abroad is applied after the fit, in `at_level`, the one place: every pair rises a share of the way from its
real factor toward no border, the origin's level (kR on ground legs, kT on far ones) for its own mix of legs, the share
being LIFT x the origin's income ^ LIFT_POWER; then every pair is multiplied by MULTIPLIER. A real figure above no
border gets no lift (her 12-17: keep the jumps at the border). A closed border (borders.json commute factor 0) takes
CLOSED of its open target and lift unless rule 1 sets the target. Its commutes and outings stay 0.
The international survey pair floors (London-Paris and five more) are checks: the run reports each one's trips. With
SURVEY_FLOORS on they raise both ways of their border until met, stored as the least factor the border may take.
The fit reads the field as it is, so a change to the far weights (L2's visitors) or to the domestic ground levels is
followed by running this again before the pass.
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
# No border's far level, T-6732's fitted ones. Its own numbers, not the registry rule's: holding a country's trips at home
# back (T-7600) must not move its trips abroad.
FAR_LEVEL = {"US": 2.001, "JP": 1.833}
FAR_OPEN_AREA, FAR_DEFAULT = 3.899, 1.917
SURVEY_FLOORS = False  # orchestrator 12-17, while her answer is open: city pair floors are checks and lift no border
AIR_HIGH = 1.3      # FR24's May weekend sample against ONS (research/trips-abroad-by-border.md)
AIR_HUB_MIN = 1000  # legs a day abroad by air before a country's connecting share is read
ODD = 30            # --unknown also lists figures this many times their origin's median, for the hand table
EUROSTAT_CODES = {"EL": "GR", "UK": "GB"}
GTMD_FOLD = {"BES": "NLD", "CCK": "AUS", "CXR": "AUS", "GLP": "FRA", "GUF": "FRA", "MTQ": "FRA", "REU": "FRA",
             "SJM": "NOR"}
# a factor's rule; FITTED are those whose real factor is its target / U
SOURCES = ["hand", "closed", "survey", "eurostat", "gtmd", "gtmd-crossings", "land", "air", "default", "survey-pair"]
FITTED = ("hand", "closed", "survey", "eurostat", "gtmd", "gtmd-crossings", "land", "air")
SRC = {k: n for n, k in enumerate(SOURCES)}
REPORT_PAIRS = ("DE>SE FR>ES ES>FR JP>CN CN>JP DE>AT RS>DE EG>LY US>CA CA>US MX>US DK>SE SE>DK GB>FR FR>GB KP>CN IN>PK "
                "BD>CN EG>JP").split()
SMALL = "HK MO LU BH".split()  # places whose coarse field cell is a neighbour's, listed in the report


def found(rel):
    return next(r / rel for r in ROOT.parents if (r / rel).exists())


def log(*a):
    print(*a, flush=True)


def wmed(x, w):
    """The weighted median of x (NaN for none)."""
    ok = np.isfinite(x) & (w > 0)
    if not ok.any():
        return np.nan
    x, w = x[ok], w[ok]
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, cw[-1] / 2)])


# --- the rules, on country x country arrays (test_border_fit.py feeds small ones) ---

def land_targets(gtmd, overnight, home):
    """Rule 2 on land pairs (NaN where neither figure is known): (target, set by the overnight figure, capped at GTMD,
    land share). Overnight trips x the origin's home ratio stand for all its long trips over the border; GTMD caps
    them, as its visitors count every crossing."""
    night = overnight * home[:, None]
    both = np.isfinite(night) & np.isfinite(gtmd) & (gtmd > 0)
    share = float(np.median(np.fmin(night, gtmd)[both] / gtmd[both])) if both.any() else 1.0
    T = np.where(np.isfinite(night), np.fmin(night, gtmd), gtmd * share)
    capped = np.isfinite(night) & (gtmd <= night)
    return T, np.isfinite(night) & ~capped, capped, share


def rules(U, land, closed, gtmd, crossings, air, overnight, overnight_src, home, hand):
    """(real factors, source index, target, info) per directed pair from its unit legs U and its figures, every figure
    in legs a day scaled to the people U counts: gtmd (NaN where none; `crossings` marks a direction filled from them),
    air (0 where none), overnight (NaN where none, `overnight_src` its source index), home (each origin's home ratio,
    NaN where none), hand (NaN where none). Missing unit legs leave rule 5 in place for direct place pairs."""
    n = len(U)
    off = ~np.eye(n, dtype=bool)
    live = off & (U > 0)
    per = lambda T: np.where(live & np.isfinite(T) & (T >= 0), T / np.where(U > 0, U, 1), np.nan)
    far = off & ~land
    # rules 3 and 4: GTMD, lifted to the air floor
    g_far = np.where(far, gtmd, np.nan)
    a_far = np.where(far & (air > 0), air, np.nan)
    by_air = np.isfinite(a_far) & ~(np.nan_to_num(g_far) >= a_far)
    T_far = np.where(by_air, a_far, g_far)
    f_far = per(T_far)
    fitted_far = np.isfinite(f_far)
    w = np.where(fitted_far, U, 0.0)
    world = wmed(f_far.ravel(), w.ravel())
    med_o = np.array([wmed(f_far[a], w[a]) for a in range(n)])
    med_o = np.where(np.isfinite(med_o), med_o, world)
    med_i = np.array([wmed(f_far[:, b], w[:, b]) for b in range(n)])
    med_i = np.where(np.isfinite(med_i), med_i, world)
    # rule 2
    T_land, by_night, capped, share = land_targets(np.where(land, gtmd, np.nan), np.where(land, overnight, np.nan),
                                                   home)
    f_land = per(T_land)
    fitted_land = np.isfinite(f_land)
    f = np.zeros((n, n))
    src = np.full((n, n), SRC["default"])
    T = np.full((n, n), np.nan)
    # lowest priority first, each rule overwriting the ones it beats
    # a destination's inbound median only lowers it: a tiny place's few inbound figures are its own ties (Danes to
    # the Faroes), not a pull every origin shares
    default = med_o[:, None] * np.minimum(1.0, med_i / world)[None, :]
    f[off] = default[off]
    f[fitted_far], T[fitted_far] = f_far[fitted_far], T_far[fitted_far]
    src[fitted_far & ~by_air] = SRC["gtmd"]
    src[fitted_far & ~by_air & crossings] = SRC["gtmd-crossings"]
    src[fitted_far & by_air] = SRC["air"]
    f[fitted_land], T[fitted_land] = f_land[fitted_land], T_land[fitted_land]
    src[fitted_land] = np.where(by_night, overnight_src, np.where(capped, SRC["gtmd"], SRC["land"]))[fitted_land]
    src[fitted_land & capped & crossings] = SRC["gtmd-crossings"]
    src[closed] = SRC["closed"]
    T[closed] *= CLOSED
    f_hand = per(hand)
    by_hand = np.isfinite(f_hand)
    f[by_hand], T[by_hand], src[by_hand] = f_hand[by_hand], hand[by_hand], SRC["hand"]
    return f, src, T, dict(world=world, med_o=med_o, med_i=med_i, land_share=share)


def far_levels(iso2, open_area):
    """Each country's far level with no border (kT)."""
    return np.array([FAR_OPEN_AREA if c in open_area else FAR_LEVEL.get(c, FAR_DEFAULT) for c in iso2])


def lift_share(income):
    """The share of its room each origin's pairs rise, from its income over the US's (at most 1)."""
    return LIFT * income ** LIFT_POWER


def lift_room(f, Ug, Ut, kR, kT):
    """How far each pair's factor may rise toward no border: the origin's level for the pair's mix of ground and far
    unit legs (kR x Ug + kT x Ut over U) less its real factor, never below 0."""
    U = Ug + Ut
    k_eff = np.divide(kR[:, None] * Ug + kT[:, None] * Ut, U,
                      out=np.broadcast_to(kT[:, None], U.shape).astype(float), where=U > 0)
    room = np.maximum(0.0, k_eff - f)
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
    """(Ug, Ut, M0, world) at field level, from each place's centre: the ground and far unit legs by country pair,
    today's legs by country pair (today's normalisers and border weight, 0 over a closed border, at the levels kR and
    kT at home), and each place's two normalisers over the sums with no border, which turn its rates today into rates
    abroad."""
    n, t0 = len(closed), time.monotonic()
    Ug, Ut, M0, world = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n)), np.zeros((len(ci), 2))
    for i, a in enumerate(ci):
        at = m.lon[i], m.lat[i], a, m.inc[i]
        now = F.normalisers(*at)
        *free, gp, tp = F.trip_terms(*at)
        world[i] = [x / y if y > 0 else 0.0 for x, y in zip(now, free)]
        g, t = m.g[i] * gp[:n] * m.day, m.t[i] * tp[:n] * m.day   # the last bin is the cells with no country
        Ug[a] += g * world[i, 0]
        Ut[a] += t * world[i, 1]
        border = np.where(closed[a], 0.0, F.border_weights(a, m.inc[i]))
        today = border * (g + t)
        today[a] = kR[a] * g[a] + kT[a] * t[a]
        M0[a] += today
        if i % 500 == 499:
            log(f"unit legs: {i + 1} of {len(ci)} places ({time.monotonic() - t0:.0f}s)")
    return Ug, Ut, M0, world


class Inputs:
    """The market's unit legs (ground and far apart) and today's legs by country pair (`unit_legs`), the levels, income,
    people, land borders, closed borders, the home ratios and every figure, in legs a day of each origin's residents."""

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
        dflt = R.get("domestic", [1.0, 1.0])
        byc = R.get("domestic_by_country", {})
        self.kR = np.array([byc.get(c, dflt)[0] for c in self.iso2])
        self.kT = far_levels(self.iso2, R["open_area"])
        self.share = lift_share(np.minimum(np.array([c["gdp"] for c in wf.countries]) / F.rule["y_us"], 1.0))
        self.ci = np.array([self.of2[m.codes[c]] for c in m.c])
        self.Ug, self.Ut, self.M0, self.world = unit_legs(F, m, self.ci, self.closed, self.kR, self.kT)
        self.U = self.Ug + self.Ut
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
        self.gtmd, self.crossings = self.read_gtmd()
        self.air = self.read_air()
        self.overnight, self.overnight_src, self.home = self.read_overnight()
        self.hand, self.why = self.read_hand()
        log(f"inputs read ({time.monotonic() - t0:.0f}s): {len(m.ids)} places, {n} countries, "
            f"{self.land.sum() // 2} land borders, {self.closed.sum() // 2} closed")

    def legs(self, visits):
        """Visits a year by A's residents to B as legs a day of the market's people."""
        return visits * 2 / 365 * self.scale[:, None]

    def read_gtmd(self):
        """GTMD 2.0's 2019 vflow (residents of A visiting B a year), a missing direction filled from its crossings:
        trips_s2[B, A] counts B's residents going and A's coming home. Territories GTMD lists apart and the field
        holds in their country (GTMD_FOLD) are added in."""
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
        vf = v.copy()
        vf[fill] = np.maximum(0.0, s2.T[fill] - v.T[fill])
        self.gtmd_visits = vf
        return self.legs(vf), fill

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
        real = np.nan_to_num(self.gtmd_visits) * 2 / 365
        tot = real + real.T
        far = ~self.land & ~np.eye(n, dtype=bool)
        air_far = (A * far).sum(1)
        gt_far = (tot * far).sum(1)
        tau = np.where(air_far >= AIR_HUB_MIN, np.clip(1 - gt_far / np.where(air_far > 0, air_far, 1), 0, 0.9), 0.0)
        self.tau = tau
        share = np.where(tot > 0, real / np.where(tot > 0, tot, 1),
                         self.popA[:, None] / (self.popA[:, None] + self.popA[None, :] + 1e-9))
        return A * share * (1 - tau)[:, None] * (1 - tau)[None, :] * self.scale[:, None]

    def read_overnight(self):
        """Overnight trips on land borders, border_targets.json `overnight` (StatCan, INEGI) then Eurostat's
        tour_dem_ttw 2019 (residents 15+, all purposes, one night or more) for its reporting countries; and each
        origin's home ratio, the game's long trips at home a resident a year over Eurostat's overnight trips at home
        (NaN where Eurostat has none)."""
        n = self.n
        visits, src = np.full((n, n), np.nan), np.full((n, n), SRC["eurostat"])
        home = np.full(n, np.nan)
        d = json.loads(EUROSTAT.read_text(encoding="utf8"))
        dims = d["id"]
        stride = np.cumprod([1] + d["size"][::-1])[::-1][1:]
        cat = {k: d["dimension"][k]["category"]["index"] for k in dims}
        values = d["value"]
        pick = {"freq": "A", "purpose": "TOTAL", "duration": "N_GE1", "unit": "NR", "time": "2019"}

        def value(gi, di):
            at = {**{k: cat[k][v] for k, v in pick.items()}, "geo": gi, "c_dest": di}
            flat = int(sum(at[k] * s for k, s in zip(dims, stride)))
            x = values.get(str(flat)) if isinstance(values, dict) else values[flat]
            return None if x is None else float(x)

        for geo, gi in cat["geo"].items():
            a = self.of2.get(EUROSTAT_CODES.get(geo, geo))
            if a is None:
                continue
            dom = value(gi, cat["c_dest"]["DOM"])
            if dom and self.pp[a] > 0:
                home[a] = (self.M0[a, a] / 2 * 365 / self.pp[a]) / (dom / self.popA[a])
            for dest, di in cat["c_dest"].items():
                b = self.of2.get(EUROSTAT_CODES.get(dest, dest))
                if b is None or a == b or not self.land[a, b]:
                    continue
                x = value(gi, di)
                if x is not None:
                    visits[a, b] = x
        for k, row in json.loads(TARGETS.read_text(encoding="utf8"))["overnight"].items():
            a, b = (self.of2[c] for c in k.split(">"))
            visits[a, b], src[a, b] = row["visits"], SRC["survey"]
        return self.legs(visits), src, home

    def read_hand(self):
        """Her hand table: a guess in visits a year, with its reason."""
        n = self.n
        visits, why = np.full((n, n), np.nan), {}
        for k, row in json.loads(TARGETS.read_text(encoding="utf8"))["guesses"].items():
            a, b = (self.of2[c] for c in k.split(">"))
            visits[a, b] = row["visits"]
            why[k] = row["why"]
        return self.legs(visits), why


def fit_all(inp):
    """The game's factors and the real ones (rules 1-5 on the inputs), with the survey pair floors (zero unless
    SURVEY_FLOORS), each survey pair's trips at both, and the factors with every border open."""
    f0, src, T, info = rules(inp.U, inp.land, inp.closed, inp.gtmd, inp.crossings, inp.air, inp.overnight,
                             inp.overnight_src, inp.home, inp.hand)
    room0 = lift_room(f0, inp.Ug, inp.Ut, inp.kR, inp.kT)
    f, room = closed_share(f0, room0, src == SRC["closed"])
    real = survey_trips(inp, f)
    floors = survey_floors(real, f) if SURVEY_FLOORS else np.zeros_like(f)
    g = at_level(f, room, inp.share, floors)
    src = np.where(at_level(f, room, inp.share) < floors, SRC["survey-pair"], src)
    info.update(room=room, floors=floors, opened=at_level(f0, room0, inp.share),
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
    factors, fitted, sources, targets, floors = {}, {}, {}, {}, {}
    for a in game:
        for b in range(inp.n):
            if a == b:
                continue
            k = f"{inp.iso2[a]}>{inp.iso2[b]}"
            factors[k], fitted[k], sources[k] = g3(g[a, b]), g3(f[a, b]), SOURCES[src[a, b]]
            if np.isfinite(T[a, b]):
                targets[k] = g3(T[a, b] / inp.pp[a] * 1e6)
            if info["floors"][a, b] > 0:
                floors[k] = g3(info["floors"][a, b])
    return {"note": "T-6845: one long-trip factor per directed country pair (residents of A to B), written by "
                    "border_fit.py (its doc has the rules). `factors` are the game's; `fitted` the real ones (a "
                    "target over the market's unit legs with no border); each factor is `multiplier` x its real one "
                    "lifted `lift` x A's income (over the US's, at most 1) ^ `lift_power` of the way toward no border, "
                    "a closed border a tenth of that (its real one a tenth of open too, unless set by hand), then at "
                    "least `floors` (survey pair floors, when on). Targets are legs a day per million residents of A, "
                    "for pairs a figure set.",
            "lift": LIFT, "lift_power": LIFT_POWER, "multiplier": MULTIPLIER, "land_share": g3(info["land_share"]),
            "factors": factors, "fitted": fitted, "floors": floors, "sources": sources, "targets": targets}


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
    U, M0, pp = inp.U, inp.M0, inp.pp
    n = inp.n
    off = ~np.eye(n, dtype=bool)
    game = pp > 0
    G = off & game[:, None]
    after, real1 = g * U, f * U
    shares = sorted((inp.share[a], inp.iso2[a]) for a in np.nonzero(game)[0])
    log(f"lift {shares[0][0]:.2%} to {shares[-1][0]:.2%} of the way to no border, by origin: "
        + " ".join(f"{c} {s:.2%}" for s, c in shares))
    log(f"multiplier {MULTIPLIER}; land share {info['land_share']:.3f} (overnight x home ratio, capped at GTMD, over "
        f"GTMD); world median factor {info['world']:.3g}")
    log("home ratios: " + " ".join(f"{inp.iso2[a]} {inp.home[a]:.1f}" for a in np.nonzero(np.isfinite(inp.home))[0]))
    log("source: pairs, legs a day today, real (level 1), after")
    for name in SOURCES:
        sel = (src == SRC[name]) & G
        log(f"  {name:15s} {sel.sum():6d} {M0[sel].sum():12,.0f} {real1[sel].sum():12,.0f} {after[sel].sum():12,.0f}")
    fitted = np.isin(src, [SRC[k] for k in FITTED]) & G & (U > 0) & np.isfinite(T) & (T > 0)
    want = MULTIPLIER * (T + inp.share[:, None] * info["room"] * U)
    err = np.abs(after[fitted] / want[fitted] - 1)
    log(f"pairs with a target {fitted.sum()}: after at {MULTIPLIER} x (target + lift) within 1%: {(err <= 0.01).sum()}, "
        f"worst {err.max():.2%}")
    shut = (src == SRC["closed"]) & G
    log(f"closed borders {shut.sum()}: {after[shut].sum():,.0f} legs a day after, {(info['opened'] * U)[shut].sum():,.0f} "
        "were they open")
    above = G & ~inp.closed & (U > 0) & (info["room"] == 0)
    log(f"pairs at or above no border (no lift; jumps at the border): {above.sum()}, {after[above].sum():,.0f} legs a "
        f"day, of them land {(above & inp.land).sum()}, {after[above & inp.land].sum():,.0f}")
    for rid, v, now1, now in info["survey"]:
        log(f"  survey pair {rid}: floor {v:,.0f}; real {now1:,.0f}, after {now:,.0f} ({now / v:.0%} of the floor)"
            + ("" if SURVEY_FLOORS else ", a check only"))
    tot = lambda X: (X * G).sum()
    log(f"world legs abroad a day: today {tot(M0):,.0f}, real {tot(real1):,.0f}, after {tot(after):,.0f}")
    P = place_legs(inp)
    log(f"today's place to place, from the rows: {tot(P):,.0f} (the field's is {tot(M0) / tot(P) - 1:+.1%})")
    lost = G & (P > 0) & (U <= 0)
    log(f"pairs the game sends trips over that have no unit legs: {lost.sum()}, {P[lost].sum():,.0f} legs a day "
        + " ".join(f"{inp.iso2[a]}>{inp.iso2[b]}" for a, b in np.argwhere(lost)[:40]))
    nb = inp.kR[:, None] * inp.Ug + inp.kT[:, None] * inp.Ut
    log("small places' biggest pairs, legs a day: today from the rows, today on the field, no border, after")
    for c in SMALL:
        k = inp.of2[c]
        log(f"  {c}: the rows' over the field's, into it {P[:, k].sum() / max((M0 * G)[:, k].sum(), 1e-9):.2f}, from it "
            f"{P[k].sum() / max((M0 * G)[k].sum(), 1e-9):.2f}")
        for a, b in [(a, k) for a in np.argsort(-P[:, k])[:6]] + [(k, b) for b in np.argsort(-P[k])[:6]]:
            log(f"    {inp.iso2[a]}>{inp.iso2[b]}  {P[a, b]:9,.0f}  {M0[a, b]:9,.0f}  {nb[a, b]:9,.0f}  {after[a, b]:9,.0f}")
    per_m = lambda X, a: X / pp[a] * 1e6
    log("pairs, legs a day per million residents of the origin: today, GTMD, target, no border, after (source); legs a "
        "day after")
    for p in REPORT_PAIRS:
        a, b = (inp.of2[c] for c in p.split(">"))
        gt = inp.gtmd_visits[a, b] * 2 / 365 / inp.popA[a] * 1e6
        log(f"  {p}  {per_m(M0[a, b], a):9,.0f}  {gt:9,.0f}  {per_m(real1[a, b], a):9,.0f}  {per_m(nb[a, b], a):9,.0f}  "
            f"{per_m(after[a, b], a):9,.0f}  ({SOURCES[src[a, b]]}); {after[a, b]:,.0f}")
    log("origin: legs abroad a day per million today, after, real (GTMD); top destinations after")
    for c in "US JP GB FR DE ES IT NL PL RS ME AL CN IN BR MX CA KR RU TR EG IR SG MY NG ZA".split():
        a = inp.of2[c]
        real = np.nansum(inp.gtmd_visits[a]) * 2 / 365 / inp.popA[a] * 1e6
        top = np.argsort(-after[a] * off[a])[:4]
        log(f"  {c}  {per_m((M0[a] * off[a]).sum(), a):9,.0f}  "
            f"{per_m((after[a] * off[a]).sum(), a):9,.0f}  {real:9,.0f}  "
            + " ".join(f"{inp.iso2[k]}:{after[a, k] / max((after[a] * off[a]).sum(), 1e-9):.0%}({SOURCES[src[a, k]]})" for k in top))
    if unknown:
        guess = (src == SRC["default"]) & G
        odd = np.isin(src, [SRC[k] for k in FITTED if k != "hand"]) & G & (f > ODD * info["med_o"][:, None])
        for what, sel in (("no figure", guess), (f"a figure over {ODD}x the origin's median", odd)):
            log(f"\nthe {unknown} pairs with the most trips and {what} (legs a day after; per million of the origin; "
                "GTMD per million where it has one)")
            order = np.argsort(-(after * sel).ravel())[:unknown]
            for x in order:
                a, b = divmod(int(x), n)
                gt = inp.gtmd_visits[a, b] * 2 / 365 / inp.popA[a] * 1e6
                log(f"  {inp.iso2[a]}>{inp.iso2[b]} {SOURCES[src[a, b]]:14s} {after[a, b]:10,.0f}  {per_m(after[a, b], a):9,.1f}  "
                    f"factor {f[a, b]:.3g} (x{f[a, b] / info['med_o'][a]:.1f} the origin's median)  GTMD {gt:,.1f}  "
                    f"today {per_m(M0[a, b], a):,.1f}")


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
