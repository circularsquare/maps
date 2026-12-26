"""T-377 (T-362 stage 3): each registered zone's part of the world market, and the registry's market rows.

    python pipeline/market_zones.py [id ...]     every registered zone, or only those named
    python pipeline/market_zones.py --air        only every zone file's airports (T-378), then the rows
    python pipeline/market_zones.py --rows       only the rows (after a zone left the registry)
    python pipeline/market_zones.py --parts [id ...]   only the land part fields (T-2213) into the zone files as they are
    python pipeline/market_zones.py --holidays [id ...]   only the holiday fields (T-6846) and `near_open` into the zone
                                                 files as they are (no rows): `hol` and `hol_sq` wherever they changed, the
                                                 sums only where made from another rooms file or list, so a stopped run
                                                 goes on where it was; with --full into every one
    ... --full    (with any of the others) every row worked out again, not only those a change reaches
    ... --workers N   the zone files over N processes (T-3244; about 1 GB each), the same files as one

Writes `data/packs/<id>.market.json` per zone (seconds each), then runs the sim crate's `market_pack`,
which adds up each zone's registry row and the trips between zones whose centres are under 250 km
apart, and merges them into app/src/game/registry.json (`place`, `country`, `market.rule` /
`market.places`) and the rows into app/src/game/market-rows.json (T-776, market_rows.py). A new zone
needs only its own file and this merge. Only the rows a changed, new or gone zone file can reach are
worked out again (T-929, `plan_rows`; data/work/market_rows.inputs.json records what each row was made
from); a change to the sources market_pack is built from (cargo's dep-info, simbin.build) or to the
market rule redoes them all.

A zone's file holds its endpoint sites (its pack's cells in 600 m squares of its own pack frame),
each site's parking for an arriving car and the people of its H3 r5 cell (the long-haul tail's
density, notes/T-376.md), its 6 km zones with their two normalisers against the world field (T-375:
ground and tail, constants in pipeline/longhaul.json), its `near_open` (T-7797), its holiday fields (T-6846,
`holiday_fields`), the commutes from it to other zones (its joint
gravity group's, from data/built/pairs/<group>.joint_commutes.json, T-463), the everyday outings from it
across zone lines (T-1175, from data/built/pairs/<unit>.cross_everyday.json), and (T-378) the airports its
people fly from with the zones each flies to directly. A pack with land parts (T-2213) gives its file
`site_part`, `zone_parts` (each 6 km zone's [part, share]) and its `parts` table.
"""
import contextlib
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np
import h3

sys.path.insert(0, str(Path(__file__).parent))
import built_dirs
from geom import unite
import world_field as W
from read_pack import load_pack
from build_city import R_EARTH
from intercity import park_by_cell
import market_rows
import shared_lock
import twpaths  # (on the path through shared_lock) the main checkout: an agent tree lacks flights/
import simbin
import borders
import holiday_places

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "app/src/game/registry.json"
PACKS = ROOT / "data/packs"
RULE = borders.load_longhaul()
# the commute factors across national borders, for the page (registry `market.national`: its zeros close a
# border to the market's long trips too); outside `market.rule`, whose hash redoes every row
BORDERS = borders.load()
# T-4683: the hand-listed pairs of zones' factors (border_pairs.json), for the page: a sandbox holds a pair's commutes at 1
# over the factor they were made at, which for these is not the country pair's
NAMED_PAIRS = {"|".join(sorted((p["a"], p["b"]))): p["factor"] for p in json.loads((Path(__file__).parent / "border_pairs.json").read_text(encoding="utf-8"))["pairs"]}
# T-3240: the long-trip pull, its constants and each place's excess (pipeline/market_pull.py)
PULL = json.loads((Path(__file__).parent / "market_pull.json").read_text(encoding="utf-8"))
if not PULL.get("on"):
    # off until the world rebuild turns it on: a pack built with it beside packs built without would mix two
    # markets (the registry's rule, its normalisers and its row's excess must all agree)
    PULL = {**PULL, "places": {}, "gamma": 0.0, "gamma_x": 0.0}
# T-3280: resort towns' visitors a year (pipeline/market_tourism.py); `beta` visits a day count as one person in a
# destination's ground attraction (docs/regional.md 5.1 "Resort towns")
TOURISM = json.loads((Path(__file__).parent / "market_tourism.json").read_text(encoding="utf-8"))
if not TOURISM.get("on"):
    TOURISM = {**TOURISM, "towns": [], "beta": 0.0}


def town_shapes():
    """Each resort town's outline (shapely) and point, from TOURISM."""
    from shapely.geometry import Polygon, MultiPolygon
    out = []
    for t in TOURISM["towns"]:
        g = MultiPolygon([Polygon(r[0], r[1:]) for r in t["shape"]])
        out.append((t, g))
    return out


def town_people(t):
    """A town's long-trip attraction in people: its visits a day times beta."""
    return TOURISM["beta"] * t["visitors"] / 365.0


def site_tourism(cid, lon, lat, jobs):
    """T-3280: each site's share of the resort towns' attraction (`town_people`), for the towns whose point lies in
    this pack's outline: a town's sites inside its outline by their jobs (where its hotels and shops are), else
    its nearest site. T-5959: a town with spots (a merged municipality's resort, Kinosaki in Toyooka) takes only
    its sites within `spot_km` of one of them."""
    import shapely
    out = np.zeros(len(lon))
    towns = town_shapes()
    p = PACKS / f"{cid}.boundary.geojson"
    if not towns or not p.exists() or not len(lon):
        return out
    from shapely.geometry import shape
    g = shared_lock.read_json(p)
    own = unite([shape(f.get("geometry", f)).buffer(0) for f in (g["features"] if g.get("type") == "FeatureCollection" else [g])])
    for t, outline in towns:
        if not own.contains(shapely.Point(t["lon"], t["lat"])):
            continue
        inside = shapely.contains_xy(outline, lon, lat)
        if "spots" in t:
            inside &= np.min([W.km(x, y, lon, lat) for x, y in t["spots"]], axis=0) <= TOURISM["spot_km"]
        w = np.where(inside, jobs, 0.0)
        if w.sum() <= 0:
            w = np.where(inside, 1.0, 0.0)
        if w.sum() <= 0:
            w = np.zeros(len(lon))
            w[int(np.argmin(W.km(t["lon"], t["lat"], lon, lat)))] = 1.0
        out += town_people(t) * w / w.sum()
    return out


def handover(d, rule):
    """T-6732: the far part's share at distance `d` km: smoothstep 3x^2 - 2x^3 in log distance over `tail_onset_km`."""
    t0, t1 = rule["tail_onset_km"]
    x = np.clip(np.log(np.maximum(d, t0) / t0) / math.log(t1 / t0), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def ground(d, rule):
    """The nearby curve at distance `d` km, before it fades where the far part takes over (`handover`)."""
    on0, on1 = rule["onset_km"]
    return np.clip((d - on0) / (on1 - on0), 0, 1) * np.maximum(d, rule["d0_km"]) ** -rule["A"]


# T-7600, T-6730: a person's faraway trips a weekday at the US's income with everyone else far away, and how steeply they
# fall with distance: at home and abroad alike. They and `far_rate` make no trip in the game yet
FAR_W, FAR_FALL = 5.51e-3, 1.4
# T-6730: the share of nearby trips a border lets through before its own number (Anita, 2026-12-25)
NEAR_ABROAD = 0.3


def far_curve(d, rule):
    """What a faraway trip's destinations weigh by distance `d` km."""
    return handover(d, rule) * np.maximum(d, 1.0) ** -FAR_FALL


def domestic_rule(rule):
    """Flatten longhaul.json's `domestic` map into registry rule keys `domestic` and `domestic_by_country`."""
    dom = rule.get("domestic")
    if not isinstance(dom, dict):
        return {}
    by = {c: list(dom["open_area"]) for c in rule.get("open_area", [])} if "open_area" in dom else {}
    for k, v in dom.items():
        if k not in ("default", "open_area"):
            by[k] = list(v)
    return {"domestic": list(dom["default"]), "domestic_by_country": by}


def pull_rule():
    """The resort factor's constants as the registry's `market.rule` carries them (intercity.rs `Rule`); none while off."""
    if not PULL.get("on"):
        return {}
    return {"pull_gamma": PULL["gamma"], "pull_gamma_x": PULL["gamma_x"], "pull_off": PULL["off"]}
SITE_M, ZONE_M = 600, 6000
# T-378: a zone's airports are OurAirports' large and medium ones with scheduled service within
# AIR_RADIUS_KM of its centre carrying AIR_MIN_PAX passengers a year (the biggest AIR_MAX); a route
# of DIRECT_MIN_PAX a year is a direct flight. Passengers and routes from the flights project's
# FR24 file, read here only: its terms forbid passing the data on, so only these choices leave it
# (without it: large airports, no direct flights).
OURAIRPORTS_CSV = ROOT / "data/raw/t142b/ourairports-airports.csv"


def flights():
    return twpaths.maps() / "flights/routes_fr24.json"


AIR_RADIUS_KM, AIR_MIN_PAX, DIRECT_MIN_PAX, AIR_MAX = 150.0, 1e6, 5e4, 8
AIR_SOURCE = "airports: OurAirports (public domain), chosen and flagged direct by FR24 passengers (maps/flights, offline, T-378)"


HOTEL_SOURCE = "hotel rooms: OpenStreetMap; pipeline/holiday_places.csv (T-6846)"


def airports_by_zone(reg, only=None):
    """Per registered zone id (of `only`, else all): its airports' [lon, lat], and for each the places
    it flies to directly."""
    ports = []
    with open(OURAIRPORTS_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["scheduled_service"] == "yes" and r["type"] in ("large_airport", "medium_airport") and r["iata_code"]:
                ports.append((r["iata_code"], float(r["longitude_deg"]), float(r["latitude_deg"]), r["type"]))
    pax, routes, fr = {}, {}, {}
    if flights().exists():
        f = json.loads(flights().read_text(encoding="utf-8"))
        fr = {k: (v[0], v[1]) for k, v in f["airports"].items()}
        for a, b, n, *_ in f["routes"]:
            pax[a] = pax.get(a, 0) + n
            pax[b] = pax.get(b, 0) + n
            if n >= DIRECT_MIN_PAX:
                routes.setdefault(a, set()).add(b)
                routes.setdefault(b, set()).add(a)
    fr_codes = list(fr)
    fr_lon, fr_lat = np.array([fr[k][0] for k in fr_codes]), np.array([fr[k][1] for k in fr_codes])

    def fr_of(p):
        """The FR24 codes of an OurAirports airport: its own, or any within 5 km (FR24 keeps some
        old codes: Berlin's BER is SXF)."""
        if p[0] in pax or not fr_codes:
            return {p[0]}
        return {fr_codes[k] for k in np.nonzero(W.km(p[1], p[2], fr_lon, fr_lat) <= 5.0)[0]}
    lon, lat = np.array([p[1] for p in ports]), np.array([p[2] for p in ports])
    chosen = {}
    for c in reg["cities"]:
        if "place" not in c:
            continue
        d = W.km(c["center"][0], c["center"][1], lon, lat)
        near = [(ports[k], fr_of(ports[k])) for k in np.nonzero(d <= AIR_RADIUS_KM)[0]]
        size = lambda pc: sum(pax.get(x, 0) for x in pc[1])
        near = [pc for pc in near if (size(pc) >= AIR_MIN_PAX if pax else pc[0][3] == "large_airport")]
        near.sort(key=lambda pc: -size(pc))
        chosen[c["id"]] = near[:AIR_MAX]
    codes = {cid: set().union(*(pc[1] for pc in v)) for cid, v in chosen.items()}
    place = {c["id"]: c["place"] for c in reg["cities"] if "place" in c}
    out = {}
    for cid, v in chosen.items():
        if only is not None and cid not in only:
            continue
        flies = [set().union(*(routes.get(x, set()) for x in pc[1])) for pc in v]
        out[cid] = {"airports": [[round(p[1], 5), round(p[2], 5)] for p, _ in v],
                    "air_direct": [sorted(place[o] for o, oc in codes.items() if o != cid and f & oc) for f in flies],
                    "air_codes": [p[0] for p, _ in v]}
    return out


def cell_excess(r5):
    """T-3240: each H3 r5 cell's pull excess, its place's (market_pull.json `places`) where the place's
    outline holds the cell's centre, else 0."""
    import shapely
    from shapely.geometry import shape
    ex = np.zeros(len(r5.lon))
    geoms, val = [], []
    for z, (e, _why) in PULL["places"].items():
        p = PACKS / f"{z}.boundary.geojson"
        if e > 0 and p.exists():
            g = shared_lock.read_json(p)
            for f in (g["features"] if g.get("type") == "FeatureCollection" else [g]):
                geoms.append(shape(f.get("geometry", f)).buffer(0))
                val.append(e)
    if geoms:
        # the points in the tree, so each outline is the query, prepared once
        tree = shapely.STRtree(shapely.points(r5.lon, r5.lat))
        k, cell = tree.query(np.array(geoms), predicate="contains")
        ex[cell] = np.array(val)[k]
    return ex


class Field:
    """The world field with the ground attraction and the tail's destination weight per cell, the
    tail's summed from r5 cells upward (notes/T-376.md "For stage 3"). `wf` and `ex` (each r5 cell's pull
    excess) default to the built field and `cell_excess`; a test passes its own."""
    rule, pull = RULE, PULL  # the constants the weights are made with (`with_rule`)

    def __init__(self, wf=None, ex=None):
        self.wf = wf = W.load() if wf is None else wf
        self.y_us = RULE["y_us"]
        r5, r4, r3 = wf.r5, wf.r4, wf.r3
        inc = np.minimum(r5.gdp / self.y_us, 1)
        self.index = {int(c): i for i, c in enumerate(r5.h)}
        # T-3280: the resort towns' attraction in the r5 cell of each town's point, so every origin's ground
        # normaliser counts what the packs' zones add (`site_tourism`); the tail's weight takes none
        tw5 = np.zeros(len(r5.pop))
        for t in TOURISM["towns"]:
            i = self.index.get(h3.str_to_int(h3.latlng_to_cell(t["lat"], t["lon"], 5)))
            if i is not None:
                tw5[i] += town_people(t)
        self.a = self.up((r5.pop + tw5) * inc ** RULE["eps"])
        self.tb = self.up(r5.pop * inc ** RULE["eps"] * (np.maximum(r5.pop, 1) / RULE["u_ref_people"]) ** RULE["TH"])
        self.inc = [np.minimum(lv.gdp / self.y_us, 1) for lv in (r5, r4, r3)]
        # T-3240: a cell takes the excess of the place whose outline holds its centre
        self.ex = cell_excess(r5) if ex is None else ex
        self._set_rule()

    def up(self, x5):
        """An r5 array and its sums over the r4 and r3 cells."""
        r4, r3 = self.wf.r4, self.wf.r3
        x4 = np.add.reduceat(x5, r4.start)
        return [x5, x4, np.add.reduceat(x4, r3.start)]

    def with_rule(self, rule, pull):
        """T-5960: the same field under other long-trip constants (longhaul.json's `rule`, market_pull.json's
        `pull`) that keep the attraction's own (eps, TH, u_ref_people, y_us): the border floors and the pull."""
        import copy
        for k in ("eps", "TH", "u_ref_people", "y_us"):
            if rule[k] != self.rule[k]:
                raise ValueError(f"with_rule: {k} changes the attraction, so it needs a Field of its own")
        f = copy.copy(self)
        f.rule, f.pull = rule, pull
        f._set_rule()
        return f

    def with_holidays(self, H):
        """T-6846: the same field with every place's nearby extra people (`Holidays`) in the ground attraction, each in
        the nearest cell of its place's country, in place of the resort towns' (they are among them)."""
        import copy
        from scipy.spatial import cKDTree
        r5, more = self.wf.r5, np.zeros(len(self.wf.r5.pop))
        for iso, (lon, lat, people) in H.nearby().items():
            own = np.flatnonzero(r5.country == self.country(iso))
            np.add.at(more, own[cKDTree(r5.xyz[own]).query(W._unit(lon, lat))[1]], people)
        f = copy.copy(self)
        f.a = self.up((r5.pop + more) * self.inc[0] ** RULE["eps"])
        return f

    def country(self, iso2):
        """A country's index in the field's `wf.countries`."""
        return next(k for k, c in enumerate(self.wf.countries) if c["iso2"] == iso2)

    def _set_rule(self):
        """The parts of the weights the border floors and the resort factor set."""
        wf, rule, pull = self.wf, self.rule, self.pull
        self.floor = borders.long_floor_matrix(rule, [c["iso2"] for c in wf.countries])
        # T-6732: the resort factor's part of each cell's far weight (attraction x (exp(gamma * ex) - 1)),
        # for a trip within its country and one across a border
        ex, up = self.ex, self.up
        iso = np.array([c["iso2"] for c in wf.countries])
        self.off = np.array([c in pull["off"] for c in iso])
        tb5 = self.tb[0]
        self.ptb = [up(tb5 * np.expm1(pull["gamma"] * ex)), up(tb5 * np.expm1(pull["gamma_x"] * ex))]

    def normalisers(self, lon, lat, country, inc_o, by_country=False):
        """A place's ground and tail normalisers over the field: the sums the two kinds of
        departures are shared by (notes/T-376.md). With `by_country`, also each sum's terms added up
        by the field cell's country (T-5998), indexed as `wf.countries` plus a last bin for the cells
        with no country (-1, so index -1 is theirs too)."""
        c, g, t, _ = self._terms(self.cells(lon, lat), country, inc_o, self.border_weights(country, inc_o))
        ng, nt = float(g.sum()), float(t.sum())
        return (ng, nt, *self._by_country(c, g, t)) if by_country else (ng, nt)

    def ground_sum(self, lon, lat, country, inc_o):
        """`normalisers`' first, alone."""
        return float(self._ground(self.cells(lon, lat), country, self.border_weights(country, inc_o))[-1].sum())

    def trip_terms(self, parts, country, inc_o, weigh):
        """What a place's trips are shared by were there no border, over `parts` (its `cells`, split): the ground sum
        with no border weight, then, added up by country as `normalisers`' are, the terms that make trips nearby and far
        away (`far_rate`'s), those again with each cell's times `weigh` of its km, and today's tail terms. The ground
        formula's trips fade where the far part takes over (intercity.rs `ground`), though its sum, like the ground
        normaliser, counts them whole."""
        c, g, t, tail = self._terms(parts, country, inc_o)
        d = np.concatenate([km for _, _, km in parts])
        made, far, w = g * (1.0 - tail), self._at(self.world_draw, parts) * far_curve(d, self.rule), weigh(d)
        return (float(g.sum()), *self._by_country(c, made, far, made * w, far * w, t))

    @cached_property
    def country_draw(self):
        """`tx`: what turns a place's arriving weight (`ta`) into its part of the faraway trips from abroad, by country
        and a last one for the cells with none: the country's people x income factor over its cells' weights, so density
        moves trips inside a country and adds none to it."""
        r5, n = self.wf.r5, len(self.wf.countries)
        c = np.where(r5.country < 0, n, r5.country)
        whole, weight = (np.bincount(c, x, n + 1) for x in (r5.pop * self.inc[0] ** self.rule["eps"], self.tb[0]))
        return np.divide(whole, weight, out=np.zeros(n + 1), where=weight > 0)

    @cached_property
    def world_draw(self):
        """Each cell's `ta` x `tx`, by level."""
        return self.up(self.tb[0] * self.country_draw[self.wf.r5.country])

    @staticmethod
    def _at(levels, parts):
        """A figure by level, `levels`, at the cells of `parts`."""
        return np.concatenate([levels[l][ix] for l, ix, _ in parts])

    @cached_property
    def mixed(self):
        """Whether each r4 cell, and each r3 cell, holds more than one country."""
        lo = hi = self.wf.r5.country
        out = []
        for lv in (self.wf.r4, self.wf.r3):
            lo, hi = np.minimum.reduceat(lo, lv.start), np.maximum.reduceat(hi, lv.start)
            out.append(lo != hi)
        return out

    def cells(self, lon, lat, split=False):
        """The field as a place sees it, every person once, as (level, cells, km): r5 within W.NEAR_KM, r4 to W.MID_KM,
        r3 beyond. A coarse cell carries its most populous country, so Hong Kong is China's from afar; with `split` a
        cell of more than one country is read at its finer cells instead."""
        wf = self.wf
        d3 = W.km(lon, lat, wf.r3.lon, wf.r3.lat)
        open3 = d3 <= W.MID_KM
        if split:
            open3 = open3 | self.mixed[1]
        i4 = W._children(wf.r3, np.nonzero(open3)[0])
        d4 = W.km(lon, lat, wf.r4.lon[i4], wf.r4.lat[i4])
        open4 = d4 <= W.NEAR_KM
        if split:
            open4 = open4 | self.mixed[0][i4]
        i5 = W._children(wf.r4, i4[open4])
        d5 = W.km(lon, lat, wf.r5.lon[i5], wf.r5.lat[i5])
        return [(0, i5, d5), (1, i4[~open4], d4[~open4]), (2, np.nonzero(~open3)[0], d3[~open3])]

    def border_weights(self, country, inc_o):
        general = self.rule["border"] * inc_o ** self.rule["border_eps"]
        return np.maximum(self.floor[country], general)

    def _by_country(self, c, *terms):
        n = len(self.wf.countries)
        k = np.where(c < 0, n, c)
        return [np.bincount(k, x, n + 1) for x in terms]

    def _ground(self, parts, country, border=None):
        """Per cell of `parts`: its km, its country, whether that is `country`, its border weight and its ground term.
        `border` weighs the cells of every other country (None: no border)."""
        wf, rule = self.wf, self.rule
        lv = [wf.r5, wf.r4, wf.r3]
        d = np.concatenate([p[2] for p in parts])
        c = np.concatenate([lv[l].country[ix] for l, ix, _ in parts])
        home = c == country
        b = 1.0 if border is None else np.where(home, 1.0, border[c])
        on0, on1 = rule["onset_km"]
        on = np.clip((d - on0) / (on1 - on0), 0, 1)
        return d, c, home, b, b * self._at(self.a, parts) * on * np.maximum(d, rule["d0_km"]) ** -rule["A"]

    def _terms(self, parts, country, inc_o, border=None):
        """Per cell of `parts`: its country, its ground (`_ground`) and tail terms, and the tail's share at its distance."""
        cat = lambda arrs: self._at(arrs, parts)
        d, c, home, b, g_terms = self._ground(parts, country, border)
        tb, inc, rule = cat(self.tb), cat(self.inc), self.rule
        if not self.off[country]:
            # T-6732: the destinations' resort factor on the far part, unfaded
            tb = tb + np.where(home, cat(self.ptb[0]), cat(self.ptb[1]))
        ont = handover(d, rule)
        t_terms = b * tb * np.minimum(inc / inc_o, 1) ** rule["eps_t"] * ont * np.maximum(d, rule["D1_km"]) ** -rule["G"]
        return c, g_terms, t_terms, ont

    def cell_pop(self, lon, lat):
        """People in each place's H3 r5 cell (0 where the field has none)."""
        out = np.zeros(len(lon))
        for k, (lo, la) in enumerate(zip(lon, lat)):
            i = self.index.get(h3.str_to_int(h3.latlng_to_cell(float(la), float(lo), 5)))
            out[k] = 0.0 if i is None else self.wf.r5.pop[i]
        return out


def equirect(lon0, lat0):
    k = math.cos(math.radians(lat0))
    to_xy = lambda lon, lat: (R_EARTH * np.radians(np.asarray(lon) - lon0) * k, R_EARTH * np.radians(np.asarray(lat) - lat0))
    to_ll = lambda x, y: (lon0 + np.degrees(np.asarray(x) / (R_EARTH * k)), lat0 + np.degrees(np.asarray(y) / R_EARTH))
    return to_xy, to_ll


def own_sites(cid, frame, with_parts=False):
    """A zone's sites from its own pack ([x, y, people, jobs] in `frame`) and their parking: its
    cells grouped by 600 m square, each at its people-and-jobs centre. With `with_parts`, also each
    site's people and jobs by land part ({part: weight}; None for a pack without parts, T-2213)
    and the pack's header."""
    h, a = load_pack(cid)
    o = h["origin"]
    _, pack_ll = equirect(o["lon"], o["lat"])
    lon, lat = pack_ll(a["x_m"].astype(np.float64), a["y_m"].astype(np.float64))
    park = park_by_cell(h, a, lon, lat)
    to_xy, _ = equirect(frame["lon"], frame["lat"])
    x, y = to_xy(lon, lat)
    part = a["part"] if "part" in a else np.zeros(len(x), np.uint16)
    groups = {}
    for xx, yy, pp, jj, pk, pt in zip(x, y, a["pop"], a["jobs"], park, part):
        if pp + jj <= 0:
            continue
        r = groups.setdefault((int(xx // SITE_M), int(yy // SITE_M)), [0., 0., 0., 0., 0., 0., {}])
        r[0] += xx * (pp + jj); r[1] += yy * (pp + jj)
        r[2] += pp; r[3] += jj
        r[4] += pk * (jj + 1e-6); r[5] += jj + 1e-6
        r[6][int(pt)] = r[6].get(int(pt), 0.0) + float(pp + jj)
    sites, parks = [], []
    for r in groups.values():
        w = r[2] + r[3]
        sites.append([round(float(r[0] / w), 1), round(float(r[1] / w), 1), round(float(r[2]), 3), round(float(r[3]), 3)])
        parks.append(round(float(r[4] / r[5]), 2))
    if with_parts:
        return sites, parks, ([r[6] for r in groups.values()] if "part" in a else None), h, list(groups)
    return sites, parks


def part_fields(site_parts, zi, nz, header):
    """T-2213: a zone file's land parts: each site's part (its people and jobs' most), each 6 km
    zone's [part, share of its people and jobs] (most first), and the pack's parts table (people,
    jobs, open, landmass; header `parts`), which says whether two parts in two packs can join."""
    zw = [{} for _ in range(nz)]
    for sp, z in zip(site_parts, zi):
        for p, w in sp.items():
            zw[z][p] = zw[z].get(p, 0.0) + w
    zone_parts = []
    for d in zw:
        t = sum(d.values()) or 1.0
        zone_parts.append([[p, round(w / t, 4)] for p, w in sorted(d.items(), key=lambda kv: (-kv[1], kv[0])) if w / t >= 5e-5])
    pb = header["parts"]
    return {"site_part": [max(sp.items(), key=lambda kv: (kv[1], -kv[0]))[0] for sp in site_parts],
            "zone_parts": zone_parts,
            "parts": {k: pb[k] for k in ("people", "jobs", "open", "landmass")}}


class Groups:
    """Commutes between the packs of a joint gravity group (T-463: Japan's first),
    data/built/pairs/<group>.joint_commutes.json from bin/joint_gravity.rs --packs: by 6 km square of each
    pack's own frame, matched here to the squares of the zone files' 6 km zones. With `only`, the
    rows of those packs alone, from the files holding pairs that start there (T-1976). `rewritten`, the
    packs whose zone files this run writes (default `only`; None for every pack), decides whose zone
    keys come from cells (zone_keys): a chunk of a pooled run is `only`, the run's ids `rewritten`."""
    def __init__(self, reg, only=None, pairs=None, rewritten="only"):
        self.reg = {c["id"]: c for c in reg["cities"]}
        self.rows, self.source, self.keys = {}, {}, {}
        self.rescaled, self.stale = {}, {}
        pairs = built_dirs.pairs() if pairs is None else pairs
        only = None if only is None else set(only)
        self.only = only
        self.rewritten = only if rewritten == "only" else None if rewritten is None else set(rewritten)
        want = (lambda h: True) if only is None else only.__contains__
        # each pair of packs from the newest file covering it (a country's file covers its own
        # packs' pairs and its fixed neighbours' pairs with them, not the neighbours' among themselves).
        # A file solving a pack replaces all its pairs, those with packs it leaves out included: an
        # older file's pairs could name an earlier row of the same id.
        import intercity
        files = list(intercity.joint_files(pairs).items())  # oldest first
        later = [set()]  # the packs solved by files newer than each: their pairs here are all replaced
        for _p, f in reversed(files[1:]):
            later.append(later[-1] | f["solved"])
        later.reverse()
        by_pair = {}
        pair_file = {}
        own_file = {}
        own_total = {}
        for (path, f), newer in zip(files, later):
            for k in [k for k in by_pair if k[0] in f["solved"] or k[1] in f["solved"]]:
                del by_pair[k]
                del pair_file[k]
            for h in f["solved"]:
                if h not in newer and want(h):
                    own_file[h] = path
                    own_total[h] = 0.0
            if only is not None and not (f["homes"] & only) - newer:
                continue
            g = json.loads(path.read_text(encoding="utf-8"))
            ids = g["packs"]
            solved = f["solved"]
            for k in range(len(g["trips"])):
                h, w, t = ids[g["home_pack"][k]], ids[g["work_pack"][k]], g["trips"][k]
                if h not in self.reg or w not in self.reg or not want(h):
                    continue  # a pack that parked after this solve took its commutes out of the registry
                if h != w and h in solved and h not in newer:
                    # Post-keep_pairs out-commute total from h's own solve (live work packs only),
                    # before newer neighbour overwrites, so domestic keep_pairs loss never inflates N_h
                    # and parked work packs are never redistributed onto surviving neighbours.
                    own_total[h] = own_total.get(h, 0.0) + t
                by_pair.setdefault((h, w), []).append((tuple(g["home_zone"][k]), w, tuple(g["work_zone"][k]), t))
                pair_file[(h, w)] = path
                self.source[h] = g["source"]
        self._rescale_cross_unit(by_pair, pair_file, own_file, own_total)
        for (h, _w), lst in by_pair.items():
            self.rows.setdefault(h, []).extend(lst)
        self.source = {h: s for h, s in self.source.items() if h in self.rows}
        self.everyday_rows, self.everyday_source = {}, {}
        self.add_everyday(pairs, only, want)

    def _rescale_cross_unit(self, pairs, pair_file, own_file, own_total):
        """Conserve each home pack's out-commute total from its own solve (`K_h`) when newer
        neighbour solves overwrite some of its cross-pack pairs: scale other-file pairs by
        `s = (K_h - O_h) / N_h` when `s` is within `[0.5, 2.0]`, else leave unscaled and mark stale."""
        by_home = {}
        for h, w in pairs:
            if h != w:
                by_home.setdefault(h, []).append((h, w))
        for h, keys in by_home.items():
            if h not in own_file:
                continue
            fh = own_file[h]
            own_sum, other_sum, other_keys = 0.0, 0.0, []
            for key in keys:
                tot = sum(r[3] for r in pairs[key])
                if pair_file[key] == fh:
                    own_sum += tot
                else:
                    other_sum += tot
                    other_keys.append(key)
            if other_sum <= 0.0:
                continue
            s = (own_total[h] - own_sum) / other_sum
            if 0.5 <= s <= 2.0:
                if abs(s - 1.0) > 1e-12:
                    for key in other_keys:
                        pairs[key] = [(hz, wid, wz, t * s) for hz, wid, wz, t in pairs[key]]
                    self.rescaled[h] = s
            else:
                self.stale[h] = s

    def add_everyday(self, pairs, only, want):
        """T-1175: everyday outings across zone lines (pipeline/cross_everyday.py), each drawing pack's
        from the newest unit file that drew from it (a school or university draws from its site, so
        its pairs are the activity end's pack's), filed under the home end's pack."""
        import cross_everyday
        files = cross_everyday.unit_files(pairs)  # oldest first
        last = {}
        for path, f in files.items():
            for o in f["order"]:
                last[o] = path
        final = set(last.values())
        drawn = {}
        for path, f in files.items():
            if only is None or (f["homes"] & only and path in final):
                g = json.loads(path.read_text(encoding="utf-8"))
                ids, by = g["packs"], {}
                import pair_files
                site = pair_files.site_kinds(g)
                for k in range(len(g["trips"])):
                    h, a, kind = ids[g["home_pack"][k]], ids[g["act_pack"][k]], g["kind"][k]
                    if want(h):
                        by.setdefault(a if kind in site else h, []).append(
                            (h, tuple(g["home_zone"][k]), a, tuple(g["act_zone"][k]), kind, g["trips"][k], g["walk"][k]))
                source = g["source"]
            else:
                by, source = {}, None  # no pair of a wanted pack, so none it could take
            for o in f["order"]:
                drawn[o] = (by.get(o, []), source)
        for lst, source in drawn.values():
            for h, hk, a, ak, kind, t, w in lst:
                if h in self.reg and a in self.reg:
                    self.everyday_rows.setdefault(h, []).append((hk, a, ak, kind, t, w))
                    self.everyday_source[h] = source

    def everyday(self, cid, keys):
        """A zone's everyday outings across zone lines by (home zone, place, activity zone, purpose):
        [outings a day, of them walking with no rail]."""
        at, ats, agg = {k: i for i, k in enumerate(keys)}, {}, {}
        for hk, aid, ak, kind, t, w in self.everyday_rows.get(cid, []):
            akeys = self.zone_keys(aid)
            aat = ats.setdefault(aid, {k: i for i, k in enumerate(akeys)})
            e = agg.setdefault((self.index(keys, at, hk), self.reg[aid]["place"], self.index(akeys, aat, ak), kind), [0.0, 0.0])
            e[0] += t
            e[1] += t * w
        return sorted(agg.items())

    def zone_keys(self, cid):
        """A pack's 6 km zones' squares, in its zone file's order. A pack this call does not rewrite keeps
        its zone file's own squares: worked out again from its cells they can differ from a file written
        under older code (thl: 159 against its file's 158, so tug's commute named a zone thl's file lacks
        and market_pack refused it, T-2702)."""
        if cid not in self.keys:
            path = PACKS / f"{cid}.market.json"
            if self.rewritten is not None and cid not in self.rewritten and path.exists():
                self.keys[cid] = [tuple(k) for k in shared_lock.read_json(path)["zones"]]
            else:
                o = self.reg[cid]["origin"]
                self.keys[cid] = zones_of(own_sites(cid, {"kind": "equirect", "lon": o["lon"], "lat": o["lat"]})[0])[0]
        return self.keys[cid]

    @staticmethod
    def index(keys, at, k):
        """The zone of square k, or of the nearest square (a merged cell can cross a 6 km line)."""
        if k in at:
            return at[k]
        return int(np.argmin([(a - k[0]) ** 2 + (b - k[1]) ** 2 for a, b in keys]))

    def commutes(self, cid, keys):
        at = {k: i for i, k in enumerate(keys)}
        ats = {}
        agg = {}
        for hk, wid, wk, t in self.rows.get(cid, []):
            wkeys = self.zone_keys(wid)
            wat = ats.setdefault(wid, {k: i for i, k in enumerate(wkeys)})
            k = (self.index(keys, at, hk), self.reg[wid]["place"], self.index(wkeys, wat, wk))
            agg[k] = agg.get(k, 0.0) + t
        return sorted(agg.items())


def zone_tourism(cid, lon, lat, jobs, zi, n):
    """T-3280: each of the n 6 km zones' resort-town attraction in people (`zone_tw`, intercity build.rs adds it to
    the zone's own), from its sites' (`site_tourism`, `zi` each site's zone); T-6048: with the beta it was made with
    (`tw_beta`), which the sim divides out again for the zones' touristiness. Empty where the pack has no town."""
    tw = site_tourism(cid, lon, lat, jobs)
    if not tw.any():
        return {}
    return {"zone_tw": [round(float(v), 3) for v in np.bincount(zi, tw, n)], "tw_beta": TOURISM["beta"]}


def zones_of(sites):
    """The 6 km zones of a zone's sites in first-seen order (the kernel's grouping), each site's zone,
    and each zone's centre weighted as the kernel weights it (people plus attraction)."""
    keys, zi = {}, np.zeros(len(sites), np.int64)
    for i, (x, y, *_r) in enumerate(sites):
        zi[i] = keys.setdefault((math.floor(x / ZONE_M), math.floor(y / ZONE_M)), len(keys))
    s = np.array(sites, np.float64)
    w = 2 * s[:, 2] + 2 * s[:, 3]
    n = len(keys)
    wz = np.bincount(zi, w, n)
    cx, cy = np.bincount(zi, w * s[:, 0], n) / np.maximum(wz, 1e-12), np.bincount(zi, w * s[:, 1], n) / np.maximum(wz, 1e-12)
    return list(keys), zi, cx, cy


def main_land(wf, zlon, zlat, people, parts):
    """The world field's landmass (`road`) most of the people on the pack's main land part live on. The main part
    is the one with the most people, the first on a tie, as the sim picks it (intercity.rs `part_lands`); a 6 km
    zone counts, with all its people, for its biggest part. `parts` is `part_fields`' (empty for a pack without
    parts, where every zone counts). Counted over zones, as any one point can fall in a cell mostly on another
    landmass (Reggio Calabria's box centre on Sicily, T-3838)."""
    zones = range(len(people))
    if parts:
        pop = parts["parts"]["people"]
        main = pop.index(max(pop))
        zones = [z for z in zones if parts["zone_parts"][z][0][0] == main]
    on = {}
    for z in zones:
        land = wf.locate(float(zlon[z]), float(zlat[z]))[1]
        on[land] = on.get(land, 0.0) + people[z]
    return max(on, key=on.get)


def income(cinfo):
    """A country's income as the long trips take it: over the US's, at most 1."""
    return min(cinfo["gdp"] / RULE["y_us"], 1.0)


def people_centre(sites, frame):
    """The centre of a pack's 6 km zones weighted by their people (lon, lat)."""
    keys, zi, cx, cy = zones_of(sites)
    people = np.bincount(zi, [s[2] for s in sites], len(keys))
    _, to_ll = equirect(frame["lon"], frame["lat"])
    lon, lat = to_ll(np.average(cx, weights=people), np.average(cy, weights=people))
    return float(lon), float(lat)


def near_open(F, lon, lat, country, inc):
    """T-7797: the ground sum the nearby trips from here are shared by (`zone_nh`'s) over the same sum were there no
    border: what turns a nearby rate into the one its people would have with the whole world one country."""
    return g7(F.ground_sum(lon, lat, country, inc) / float(F._ground(F.cells(lon, lat, split=True), country)[-1].sum()))


def g7(x):
    return float(f"{x:.7g}")


def holiday_fields(cid, H, z, zi, country):
    """T-6846, read by nothing before the switch: a zone file's part of its place's extras (`Holidays.extras`), `z` being
    the file's frame, zones and sites, `zi` each site's zone. `hol` is [zone, faraway, nearby, visits a year] for the
    zones with any, in people before the income factor; `hol_sq` is [site, rooms] for the 600 m squares with hotels. A
    hotel is in the zone of its 6 km square (`Groups.index`) and at that zone's nearest site."""
    to_xy, _ = equirect(z["frame"]["lon"], z["frame"]["lat"])
    keys, sites = [tuple(k) for k in z["zones"]], np.array([s[:3] for s in z["sites"]], float)
    at, near = {k: i for i, k in enumerate(keys)}, {}

    def zone_at(x, y):
        out = np.empty(len(x), np.int64)
        for i, k in enumerate(zip((x // ZONE_M).astype(int).tolist(), (y // ZONE_M).astype(int).tolist())):
            if k not in near:
                near[k] = Groups.index(keys, at, k)
            out[i] = near[k]
        return out

    tot = np.zeros((len(keys), 3))
    for p in H.extras(cid, float(sites[:, 2].sum()), country):
        np.add.at(tot, zone_at(*to_xy(p.lon, p.lat)), p.share[:, None] * [p.faraway, p.nearby, p.visits])
    own = H.cells[cid]
    x, y = to_xy(H.lon[own], H.lat[own])
    zone, rooms = zone_at(x, y), np.zeros(len(sites))
    for k in np.unique(zone):
        s, c = np.flatnonzero(np.asarray(zi) == k), np.flatnonzero(zone == k)
        d = (x[c, None] - sites[s, 0]) ** 2 + (y[c, None] - sites[s, 1]) ** 2
        np.add.at(rooms, s[d.argmin(1)], H.rooms[own[c]])
    return {"hol": [[int(k), *(round(float(v), 3) for v in tot[k])] for k in np.flatnonzero(tot.any(1))],
            "hol_sq": [[int(k), round(float(rooms[k]), 1)] for k in np.flatnonzero(rooms)]}


def near_fields(F, zlon, zlat, centre, country, inc, key):
    """What the pass over the near sums writes, `F` being the field `with_holidays`: each zone's ground sum with every
    place's nearby extra in it (`zone_nh`, which takes over from `zone_ng` with the switch), `near_open`, and the key of
    the rooms and list they were made from."""
    return {"zone_nh": [g7(F.ground_sum(lo, la, country, inc)) for lo, la in zip(zlon, zlat)],
            "near_open": near_open(F, *centre, country, inc), "hol_key": key}


def far_rate(F, parts, inc, country=None):
    """A place's leaving rate for faraway trips, a weekday and person, `parts` being its `Field.cells`, split: the trips
    it makes (FAR_W x its income factor x the share of the people who live far away) over the sum they are shared by, so
    the trips to a place are people x this x `far_curve` x what the place draws. Inside `country` (`fh`) people and sum
    are the country's and a place draws `ta` x (1 + its resort boost); with none (`fx`) they are the world's and it
    draws `ta` x `country_draw`."""
    wf = F.wf
    lv = [wf.r5, wf.r4, wf.r3]
    d = np.concatenate([km for _, _, km in parts])
    people, draw, total = F._at([x.pop for x in lv], parts), F._at(F.world_draw, parts), wf.r5.pop.sum()
    if country is not None:
        home = F._at([x.country for x in lv], parts) == country
        draw = F._at(F.tb, parts) + (0.0 if F.off[country] else F._at(F.ptb[0], parts))
        people, draw, total = people * home, draw * home, wf.r5.pop[wf.r5.country == country].sum()
    shared = float((draw * far_curve(d, F.rule)).sum())
    if shared <= 0:
        return 0.0
    return FAR_W * min(inc, 1.0) ** F.rule["eps"] * float((people * handover(d, F.rule)).sum()) / total / shared


def zone_centres(cid, reg, F):
    """A pack's place, country (its index in the field's `wf.countries`), road, income, frame, sites
    (with their parking), land part fields and 6 km zones with each one's centre."""
    city = next(c for c in reg["cities"] if c["id"] == cid)
    country = F.wf.locate(*city["center"])[0]
    # the pack's own country over the box centre's: Gorizia's box centre is in Slovenia (T-779)
    own = (shared_lock.read_json(PACKS / f"{cid}.json").get("country") or "").upper()
    country = next((k for k, c in enumerate(F.wf.countries) if own and c["iso2"] == own), country)
    cinfo = F.wf.countries[country]
    frame = {"kind": "equirect", "lon": city["origin"]["lon"], "lat": city["origin"]["lat"]}
    sites, parks, site_parts, head, _ = own_sites(cid, frame, with_parts=True)
    keys, zi, cx, cy = zones_of(sites)
    _, to_ll = equirect(frame["lon"], frame["lat"])
    zlon, zlat = to_ll(cx, cy)
    parts = {} if site_parts is None else part_fields(site_parts, zi, len(keys), head)
    road = main_land(F.wf, zlon, zlat, np.bincount(zi, [s[2] for s in sites], len(keys)), parts)
    return SimpleNamespace(place=city["place"], country=country, cinfo=cinfo, road=road, inc=income(cinfo),
                           frame=frame, sites=sites, parks=parks, parts=parts,
                           keys=keys, zi=zi, to_ll=to_ll, zlon=zlon, zlat=zlat)


def build(cid, reg, F, air, H, Fh):
    """`H` is the places' `Holidays`, `Fh` the field `F.with_holidays(H)`."""
    zc = zone_centres(cid, reg, F)
    place, country, cinfo, road, inc, frame = zc.place, zc.country, zc.cinfo, zc.road, zc.inc, zc.frame
    sites, parks, keys, zi, to_ll = zc.sites, zc.parks, zc.keys, zc.zi, zc.to_ll
    ng, nt = np.zeros(len(keys)), np.zeros(len(keys))
    dg, dt = np.zeros(len(keys)), np.zeros(len(keys))
    for z in range(len(keys)):
        ng[z], nt[z], gp, tp = F.normalisers(zc.zlon[z], zc.zlat[z], country, inc, by_country=True)
        dg[z] = float(gp[country] / ng[z]) if ng[z] > 0 else 0.0
        dt[z] = float(tp[country] / nt[z]) if nt[z] > 0 else 0.0
    s = np.array(sites, np.float64)
    slon, slat = to_ll(s[:, 0], s[:, 1])
    cell = F.cell_pop(slon, slat)
    out = {"format": 3, "zone": cid, "place": place, "frame": frame, "zone_m": ZONE_M,
           "country": cinfo["iso2"], "inc": round(inc, 6), "road": road,
           "zones": [list(k) for k in keys], "zone_ng": [g7(v) for v in ng], "zone_nt": [g7(v) for v in nt],
           "zone_dg": [g7(v) for v in dg], "zone_dt": [g7(v) for v in dt],
           **near_fields(Fh, zc.zlon, zc.zlat, people_centre(sites, frame), country, inc, H.key),
           "sites": [r + [int(z)] for r, z in zip(sites, zi)], "site_park": parks,
           "cell_pop": [round(float(v)) for v in cell],
           "px": PULL["places"].get(cid, [0.0])[0],
           "sources": ["the zone pack's cells (600 m squares)", "the world field (T-375: Kontur 2023, Natural Earth, World Bank GDP per head)",
                       "pipeline/longhaul.json (T-376, T-6732)", "pipeline/market_pull.json (T-6732)", HOTEL_SOURCE]}
    out.update(holiday_fields(cid, H, out, zi, cinfo["iso2"]))
    tw = zone_tourism(cid, slon, slat, s[:, 3], zi, len(keys))
    if tw:
        out.update(tw)
        out["sources"].append("pipeline/market_tourism.json (T-3280)")
    out.update(zc.parts)
    out.update(air.get(cid, {}))
    out["sources"].append(AIR_SOURCE)
    if cid in groups.rows:
        rows = groups.commutes(cid, keys)
        out["commute_home"] = [k[0] for k, _ in rows]
        out["commute_place"] = [int(k[1]) for k, _ in rows]
        out["commute_work"] = [k[2] for k, _ in rows]
        out["commute_trips"] = [round(float(t), 3) for _, t in rows]
        out["sources"].append("commutes between zones: " + groups.source[cid])
    if cid in groups.everyday_rows:
        rows = groups.everyday(cid, keys)
        out["everyday_home"] = [k[0] for k, _ in rows]
        out["everyday_place"] = [int(k[1]) for k, _ in rows]
        out["everyday_zone"] = [k[2] for k, _ in rows]
        out["everyday_kind"] = [int(k[3]) for k, _ in rows]
        out["everyday_trips"] = [round(float(v[0]), 3) for _, v in rows]
        out["everyday_walk"] = [round(float(v[1] / max(v[0], 1e-12)), 4) for _, v in rows]
        out["sources"].append("everyday outings across zone lines: " + groups.everyday_source[cid])
    return out


groups = None  # Groups, set in main


# T-929: market_pack works out only the rows a change can reach. A row reads its own pack and the
# packs of places whose centres are under near_km from it, so the rows redone are those of the
# changed (or new, or gone) packs and of places near them, each from a composition of the places
# near it and those its commutes and everyday outings reach. A changed pack's centre is estimated
# here, so both reach MARGIN_KM further.
INPUTS = ROOT / "data/work/market_rows.inputs.json"
MARGIN_KM = 25.0


def _sha(b):
    return hashlib.sha1(b).hexdigest()


def _row_sha(row):
    return _sha(json.dumps(row, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8"))


def pack_centre(z):
    """A market pack's place centre as the kernel works it out (sites weighted by people plus
    attraction, on the sphere), to well under MARGIN_KM; None for a frame other than equirect."""
    f = z["frame"]
    if f.get("kind") != "equirect" or not z["sites"]:
        return None
    s = np.array([r[:4] for r in z["sites"]], np.float64)
    _, to_ll = equirect(f["lon"], f["lat"])
    lon, lat = to_ll(s[:, 0], s[:, 1])
    u = ((2 * s[:, 2] + 2 * s[:, 3])[:, None] * W._unit(lon, lat)).sum(axis=0)
    return float(np.degrees(np.arctan2(u[1], u[0]))), float(np.degrees(np.arctan2(u[2], math.hypot(u[0], u[1]))))


def plan_rows(reg, have, code, full=False):
    """(rows, compose, record): the zone ids whose rows to work out and the ids their composition
    needs (both None: every row), and the inputs record to write once the rows are merged."""
    rule = _sha(json.dumps([reg["market"]["rule"], reg["market"].get("frame")], sort_keys=True).encode("utf-8"))
    old = json.loads(INPUTS.read_text(encoding="utf-8")) if INPUTS.exists() else None
    was = old["zones"] if old else {}
    cur = {}
    for c in reg["cities"]:
        p = PACKS / f"{c['id']}.market.json"
        if "place" in c and p.exists():
            s = p.stat()
            st = [s.st_size, s.st_mtime_ns]
            # a pack is only ever replaced (a new modified time), so the same size and time is the same file
            w = was.get(c["id"], {})
            cur[c["id"]] = (c["place"], w["pack"] if w.get("stat") == st else _sha(shared_lock.read_bytes(p)), st)
    record = {"code": code, "rule": rule, "packs": cur}
    why = ("--full" if full else "no inputs record" if old is None else "the build inputs changed or are unknown"
           if code is None or old.get("code") != code else "the market rule changed" if old.get("rule") != rule else None)
    if why:
        print(f"market rows: every row, since {why}", flush=True)
        return None, None, record
    changed = [i for i, (pl, h, _) in cur.items()
               if i not in was or was[i]["place"] != pl or was[i]["pack"] != h or i not in have or _row_sha(have[i]) != was[i]["row"]]
    gone = [i for i in was if i not in cur]
    at = {i: (was[i]["lon"], was[i]["lat"]) for i in cur if i not in changed}
    to = {}

    def reached(z):  # the places a row's commutes and everyday outings across zone lines (T-1175) read
        return set(z.get("commute_place", [])) | set(z.get("everyday_place", []))
    for i in changed:
        z = shared_lock.read_json(PACKS / f"{i}.market.json")
        c = pack_centre(z)
        if c is None:
            print(f"market rows: {i}'s centre is not estimated here (its frame), so every row", flush=True)
            return None, None, record
        at[i] = c
        to[i] = reached(z)
    near = float(reg["market"]["rule"]["near_km"]) + MARGIN_KM
    ids = list(cur)
    lon, lat = np.array([at[i][0] for i in ids]), np.array([at[i][1] for i in ids])

    def around(points):
        hit = np.zeros(len(ids), bool)
        for plon, plat in points:
            hit |= W.km(plon, plat, lon, lat) < near
        return {ids[k] for k in np.nonzero(hit)[0]}
    moved = [at[i] for i in changed] + [(was[i]["lon"], was[i]["lat"]) for i in changed + gone if i in was]
    rows = set(changed) | around(moved)
    of_place = {pl: i for i, (pl, _, _) in cur.items()}
    compose = around([at[i] for i in rows])
    for i in rows:
        # a row keeps no everyday places, so an unchanged row's come from its pack (T-1256)
        places = to[i] if i in to else reached(shared_lock.read_json(PACKS / f"{i}.market.json"))
        compose |= {of_place[p] for p in places if p in of_place}
    print(f"market rows: {len(rows)} of {len(cur)} places' rows from {len(compose)} packs "
          f"({len(changed)} changed, {len(gone)} gone)", flush=True)
    return sorted(rows), sorted(compose | rows), record


def unreached(want, compose, rows, record, reg):
    """The check on plan_rows' estimate, with the rows' own centres: a wanted row missing, or a
    registered place within near_km (and a km) of a new row left out of its composition."""
    if any(i not in rows for i in want):
        return [i for i in want if i not in rows]
    ids = [i for i in record["packs"] if i in rows]
    lon, lat = np.array([rows[i]["lon"] for i in ids]), np.array([rows[i]["lat"] for i in ids])
    inside, near = set(compose) | set(want), float(reg["market"]["rule"]["near_km"]) + 1.0
    out = set()
    for i in want:
        out |= {ids[k] for k in np.nonzero(W.km(rows[i]["lon"], rows[i]["lat"], lon, lat) < near)[0]} - inside
    return sorted(out)


def save_record(record, have):
    """What the merged rows were made from (plan_rows reads it next time)."""
    zones = {}
    for i, (pl, h, st) in record.pop("packs").items():
        r = have.get(i)
        if r is not None:
            zones[i] = {"place": pl, "pack": h, "stat": st, "row": _row_sha(r), "lon": r["lon"], "lat": r["lat"]}
    record["zones"] = zones
    part = INPUTS.with_suffix(".json.part")
    part.write_text(json.dumps(record, separators=(",", ":")), encoding="utf-8")
    shared_lock.replace_atomic(part, INPUTS)


def assign_places(reg):
    """Every zone a market place: a new one appends, and places are never renumbered (the
    Northeast's 13 keep their old market ids, T-1014)."""
    places = reg["market"]["places"]
    for c in reg["cities"]:
        if "place" not in c:
            places.append({"name": c["name"], "regionName": c["name"] + " region"})
            c["place"] = len(places) - 1
    reg["market"]["rule"] = {k: v for k, v in RULE.items() if k not in ("task", "date", "form", "notes", "domestic")}
    reg["market"]["rule"].update(domestic_rule(RULE))
    reg["market"]["rule"].update(pull_rule())
    reg["market"]["rule"]["near_km"] = 250.0
    reg["market"]["rule"]["min_trips"] = 0.01
    reg["market"]["national"] = {
        "pairs": BORDERS["national"],
        "default": BORDERS["national_default"],
        "named": borders.named_pairs_with_slices(built_dirs.pairs(), NAMED_PAIRS),
    }


_NAMED = re.compile(rb'"(commute_place|everyday_place|everyday_kind)"\s*:\s*\[([0-9,\s]*)\]')


def named_places(cid):
    """{b"commute_place" | b"everyday_place" | b"everyday_kind": that array of cid's market pack as it stands}.
    A regex over the raw file: 7 s for 4,000 packs, against 46 s parsing them."""
    p = PACKS / f"{cid}.market.json"
    out = {}
    if p.exists():
        for m in _NAMED.finditer(shared_lock.read_bytes(p)):
            out[m.group(1)] = [int(q) for q in m.group(2).split(b",") if q.strip()]
    return out


def naming_gone(reg):
    """T-2776: registered zones whose market packs name a place no registered zone holds (a zone just
    unregistered whose heal has not run yet). Rewritten in the same call, under the registry lock, or
    market_pack composes no zone for that place and refuses them ("invalid commute between zones")."""
    held = {c.get("place") for c in reg["cities"]}
    named = ((c["id"], named_places(c["id"])) for c in reg["cities"])
    return [cid for cid, n in named if any(set(n.get(k, [])) - held for k in (b"commute_place", b"everyday_place"))]


def pairs_gone(ids, reg, pairs=None):
    """T-5730: [(id, the pack whose file is gone, its file glob)] for the packs of `ids` whose market pack holds
    commutes or everyday outings across zone lines that a rewrite would drop with no error (the 12-07 wipe: lis
    would lose 4,278 of its 4,649 commute entries). Groups takes a pack's commutes from the joint file solving it
    (a file listing it only as a fixed neighbour holds just its pairs with that file's packs), and its everyday
    outings from the file solving the pack that draws them: its own, or for a site kind the activity end's."""
    import pair_files
    pairs = built_dirs.pairs() if pairs is None else pairs
    files = {k: pair_files.files(pairs, k).values() for k in pair_files.GLOB}
    solved = {k: set().union(*(f["solved"] for f in fs)) for k, fs in files.items()}
    site = set().union(*(f["site_kinds"] for f in files["everyday"]))
    of_place = {c.get("place"): c["id"] for c in reg["cities"]}
    out = []
    for cid in ids:
        n = named_places(cid)
        need = [(cid, "joint")] if n.get(b"commute_place") else []
        drawers = {of_place.get(p) if k in site else cid
                   for p, k in zip(n.get(b"everyday_place", []), n.get(b"everyday_kind", []))}
        need += [(d, "everyday") for d in sorted(drawers - {None})]
        out += [(cid, d, pair_files.GLOB[k]) for d, k in need if d not in solved[k]]
    return out


def write(path, out):
    part = path.with_suffix(".json.part")
    part.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    shared_lock.replace_atomic(part, path)


def main(ids=None):
    args = sys.argv[1:] if ids is None else ids
    # registry, market rows and data/work/market_rows.json: one writer at a time (T-786)
    with shared_lock.held("registry", "market_zones " + " ".join(args)[:200]):
        _main(args)


def parts_only(ids):
    """T-2213: the land part fields into each zone file as it stands (nothing else changes, so a zone whose main
    part moved needs its file built again for its `road`, `main_land`), each site's from the pack's cells in its 600 m square (the nearest square holding cells where its own
    has none). Returns the ids whose sites differ a little from their pack's cells now (a pack merged
    again since its file was built): their next build moves them."""
    moved = []
    for cid in ids:
        path = PACKS / f"{cid}.market.json"
        if not path.exists():
            continue
        out = shared_lock.read_json(path)
        sites, _, site_parts, head, keys = own_sites(cid, out["frame"], with_parts=True)
        if site_parts is None:
            continue
        if [s[:4] for s in out["sites"]] != sites:
            moved.append(cid)
        at = {k: i for i, k in enumerate(keys)}
        ka = np.array(keys, np.float64).reshape(-1, 2)
        sp = []
        for s in out["sites"]:
            k = (int(s[0] // SITE_M), int(s[1] // SITE_M))
            i = at.get(k)
            if i is None:
                i = int(np.argmin((ka[:, 0] - k[0]) ** 2 + (ka[:, 1] - k[1]) ** 2))
            sp.append(site_parts[i])
        zi = [s[4] for s in out["sites"]]
        out.update(part_fields(sp, zi, len(out["zones"]), head))
        write(path, out)
    print(f"part fields in {len(ids)} zone files; sites a little off their pack's cells (merged again since): "
          f"{' '.join(moved) or 'none'}", flush=True)
    return moved


def fill_holidays(cid, H, Fh, again=False):
    """T-6846: the holiday fields and `near_open` into a zone file as it stands, nothing else changed. The near sums are
    left alone where they were made from today's rooms and list, unless `again`. Returns what was written."""
    path = PACKS / f"{cid}.market.json"
    out = shared_lock.read_json(path)
    zi = [s[4] for s in out["sites"]]
    new, what = holiday_fields(cid, H, out, zi, out["country"]), "hol"
    if again or out.get("hol_key") != H.key:
        country = Fh.country(out["country"])
        _, _, cx, cy = zones_of(out["sites"])
        zlon, zlat = equirect(out["frame"]["lon"], out["frame"]["lat"])[1](cx, cy)
        new.update(near_fields(Fh, zlon, zlat, people_centre(out["sites"], out["frame"]), country,
                               income(Fh.wf.countries[country]), H.key))
        what = "sums"
    if all(out.get(k) == v for k, v in new.items()):
        return None
    out.update(new)
    if HOTEL_SOURCE not in out.setdefault("sources", []):
        out["sources"].append(HOTEL_SOURCE)
    write(path, out)
    return what


def _fill(job):
    cid, again = job
    try:
        return cid, fill_holidays(cid, _W["H"], _W["Fh"], again), None
    except Exception as e:  # the other files go on; this one is named at the end
        return cid, None, f"{type(e).__name__}: {e}"


def holidays_only(ids, reg, workers=1, again=False):
    """`fill_holidays` for `ids` over a process pool, then which of all registered zones' files lack today's fields.
    Returns whether every one of `ids` has them."""
    H, t0, n, failed = holiday_places.load(reg, market_rows.load(ROOT)), time.time(), {}, []
    with pool_of(workers, (reg, None, None, H)) as pool:
        for i, (cid, what, why) in enumerate(pool.map(_fill, [(cid, again) for cid in ids], chunksize=4), 1):
            n[what] = n.get(what, 0) + 1
            if why:
                failed.append(cid)
                print(f"{cid}: not written: {why}", flush=True)
            if i % 100 == 0 or i == len(ids):
                print(f"holidays: {i}/{len(ids)} zone files, sums in {n.get('sums', 0)}, only hol in {n.get('hol', 0)}, "
                      f"{time.time() - t0:.0f} s", flush=True)
    mark = f'"hol_key":"{H.key}"'.encode()
    lack = [c["id"] for c in reg["cities"] if "place" in c and not (
        (p := PACKS / f"{c['id']}.market.json").exists() and mark in shared_lock.read_bytes(p))]
    print(f"zone files without today's holiday fields: {len(lack)} {' '.join(lack[:40])}{' ...' if len(lack) > 40 else ''}", flush=True)
    return not failed and not set(lack) & set(ids)


def build_one(cid, reg, F, air, H, Fh):
    out = build(cid, reg, F, air, H, Fh)
    path = PACKS / f"{cid}.market.json"
    write(path, out)
    return (f"{cid}: place {out['place']}, {out['country']}, income {out['inc']:.3f}, road {out['road']}, "
            f"{len(out['sites'])} sites, {len(out['zones'])} zones, {len(out.get('commute_trips', []))} commutes, "
            f"{path.stat().st_size / 1e6:.2f} MB")


_W = {}  # a pool worker's registry, fields, airports and holidays


def _worker(reg, air, named, H):
    root = os.environ.get("TW_RUN_ROOT")
    if root:  # a scratch tree: the worker's own copy of the modules points there too (world_run step)
        import world_run
        world_run.Redirect(root).install()
    F = Field()
    _W.update(reg=reg, air=air, named=named, H=H, F=F, Fh=F.with_holidays(H))


def _chunk(ids):
    global groups
    groups = Groups(_W["reg"], ids, rewritten=_W["named"])
    return [build_one(cid, _W["reg"], _W["F"], _W["air"], _W["H"], _W["Fh"]) for cid in ids]


@contextlib.contextmanager
def pool_of(workers, args):
    """A process pool started by `_worker(*args)`, each worker a single thread: the pool is the parallelism. The
    caller's own count is put back after."""
    from concurrent.futures import ProcessPoolExecutor
    env_keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    saved = {k: os.environ.get(k) for k in env_keys}
    for k in env_keys:
        os.environ[k] = "1"
    try:
        with ProcessPoolExecutor(workers, initializer=_worker, initargs=args) as pool:
            yield pool
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def pooled(ids, named, air, workers, H):
    """The zone files over a process pool (T-3244): ids in chunks in registry order (neighbours share
    joint files), each worker with its own field, each chunk its own Groups. Zone keys of a pack in the
    run but not the chunk come from its cells, as a single run's do (the T-2702 trap), so the files are
    the single run's byte for byte."""
    t0 = time.time()
    # big chunks: each chunk's Groups reads the joint and everyday files of its packs' units again
    n = max(1, min(200, -(-len(ids) // (workers * 2))))
    chunks = [ids[i:i + n] for i in range(0, len(ids), n)]
    reg = shared_lock.read_json(REG)
    done = 0
    with pool_of(workers, (reg, air, named, H)) as pool:
        for lines in pool.map(_chunk, chunks):
            done += len(lines)
            print("\n".join(lines) + f"\n  {done}/{len(ids)} zone files, {time.time() - t0:.0f} s", flush=True)


def _main(args):
    global groups
    workers = 1
    if "--workers" in args:
        i = args.index("--workers")
        workers = int(args[i + 1])
        args = args[:i] + args[i + 2:]
    reg = shared_lock.read_json(REG)
    named = [a for a in args if not a.startswith("--")] or [c["id"] for c in reg["cities"]]
    if "--parts" in args:
        parts_only(named)
        return
    if "--holidays" in args:
        if not holidays_only(named, reg, workers, again="--full" in args):
            sys.exit(1)
        return
    air_only = "--air" in args
    if "--rows" in args:
        ids = []  # T-540: only the market rows, after a zone left the registry
    else:
        ids = named
    if not air_only and len(ids) < len(reg["cities"]):
        extra = [i for i in naming_gone(reg) if i not in set(ids)]
        if extra:
            print(f"market packs naming a place no zone holds, rewritten too (T-2776): {' '.join(extra)}", flush=True)
            ids = ids + extra
    # before the registry is written: a refused run changes nothing
    gone = [] if air_only else pairs_gone(ids, reg)
    if gone:
        sys.exit("market packs not rewritten, since a rewrite would drop pairs whose file is gone "
                 "(T-5730; solve that pack's unit again, or restore its file): "
                 + "; ".join(f"{cid}: no {built_dirs.PAIRS}/{glob} solves {d}" for cid, d, glob in gone))
    assign_places(reg)
    shared_lock.write_atomic(REG, json.dumps(reg, indent=2, ensure_ascii=False) + "\n")
    named = None if air_only or len(ids) == len(reg["cities"]) else set(ids)
    air = airports_by_zone(reg, named) if ids or air_only else {}
    for cid, a in air.items():
        print(f"{cid}: airports {' '.join(a['air_codes']) or 'none'}", flush=True)
    if air_only:
        # every zone's airports into its file as it stands (no other field changes)
        for c in reg["cities"]:
            path = PACKS / f"{c['id']}.market.json"
            if c["id"] in air and path.exists():
                out = shared_lock.read_json(path)
                out.update(air[c["id"]])
                if AIR_SOURCE not in out.setdefault("sources", []):
                    out["sources"].append(AIR_SOURCE)
                write(path, out)
        ids = []
    H = holiday_places.load(reg, market_rows.load(ROOT)) if ids else None
    # below 2*workers, N parallel Field() loads and per-chunk Groups() loads cost more than one process
    if ids and workers > 1 and len(ids) > 2 * workers:
        pooled(ids, named, air, workers, H)
    elif ids:
        F = Field()
        Fh, groups = F.with_holidays(H), Groups(reg, named)
        for cid in ids:
            print(build_one(cid, reg, F, air, H, Fh), flush=True)
    rows = ROOT / "data/work/market_rows.json"
    exe, code = simbin.build(ROOT, "market_pack")
    reg = shared_lock.read_json(REG)
    have = market_rows.load(ROOT)
    # keyed on the sim's sources, not the binary's bytes: each run's sim copy builds its own binary,
    # which redid every row (3-4 minutes) at a run's first market step (T-1976)
    want, compose, record = plan_rows(reg, have, code, full="--full" in args)
    if want is None:
        subprocess.run([str(exe), "--root", str(ROOT), "--out", str(rows)], check=True)
        got = json.loads(rows.read_text(encoding="utf-8"))
    elif want:
        only = ROOT / "data/work/market_rows.only.json"
        only.write_text(json.dumps({"rows": want, "compose": compose}), encoding="utf-8")
        subprocess.run([str(exe), "--root", str(ROOT), "--out", str(rows), "--only", str(only)], check=True)
        got = json.loads(rows.read_text(encoding="utf-8"))
        miss = unreached(want, compose, {**have, **got["rows"]}, record, reg)
        if miss:
            print(f"market rows: {miss} not in the composition, so every row", flush=True)
            subprocess.run([str(exe), "--root", str(ROOT), "--out", str(rows)], check=True)
            got = json.loads(rows.read_text(encoding="utf-8"))
    else:
        got = {"rows": {}}
    have.update(got["rows"])
    market_rows.with_countries(reg, have)
    shared_lock.write_atomic(REG, json.dumps(reg, indent=2, ensure_ascii=False) + "\n")
    save_record(record, market_rows.save(reg, have, ROOT))
    print("registry rows:", ", ".join(sorted(got["rows"])))


if __name__ == "__main__":
    main()
