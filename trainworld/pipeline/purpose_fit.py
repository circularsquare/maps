"""T-6753 (T-6742 stage 1a): long trips by purpose, fitted read-only to stage 0's purpose rows (survey_targets
`by_purpose`). Nothing here writes a file or changes the game. Design: notes/T-6742-design.md; her calls, which come
first: notes/T-6742.md; results: notes/T-6753.md.

The rule. Trips a day by residents of origin i to destination j for purpose p:

    people(i) x rate(p) x inc(i)^INCOME_POWER(p) x stay(reach) x draw(p, j) x curve(p, km) x border(i, j) / reach(p, i)

- reach(p, i) is draw x curve x border summed over the whole world field, so an origin's trips summed over every
  destination are people x rate x inc^power x stay(reach): none go to unzoned cells or vanish.
- stay is the stay-home term, in one of FORMS: "saturating", reach / (reach + stay) (the design's: half the trips
  where reach equals stay), or "power", (reach / typical)^k (hers: no ceiling). `typical` is the people-weighted
  geometric mean reach of the fit countries' origins, a unit only (the rate absorbs it).
- curve is the rule's 25-50 km start (`onset_km`) times one of SHAPES: "power" km^-a, "exp" exp(-km / L), "cutoff"
  km^-a exp(-km / L), "bent" (T-6754) km^-(a_far + a_gap) near and km^-a_far far, its log slope moving from one to
  the other as a smoothstep in log km over BEND_KM.
- border is Field.normalisers' factor: 1 at home, else the larger of the pair's floor and border x inc^border_eps.
- draw (DRAWS): social, people; business, jobs; tourism, visitors a day plus `city` x people (city breaks);
  outings, people plus jobs. No income factor at the destination.

Jobs are the registered packs' own (each registry zone's `data/packs/<id>.market.json` site's jobs). The world field
outside packs has no jobs, so there business falls back to people (`jobs_r5`): a country's people no pack holds count
as jobs at its pack jobs per pack resident. Visitors a day per H3 r5 cell are the larger of its attractions' visits
(app/src/game/attractions.json, a year / 365) and each resort town's in it (`visitors_r5`): Japan's towns at their
published figures (market_tourism.json, the per-zone overrides), the listed resorts elsewhere (market_resorts.json)
at the Japanese towns' median visitors per resident of their cell.

Each country's rate in a band is the people-weighted mean over its origins (the world field's r4 cells, at their
centres) of the trips its residents make to home cells in that band: one-way legs a resident on the average day, as
the rows count them. Destinations are the field's cells as Field.normalisers sees them (r5 to 300 km, r4 to 1,000 km,
r3 beyond), their draws binned by distance (BIN_EDGES) once, so a fit only weighs the bins.

The fit: per purpose, shape and form, least squares on the log gap to the rows from FROM_KM up (the rate taken out
exactly), each country's rows together weighing the same (or, to compare, each row; WEIGHS); each shape's falloff
over 100-1000 km orders the purposes, and refits on rows with their sampling noise (`bootstrap`) and without each
country (`leave_one_out`) say how sure that order is. It reports; it passes or fails nothing.

Stage 1b (T-6754, results notes/T-6754.md): `tests` reads the best fits against the design's six tests and Carbon's
adds, for four purposes and for three (FOLDED: business folded into social). Places are the market's
(market-rows.json) at their centres, as the game has them: a place's residents' trips to another place are its
people x rate x inc^power x stay / reach (reach from the world field at its centre, as above) x the other place's
draw x curve x border, its draw summed over the r5 cells its outline holds (`Places`). A test prints its number
beside its bar and says pass or miss; it is a report, not a gate (her 12-16).
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import survey_targets  # noqa: E402
import world_field as W  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PURPOSES = survey_targets.PURPOSES
# the purpose rows' bands (stage 0); `rows()` checks every row is a run of them
EDGES = (25, 50, 100, 150, 200, 300, 500, 1000, None)
BANDS = tuple(zip(EDGES[:-1], EDGES[1:]))
# each band cut into BIN_STEPS steps even in log km; past 1,000 km the bins run to the far side of the world
BIN_STEPS = 6
BIN_EDGES = np.concatenate([np.geomspace(a, b, BIN_STEPS + 1)[:-1] for a, b in
                            zip((25, 50, 100, 150, 200, 300, 500, 1000, 2000, 5000), (50, 100, 150, 200, 300, 500, 1000, 2000, 5000, 20100))] + [[20100.0]])
CENTRES = np.sqrt(BIN_EDGES[:-1] * BIN_EDGES[1:])
# set by hand from research/long-trips-by-income.md (her 12-16: "these all tunable"); tourism the middle of 1.0-1.2
INCOME_POWER = {"social": 0.5, "business": 1.0, "tourism": 1.1, "outings": 0.7, "social+business": 0.5}
DRAW_KINDS = ("people", "jobs", "visitors")
DRAWS = {"social": {"people": 1.0}, "business": {"jobs": 1.0}, "tourism": {"visitors": 1.0, "people": "city"},
         "outings": {"people": 1.0, "jobs": 1.0}, "social+business": {"people": 1.0, "jobs": 1.0}}
# three purposes against four (the design's option c3): business folded into social, its rows summed band by band,
# drawing on people and jobs at social's income power (folded in, it takes social's rule but the draw)
FOLDED = {"social+business": ("social", "business")}
SETS = {"four": PURPOSES, "three": ("social+business", "tourism", "outings")}
SHAPES = {"power": ("a",), "exp": ("log10_L",), "cutoff": ("a", "log10_L"), "bent": ("a_far", "a_gap")}
# the bent shape's join, fixed (her 12-16 yes): the 300-700 km smoothstep in log km of T-6732's handover
BEND_KM = (300.0, 700.0)
FORMS = {"saturating": "log10_stay", "power": "k"}
# bounds and starting points of each fitted number; stay is over `typical`, city in people per visitor a day; the bent
# shape's near slope is a_far + a_gap, so it is never flatter than the far one
BOUNDS = {"a": (0.0, 5.0), "log10_L": (0.5, 5.0), "log10_stay": (-8.0, 4.0), "k": (-1.0, 3.0), "city": (-7.0, 1.0),
          "a_far": (0.0, 5.0), "a_gap": (0.0, 5.0)}
STARTS = {"a": (0.5, 1.5, 3.0), "log10_L": (1.7, 2.5, 3.3), "log10_stay": (-3.0, 0.0), "k": (0.0, 0.7), "city": (-4.0, -2.0),
          "a_far": (0.8, 1.6), "a_gap": (0.5, 1.5)}
FIT = ("US", "FR", "GB")
CHECK = ("JP",)
# a row starting under FROM_KM is shown, not fitted: under it the survey's trips include the game's everyday trips
# across zone lines (their 40-80 km taper), which this rule doesn't make
FROM_KM = 100
# stage 0's note: the US one-day diary counts stops on long drives as outings, so France's and Britain's outings
# past 300 km are trusted over the US's: those US rows are shown, not fitted
UNTRUSTED = {("US", "outings"): 300}
WEIGHS = ("countries", "rows")
# a row's sampling noise in log terms where its steps give no sample count (Britain's NTS tables)
NOISE_DEFAULT = 0.1


# --- the draws on the world field's r5 cells ---

def r5_index(wf, lon, lat):
    """Each point's r5 cell in `wf` (-1 where the field has none)."""
    import h3
    at = {int(c): i for i, c in enumerate(wf.r5.h)}
    return np.array([at.get(h3.str_to_int(h3.latlng_to_cell(float(la), float(lo), 5)), -1) for lo, la in zip(lon, lat)], np.int64)


def pack_sites(paths):
    """Every pack's sites as (lon, lat, people, jobs) arrays, from the `sites` of each market.json in `paths`."""
    import market_zones
    import shared_lock
    out = [[], [], [], []]
    for p in paths:
        z = shared_lock.read_json(p)
        s = np.array([r[:4] for r in z.get("sites", [])], float).reshape(-1, 4)
        if not len(s):
            continue
        _, to_ll = market_zones.equirect(z["frame"]["lon"], z["frame"]["lat"])
        lon, lat = to_ll(s[:, 0], s[:, 1])
        for k, v in enumerate((lon, lat, s[:, 2], s[:, 3])):
            out[k].append(np.asarray(v, float))
    return tuple(np.concatenate(x) if x else np.zeros(0) for x in out)


def pack_cells(wf, sites):
    """(people, jobs) the packs hold in each r5 cell, from `pack_sites`."""
    lon, lat, people, jobs = sites
    i = r5_index(wf, lon, lat)
    ok = i >= 0
    n = len(wf.r5.pop)
    return np.bincount(i[ok], people[ok], n), np.bincount(i[ok], jobs[ok], n)


def jobs_r5(wf, pack_people, pack_jobs):
    """Each r5 cell's jobs: the packs' there, plus the jobs of the people no pack holds at their country's pack jobs
    per pack resident (the world's for a country with no pack). A country's people no pack holds are its field
    people over its pack people, counted for the whole country, since a pack's and the field's people disagree cell
    by cell (summed cell by cell they would add jobs where the field has more people than the pack); they are spread
    over its cells by each cell's field people over its pack people."""
    c = wf.r5.country
    k = np.where(c < 0, len(wf.countries), c)
    n = len(wf.countries) + 1
    pp, pj, fp = (np.bincount(k, x, n) for x in (pack_people, pack_jobs, wf.r5.pop))
    world = pack_jobs.sum() / pack_people.sum() if pack_people.sum() > 0 else 0.0
    ratio = np.where(pp > 0, pj / np.where(pp > 0, pp, 1.0), world)
    over = np.maximum(wf.r5.pop - pack_people, 0.0)
    ov = np.bincount(k, over, n)
    outside = np.maximum(fp - pp, 0.0)
    return pack_jobs + over * np.where(ov > 0, outside / np.where(ov > 0, ov, 1.0), 0.0)[k] * ratio[k]


def visitors_r5(wf, attractions, towns, resorts):
    """Each r5 cell's visitors a day, and the Japanese towns' median visitors per resident of their cell.
    `attractions` (lon, lat, visits a year) rows; `towns` market_tourism.json's towns; `resorts` market_resorts.json's
    towns, each at that median times its own cell's people (the one denominator the median was taken on; a town's
    own population would scale it on another). A cell keeps the larger of its attractions' visits and each resort
    town's visitors, so none counts twice."""
    n = len(wf.r5.pop)
    a = np.asarray(attractions, float).reshape(-1, 3)
    i = r5_index(wf, a[:, 0], a[:, 1])
    ok = i >= 0
    out = np.bincount(i[ok], a[ok, 2].clip(min=0) / 365.0, n)
    ti = r5_index(wf, [t["lon"] for t in towns], [t["lat"] for t in towns])
    per = [t["visitors"] / 365.0 / wf.r5.pop[j] for t, j in zip(towns, ti) if j >= 0 and wf.r5.pop[j] > 0]
    per_resident = float(np.median(per)) if per else 0.0
    ri = r5_index(wf, [t["lon"] for t in resorts], [t["lat"] for t in resorts])
    for t, j in zip(resorts, ri):
        if j >= 0:
            out[j] = max(out[j], per_resident * wf.r5.pop[j])
    for t, j in zip(towns, ti):
        if j >= 0:
            out[j] = max(out[j], t["visitors"] / 365.0)
    return out, per_resident


def master_draws(wf, packs=None, log=print):
    """The three draws on r5 from master's files (reading every pack's market.json takes a few minutes; a caller
    may keep the result). Also the numbers that went into them."""
    if packs is None:
        reg = json.loads((ROOT / "app/src/game/registry.json").read_text(encoding="utf-8"))
        packs = [ROOT / f"data/packs/{c['id']}.market.json" for c in reg["cities"]]
    paths = [p for p in packs if p.exists()]
    log(f"reading {len(paths)} registered packs' sites")
    pp, pj = pack_cells(wf, pack_sites(paths))
    att = json.loads((ROOT / "app/src/game/attractions.json").read_text(encoding="utf-8"))["rows"]
    towns = json.loads((ROOT / "pipeline/market_tourism.json").read_text(encoding="utf-8"))["towns"]
    resorts = json.loads((ROOT / "pipeline/market_resorts.json").read_text(encoding="utf-8"))["towns"]
    vis, per_resident = visitors_r5(wf, [r[2:5] for r in att], towns, resorts)
    jobs = jobs_r5(wf, pp, pj)
    facts = {"packs": len(paths), "pack_people": float(pp.sum()), "pack_jobs": float(pj.sum()),
             "field_people": float(wf.r5.pop.sum()), "jobs": float(jobs.sum()), "visitors_a_day": float(vis.sum()),
             "resort_visitors_per_resident": per_resident}
    return {"people": wf.r5.pop.astype(float), "jobs": jobs, "visitors": vis}, facts


# --- each origin's draws by distance ---

def cells_around(wf, lon, lat):
    """The field's cells one place sees, as Field.normalisers walks them: [(level, indices, km)]."""
    d3 = W.km(lon, lat, wf.r3.lon, wf.r3.lat)
    far = np.nonzero(d3 > W.MID_KM)[0]
    i4 = W._children(wf.r3, np.nonzero(d3 <= W.MID_KM)[0])
    d4 = W.km(lon, lat, wf.r4.lon[i4], wf.r4.lat[i4])
    i5 = W._children(wf.r4, i4[d4 <= W.NEAR_KM])
    return [(0, i5, W.km(lon, lat, wf.r5.lon[i5], wf.r5.lat[i5])), (1, i4[d4 > W.NEAR_KM], d4[d4 > W.NEAR_KM]), (2, far, d3[far])]


def border(F, ci, inc, c):
    """The border factor from an origin of country `ci` and income `inc` to cells or places of countries `c`."""
    return np.where(c == ci, 1.0, np.maximum(F.floor[ci, c], F.rule["border"] * inc ** F.rule["border_eps"]))


class Hist:
    """Per origin (the field's r4 cells of `codes`, or the points `at`: lon, lat, country index, people, income):
    people, income, country, and each draw's sum per distance bin, at home (`home`) and abroad times the border factor
    (`abroad`), each {kind: (origins, bins)}."""

    def __init__(self, F, draws, codes=(), log=print, at=None):
        wf, rule = F.wf, F.rule
        iso = [c["iso2"] for c in wf.countries]
        lv = [wf.r5, wf.r4, wf.r3]
        up = {k: F.up(np.asarray(draws[k], float)) for k in DRAW_KINDS}
        self.on = tuple(rule["onset_km"])
        if at is None:
            o = np.concatenate([np.nonzero((wf.r4.country == iso.index(c)) & (wf.r4.pop > 0))[0] for c in codes])
            at = (wf.r4.lon[o], wf.r4.lat[o], wf.r4.country[o], wf.r4.pop[o], F.inc[1][o])
        self.lon, self.lat, self.ci = (np.asarray(v) for v in at[:3])
        self.code = np.array([iso[c] for c in self.ci])
        self.pop, self.inc = (np.asarray(v, float) for v in at[3:])
        nb, no = len(CENTRES), len(self.lon)
        self.home = {k: np.zeros((no, nb)) for k in DRAW_KINDS}
        self.abroad = {k: np.zeros((no, nb)) for k in DRAW_KINDS}
        for n in range(no):
            if n % 500 == 0:
                log(f"  origins {n}/{no}")
            ci = int(self.ci[n])
            parts = cells_around(wf, self.lon[n], self.lat[n])
            d = np.concatenate([p[2] for p in parts])
            c = np.concatenate([lv[l].country[ix] for l, ix, _ in parts])
            b = border(F, ci, self.inc[n], c)
            k = np.searchsorted(BIN_EDGES, d, side="right") - 1
            ok = (k >= 0) & (k < nb)
            home = ok & (c == ci)
            for kind in DRAW_KINDS:
                x = np.concatenate([up[kind][l][ix] for l, ix, _ in parts])
                self.home[kind][n] = np.bincount(k[home], x[home], nb)
                self.abroad[kind][n] = np.bincount(k[ok & ~home], (b * x)[ok & ~home], nb)
        self.band_of = np.array([sum(1 for lo, _ in BANDS if c >= lo) - 1 for c in CENTRES])

    def mix(self, purpose, x):
        """(home, abroad) draw per origin and bin for `purpose`, its `city` (log10) from the fit's numbers x."""
        h, a = 0.0, 0.0
        for kind, w in weights(purpose, x).items():
            h, a = h + w * self.home[kind], a + w * self.abroad[kind]
        return h, a


def weights(purpose, x):
    """{draw kind: its weight} in `purpose`'s draw, the city share (log10) from the fit's numbers x."""
    return {k: 10.0 ** x["city"] if w == "city" else w for k, w in DRAWS[purpose].items()}


def curve(shape, x, km, on=(25.0, 50.0)):
    """The distance curve at `km`: the 25-50 km start times the shape (x: its numbers by SHAPES' names)."""
    ramp = np.clip((np.asarray(km, float) - on[0]) / (on[1] - on[0]), 0, 1)
    km = np.maximum(np.asarray(km, float), 1e-9)
    g = np.ones_like(km)
    if "a" in SHAPES[shape]:
        g = g * km ** -x["a"]
    if "log10_L" in SHAPES[shape]:
        g = g * np.exp(-km / 10.0 ** x["log10_L"])
    if "a_far" in SHAPES[shape]:
        lo, hi = np.log(BEND_KM)
        t = (np.log(km) - lo) / (hi - lo)
        u = np.clip(t, 0.0, 1.0)
        # the smoothstep 3u^2 - 2u^3's integral, so it is the log slope that moves smoothly from near to far
        bend = u ** 3 - u ** 4 / 2 + np.maximum(t - 1.0, 0.0)
        g = g * km ** -(x["a_far"] + x["a_gap"]) * np.exp(x["a_gap"] * (hi - lo) * bend)
    return ramp * g


def falloff(shape, x, lo=100.0, hi=1000.0):
    """The curve's power-law-equivalent falloff between lo and hi km: a for km^-a; more is steeper."""
    g = curve(shape, x, [lo, hi], on=(0.0, 1e-9))
    return float(np.log(g[0] / g[1]) / np.log(hi / lo))


def stay_term(form, x, reach, typical):
    if form == "saturating":
        stay = 10.0 ** x["log10_stay"] * typical
        return reach / (reach + stay)
    return np.where(reach > 0, (np.maximum(reach, 1e-300) / typical) ** x["k"], 0.0)


def typical_reach(h, purpose, shape, x):
    """The people-weighted geometric mean reach of FIT's origins in `h`: the stay-home term's unit."""
    home, abroad = h.mix(purpose, x)
    f = curve(shape, x, CENTRES, h.on)
    reach = (home + abroad) @ f
    mine = np.isin(h.code, FIT)
    w = h.pop[mine]
    return float(np.exp(np.sum(w * np.log(np.maximum(reach[mine], 1e-300))) / w.sum()))


def departures(h, purpose, shape, form, x, rate=1.0, typical=None):
    """Per origin of `h`: (trips a resident a day per unit of draw x curve x border, so a destination's share is
    that times its own; the stay-home term; the home draw x curve per bin; the abroad draw x curve summed).
    `typical` defaults to h's own (`typical_reach`); origins that aren't FIT's take the fit's."""
    home, abroad = h.mix(purpose, x)
    f = curve(shape, x, CENTRES, h.on)
    hf = home * f
    af = abroad @ f
    reach = hf.sum(axis=1) + af
    s = stay_term(form, x, reach, typical_reach(h, purpose, shape, x) if typical is None else typical)
    return rate * h.inc ** INCOME_POWER[purpose] * s / np.where(reach > 0, reach, 1.0), s, hf, af


def predict(h, purpose, shape, form, x, rate=1.0, typical=None):
    """({country: trips a resident on the average day to home destinations, per BANDS}, {country: the people-weighted
    stay-home term}, {country: trips a resident on the average day abroad})."""
    per, s, hf, af = departures(h, purpose, shape, form, x, rate, typical)
    reach = hf.sum(axis=1) + af
    bands = np.zeros((len(reach), len(BANDS)))
    for k in range(len(BANDS)):
        bands[:, k] = hf[:, h.band_of == k].sum(axis=1) * per
    away = af * per
    out, kept, out_abroad = {}, {}, {}
    for c in np.unique(h.code):
        m = h.code == c
        out[c] = (h.pop[m] @ bands[m]) / h.pop[m].sum()
        kept[c] = float(h.pop[m] @ s[m] / h.pop[m].sum())
        out_abroad[c] = float(h.pop[m] @ away[m] / h.pop[m].sum())
    return out, kept, out_abroad


# --- the rows and the fit ---

SAMPLES = re.compile(r"([\d,]+) sample (?:trips|legs)")


def sample_noise(row):
    """A row's sampling noise in log terms, 1 / sqrt(its sample count), from its steps; NOISE_DEFAULT if none."""
    m = SAMPLES.search(row.get("steps", ""))
    return 1.0 / math.sqrt(int(m.group(1).replace(",", ""))) if m else NOISE_DEFAULT


def survey_rows(country, purpose, data=None):
    """One country's domestic rows of `purpose` on EDGES; a FOLDED purpose's are its parts' rows summed band by band
    (a band some part lacks is left out), their sample counts summed where every part gives one."""
    parts = FOLDED.get(purpose, (purpose,))
    each = [survey_targets.rows(country, "domestic", edges=list(EDGES), purpose=p, data=data) for p in parts]
    if len(each) == 1:
        return each[0]
    by = [{tuple(r["band"]): r for r in rs} for rs in each]
    out = []
    for band, first in by[0].items():
        rs = [b.get(band) for b in by]
        if any(r is None for r in rs):
            continue
        counts = [SAMPLES.search(r.get("steps", "")) for r in rs]
        steps = f"{sum(int(m.group(1).replace(',', '')) for m in counts):,} sample trips" if all(counts) else ""
        out.append({**first, "id": first["id"].replace(f"-{parts[0]}-", f"-{purpose.replace('+', '-')}-"), "purpose": purpose,
                    "value": sum(r["value"] for r in rs), "bound": "floor" if any(r["bound"] == "floor" for r in rs) else "within",
                    "steps": steps})
    return out


def purpose_rows(purpose, countries=FIT, data=None, weigh="countries"):
    """[(country, band indices, value, weight, noise, id)] for one purpose's domestic rows. A shown row weighs 0.
    `weigh` (WEIGHS): "countries", each country's fitted rows together weigh the same, so a survey's finer bands
    don't outvote another's; "rows", each fitted row weighs the same. Either way the weights sum to the fitted rows."""
    if weigh not in WEIGHS:
        raise ValueError(f"weigh {weigh!r} is not one of {WEIGHS}")
    out = []
    for c in countries:
        try:
            rs = survey_rows(c, purpose, data=data)
        except survey_targets.Mismatch:
            continue
        for r in rs:
            lo, hi = r["band"]
            ks = [k for k, (a, b) in enumerate(BANDS) if a >= lo and (hi is None or (b is not None and b <= hi))]
            cut = UNTRUSTED.get((c, purpose))
            shown = lo < FROM_KM or (cut is not None and lo >= cut)
            out.append((c, ks, float(r["value"]), 0.0 if shown else 1.0, sample_noise(r), r["id"]))
    if weigh == "countries":
        per = {c: sum(r[3] for r in out if r[0] == c) for c in countries}
        live = sum(1 for v in per.values() if v > 0)
        n = sum(per.values())
        out = [(c, ks, v, w * n / live / per[c] if w else 0.0, *rest) for c, ks, v, w, *rest in out]
    return out


def names(purpose, shape, form):
    return SHAPES[shape] + (FORMS[form],) + (("city",) if "city" in DRAWS[purpose].values() else ())


def _model(h, purpose, shape, form, rows, nm, v):
    x = dict(zip(nm, v))
    pred = predict(h, purpose, shape, form, x)[0]
    return np.array([pred[c][ks].sum() if c in pred else np.nan for c, ks, *_ in rows])


def fit(h, purpose, shape, form, rows, values=None, starts=None):
    """The least squares fit in log terms of one purpose, shape and form to `rows` (purpose_rows), the rate taken
    out exactly (the weighted mean log gap). `values` replaces the rows' values (a bootstrap); `starts` the start
    points. Returns the numbers, the rate, the weighted RMS log gap and each row's model over survey."""
    from scipy.optimize import least_squares
    nm = names(purpose, shape, form)
    obs = np.log(np.array([r[2] for r in rows]) if values is None else np.asarray(values))
    w = np.array([r[3] for r in rows])
    lo, hi = np.array([BOUNDS[k][0] for k in nm]), np.array([BOUNDS[k][1] for k in nm])

    def gaps(v):
        g = obs - np.log(np.maximum(_model(h, purpose, shape, form, rows, nm, v), 1e-300))
        return g - (w @ g) / w.sum()

    if starts is None:
        grids = np.meshgrid(*[STARTS[k] for k in nm], indexing="ij")
        starts = np.stack([g.ravel() for g in grids], axis=1)
    best = None
    for s0 in starts:
        r = least_squares(lambda v: np.sqrt(w) * gaps(v), np.clip(s0, lo, hi), bounds=(lo, hi), x_scale=1.0)
        if best is None or r.cost < best.cost:
            best = r
    v = best.x
    pred = _model(h, purpose, shape, form, rows, nm, v)
    lograte = float(w @ (obs - np.log(pred)) / w.sum())
    g = obs - np.log(pred) - lograte
    x = dict(zip(nm, (float(t) for t in v)))
    return {"purpose": purpose, "shape": shape, "form": form, "x": x, "rate": math.exp(lograte),
            # k counts the shape's and form's numbers, the rate and the gaps' variance
            "rms": float(math.sqrt(w @ g ** 2 / w.sum())), "n": int((w > 0).sum()), "k": len(nm) + 2,
            "ratio": [float(math.exp(-t)) for t in g], "falloff": falloff(shape, x),
            "at_bound": [k for k, t, a, b in zip(nm, v, lo, hi) if min(t - a, b - t) < 1e-3 * (b - a)]}


def aicc(r):
    """Small-sample AIC on the weighted log gaps: lower is better; a number added has to pay for itself."""
    n, k = r["n"], r["k"]
    return n * math.log(max(r["rms"], 1e-12) ** 2) + 2 * k + (2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else math.inf)


def fit_all(h, weigh="countries", data=None, log=print, purposes=PURPOSES):
    """Every purpose x shape x form, on FIT's rows: {(purpose, shape, form): fit}."""
    out = {}
    for p in purposes:
        rows = purpose_rows(p, data=data, weigh=weigh)
        for shape in SHAPES:
            for form in FORMS:
                out[p, shape, form] = r = fit(h, p, shape, form, rows)
                log(f"{p:9s} {shape:6s} {form:10s} rms {r['rms']:.3f} falloff {r['falloff']:.2f} {r['x']}")
    return out


def best_fits(fits, purposes=PURPOSES):
    """{purpose: its fit of least AICc over every shape and form}."""
    return {p: min((fits[p, s, f] for s in SHAPES for f in FORMS), key=aicc) for p in purposes}


def order(fits, shape, form):
    """Purposes by their fitted falloff, steepest first."""
    return sorted(PURPOSES, key=lambda p: -fits[p, shape, form]["falloff"])


def bootstrap(h, fits, shape, form, weigh="countries", reps=100, seed=1, data=None, log=print):
    """Each purpose's falloff refitted on its rows' values times their sampling noise only, `reps` times (each fit
    starting from the fit's own numbers): how far the survey's own sampling moves it. The rule's misfit is not noise
    and isn't in it; `leave_one_out` shows that side. {purpose: [falloff per rep]}."""
    rng = np.random.default_rng(seed)
    out = {}
    for p in PURPOSES:
        rows = purpose_rows(p, data=data, weigh=weigh)
        nm = names(p, shape, form)
        start = [[fits[p, shape, form]["x"][k] for k in nm]]
        vals = np.array([r[2] for r in rows])
        noise = np.array([r[4] for r in rows])
        out[p] = [fit(h, p, shape, form, rows, values=vals * np.exp(rng.normal(0, noise)), starts=start)["falloff"] for _ in range(reps)]
        log(f"  bootstrap {weigh} {p} {shape} {form}: falloff {np.mean(out[p]):.2f} +- {np.std(out[p]):.2f}")
    return out


def leave_one_out(h, fits, shape, form, weigh="countries", data=None):
    """Each purpose's falloff fitted with each of FIT's countries left out: {country left out: {purpose: falloff}}."""
    out = {}
    for c in FIT:
        rest = tuple(x for x in FIT if x != c)
        out[c] = {}
        for p in PURPOSES:
            rows = purpose_rows(p, countries=rest, data=data, weigh=weigh)
            nm = names(p, shape, form)
            out[c][p] = fit(h, p, shape, form, rows, starts=[[fits[p, shape, form]["x"][k] for k in nm]])["falloff"]
    return out


def row_falloff(h, purpose, rows, x=None):
    """The falloff the rows themselves show, against what there is to draw: per country, the slope of log(row /
    its band's draw) on log km over its rows of 100-300 km and of 300 km up (None with fewer than two). A band's
    draw is the people-weighted origins' home draw in it, its km the draw-weighted geometric mean. `x` gives
    tourism's city share (none: visitors only)."""
    home, _ = h.mix(purpose, x or {"city": BOUNDS["city"][0]})
    ramp = curve("power", {"a": 0.0}, CENTRES, h.on)
    out = {}
    for c in sorted({r[0] for r in rows}):
        m = h.code == c
        per_bin = (h.pop[m] @ home[m]) / h.pop[m].sum() * ramp
        pts = []
        for rc, ks, v, *_ in rows:
            if rc != c or BANDS[ks[0]][0] < FROM_KM:
                continue
            b = np.isin(h.band_of, ks)
            D = per_bin[b].sum()
            if D > 0 and v > 0:
                pts.append((BANDS[ks[0]][0], math.exp(per_bin[b] @ np.log(CENTRES[b]) / D), v / D))
        out[c] = {}
        for name, keep in (("100-300", lambda lo: 100 <= lo < 300), ("300+", lambda lo: lo >= 300)):
            p = [(km, u) for lo, km, u in pts if keep(lo)]
            if len(p) < 2:
                p = None
            out[c][name] = None if p is None else -float(np.polyfit(np.log([a for a, _ in p]), np.log([b for _, b in p]), 1)[0])
        if len(pts) >= 2 and all(v is None for v in out[c].values()):
            out[c]["100+"] = -float(np.polyfit(np.log([a for _, a, _ in pts]), np.log([b for *_, b in pts]), 1)[0])
    return out


def past(pred, lo=100):
    return {c: float(v[[k for k, (a, _) in enumerate(BANDS) if a >= lo]].sum()) for c, v in pred.items()}


def report(h, results, data=None):
    """The fit's tables as text lines (notes/T-6753.md takes them). `results` {weigh: (fits, boots, loos)}; the
    tables are the first weighing's, the falloff orders every weighing's."""
    L = []
    fits = results[WEIGHS[0]][0]
    for p in PURPOSES:
        rows = purpose_rows(p, data=data)
        L += [f"## {p} (income power {INCOME_POWER[p]}, draw {DRAWS[p]}, rows weighed by {WEIGHS[0]})", "",
              "| shape | form | typical gap | AICc | falloff 100-1000 km | rate | numbers | trips kept US / FR / GB |", "|" + "---|" * 8]
        rs = sorted((fits[p, s, f] for s in SHAPES for f in FORMS), key=aicc)
        for r in rs:
            _, kept, _ = predict(h, p, r["shape"], r["form"], r["x"], r["rate"])
            nums = ", ".join(f"{k} {v:.3g}" for k, v in r["x"].items()) + (f" (at bound: {', '.join(r['at_bound'])})" if r["at_bound"] else "")
            L.append(f"| {r['shape']} | {r['form']} | {math.expm1(r['rms']):.1%} | {aicc(r):.1f} | {r['falloff']:.2f} | "
                     f"{r['rate']:.4g} | {nums} | {' / '.join(f'{kept.get(c, 0):.2f}' for c in FIT)} |")
        b = rs[0]
        L += ["", f"Best: {b['shape']} {b['form']}, AICc {aicc(rs[1]) - aicc(b):.1f} below the next ({rs[1]['shape']} {rs[1]['form']}). "
              "Each row, model over survey:", ""]
        L.append(", ".join(f"{r[5]} {q:.2f}{'' if r[3] else ' (not fitted)'}" for r, q in zip(rows, b["ratio"])))
        L += ["", "The rows' own falloff against the draw: " + "; ".join(
            f"{c} " + ", ".join(f"{k} {v:.2f}" for k, v in s.items() if v is not None) for c, s in row_falloff(h, p, rows, b["x"]).items()), ""]
    for weigh, (wfits, boots, loos) in results.items():
        L += [f"## Falloff order, rows weighed by {weigh}", "",
              "| shape | form | order (falloff) | sampling only: refits keeping each step, the whole order | each country left out |", "|---|---|---|---|---|"]
        for (shape, form), boot in boots.items():
            o = order(wfits, shape, form)
            b = {p: np.array(boot[p]) for p in PURPOSES}
            whole = np.mean(np.all([b[x] > b[y] for x, y in zip(o, o[1:])], axis=0))
            loo = loos[shape, form]
            L.append(f"| {shape} | {form} | " + " > ".join(f"{p} {wfits[p, shape, form]['falloff']:.2f}" for p in o) + " | "
                     + ", ".join(f"{np.mean(b[x] > b[y]):.0%}" for x, y in zip(o, o[1:])) + f"; {whole:.0%} | "
                     + "; ".join(f"no {c}: " + " > ".join(f"{p} {loo[c][p]:.2f}" for p in sorted(PURPOSES, key=lambda p: -loo[c][p])) for c in FIT) + " |")
        L.append("")
    best = best_fits(fits)
    pred = {p: predict(h, p, r["shape"], r["form"], r["x"], r["rate"])[0] for p, r in best.items()}
    far = {p: past(v) for p, v in pred.items()}
    cs = sorted(set(h.code))
    L.append("## Shares past 100 km at each purpose's best fit")
    L.append("")
    for c in cs:
        tot = sum(far[p][c] for p in PURPOSES)
        L.append(f"{c}: " + ", ".join(f"{p} {far[p][c] / tot:.0%}" for p in PURPOSES) + f"; all four {tot:.4f} a resident a day")
    if "JP" in cs:
        s = survey_targets.shares("JP", "domestic", data=data)[0]["shares"]
        tot = sum(far[p]["JP"] for p in PURPOSES)
        L.append(f"JP against MLIT (all distances): business {far['business']['JP'] / tot:.0%} ({s['business']:.0%}), tourism "
                 f"{far['tourism']['JP'] / tot:.0%} ({s['tourism']:.0%}), social+outings {(far['social']['JP'] + far['outings']['JP']) / tot:.0%} ({s['social+outings']:.0%})")
    gb = purpose_rows("social+tourism", countries=("GB",), data=data)
    for c, ks, v, *_ in gb:
        rows = {p: sum(r[2] for r in purpose_rows(p, countries=("GB",), data=data) if r[1] == ks) for p in ("social", "tourism")}
        model = sum(pred[p]["GB"][ks].sum() for p in ("social", "tourism"))
        L.append(f"GB social and tourism with other leisure, {BANDS[ks[0]][0]}-{BANDS[ks[-1]][1] or 'up'} km: model {model:.5f}, rows {sum(rows.values()) + v:.5f}")
    return L


def run(F, draws, reps=100, data=None, log=print):
    """The whole read-only fit on field F with `draws` (master_draws): the report's lines."""
    h = Hist(F, draws, FIT + CHECK, log=log)
    return report(h, {w: weighed(h, w, reps=reps, data=data, log=log) for w in WEIGHS}, data=data)


def weighed(h, weigh, reps=100, data=None, log=print):
    """(fits, bootstraps, leave-one-outs) for one weighing of the rows."""
    fits = fit_all(h, weigh=weigh, data=data, log=log)
    boots, loos = {}, {}
    for shape in SHAPES:
        for form in FORMS:
            boots[shape, form] = bootstrap(h, fits, shape, form, weigh=weigh, reps=reps, data=data, log=log)
            loos[shape, form] = leave_one_out(h, fits, shape, form, weigh=weigh, data=data)
    return fits, boots, loos


# --- stage 1b (T-6754): places, pairs and the tests ---

# the figures the tests read beyond survey_targets.json (notes/T-6742-design.md section 5 and notes/T-6754.md)
FR_300_UP = 0.0073  # France's domestic 300 km+, T-6732's plan (EMP's long-distance module)
FR_300_UP_EMP = 0.00805  # the same from stage 0's EMP microdata without commuting (shown beside it, Neon's check)
YAKUTSK = ("yak", 2440.0)  # its flights, trips a day both ways after the 1.3 cut for connections (notes/T-6741-plan.md)
TOWNS = ("Hakone", "Atami", "Kusatsu")
TOWN_SHARE = 0.8  # a resort town's visitors who come from 25 km or more (Hakone's survey, docs/regional.md)
TOP = 100
BAND_ROWS = ("us-nhts-100-300", "us-nextgen-300-up", "jp-ir-100-300", "jp-ir-300-up")
EUROPE = ("es-cnmc-madrid-barcelona", "es-cnmc-madrid-valencia", "it-fs-milan-rome")
BRAZIL = ("br-halcrow-rio-sao-paulo", "br-halcrow-rio-campinas")
FLORIDA = ("us-nextgen-mim-nyc", "us-nextgen-nyc-orl")
COAST = "us-nextgen-lsn-nyc"
ABROAD = {"US": ("us-ntto-canada-mexico", "us-ntto-europe", "us-ntto-asia-oceania", "us-ntto-elsewhere"),
          "GB": ("gb-ons-abroad",), "JP": ("jp-jnto-abroad",)}


def place_cells(wf, ids, log=print):
    """Each r5 cell's place, an index into `ids`: the place whose outline (data/packs/<id>.boundary.geojson) holds
    the cell's centre (the one listed last where outlines overlap), else -1."""
    import shapely
    import shared_lock
    from shapely.geometry import shape
    geoms, at = [], []
    for k, z in enumerate(ids):
        if k % 500 == 0:
            log(f"  outlines {k}/{len(ids)}")
        p = ROOT / f"data/packs/{z}.boundary.geojson"
        if p.exists():
            g = shared_lock.read_json(p)
            for f in (g["features"] if g.get("type") == "FeatureCollection" else [g]):
                geoms.append(shape(f.get("geometry", f)).buffer(0))
                at.append(k)
    out = np.full(len(wf.r5.lon), -1, np.int64)
    if geoms:
        tree = shapely.STRtree(shapely.points(wf.r5.lon, wf.r5.lat))
        q, cell = tree.query(np.array(geoms), predicate="contains")
        out[cell] = np.array(at)[q]
    return out


class Places:
    """The market's places (market-rows.json): origins at their centres with their people and income (`h`, a Hist),
    and each place's draws (`draw`, {kind: per place}) summed over the r5 cells `cell_place` gives it. A place holding
    no cell centre takes the cell at its own centre if no other place holds it."""

    def __init__(self, F, draws, cell_place, rows=None, log=print):
        import market_rows
        rows = market_rows.load(ROOT) if rows is None else rows
        wf = F.wf
        iso = {c["iso2"]: n for n, c in enumerate(wf.countries)}
        self.ids = list(rows)
        self.at = {z: k for k, z in enumerate(self.ids)}
        n = len(self.ids)
        col = lambda k: np.array([float(rows[z][k]) for z in self.ids])
        lon, lat = col("lon"), col("lat")
        cp = np.asarray(cell_place).copy()
        held = np.bincount(cp[cp >= 0], minlength=n) > 0
        own = r5_index(wf, lon[~held], lat[~held])
        for k, j in zip(np.nonzero(~held)[0], own):
            if j >= 0 and cp[j] < 0:
                cp[j] = k
        self.cell_place, self.cells = cp, {k: np.asarray(draws[k], float) for k in DRAW_KINDS}
        ok = cp >= 0
        self.draw = {k: np.bincount(cp[ok], self.cells[k][ok], n) for k in DRAW_KINDS}
        self.h = Hist(F, draws, log=log, at=(lon, lat, np.array([iso[rows[z]["country"]] for z in self.ids]), col("pop"), col("inc")))

    def dest(self, ks):
        """Places `ks` as destinations: (lon, lat, country index, {kind: draw}, own place index)."""
        ks = np.asarray(list(ks), np.int64)
        return self.h.lon[ks], self.h.lat[ks], self.h.ci[ks], {k: v[ks] for k, v in self.draw.items()}, ks

    def cell_dest(self, F, lon, lat):
        """The r5 cells at points as destinations, each its own cell's draws and in no place."""
        j = r5_index(F.wf, lon, lat)
        if (j < 0).any():
            raise ValueError(f"no field cell at {np.asarray(lon)[j < 0]}, {np.asarray(lat)[j < 0]}")
        return np.asarray(lon, float), np.asarray(lat, float), F.wf.r5.country[j], {k: v[j] for k, v in self.cells.items()}, np.full(len(j), -1)


def place_trips(F, P, purpose, r, typical, dest, orig=None):
    """Trips a day from the residents of places `orig` (indices, default all) to each of `dest` (Places.dest or
    cell_dest), at one purpose's fit `r`: (origins, destinations), one way. A place's trips to itself are 0."""
    h = P.h
    o = np.arange(len(h.lon)) if orig is None else np.asarray(orig, np.int64)
    per = departures(h, purpose, r["shape"], r["form"], r["x"], r["rate"], typical)[0][o] * h.pop[o]
    lon, lat, ci, draw, own = dest
    w = sum(wt * draw[k] for k, wt in weights(purpose, r["x"]).items())
    out = np.zeros((len(o), len(lon)))
    for j in range(len(lon)):
        d = W.km(lon[j], lat[j], h.lon[o], h.lat[o])
        out[:, j] = per * curve(r["shape"], r["x"], d, h.on) * border(F, h.ci[o], h.inc[o], ci[j]) * w[j]
        out[o == own[j], j] = 0.0
    return out


def band_sum(v, lo, hi):
    """A per-BANDS array summed over the bands inside [lo, hi) (hi None: open)."""
    return float(v[[k for k, (a, b) in enumerate(BANDS) if a >= lo and (hi is None or (b is not None and b <= hi))]].sum())


def row_shares(purposes, data=None):
    """{purpose: (least, most)} share of each FIT country's domestic trips past 100 km, over every purpose row
    (Britain's other leisure, social+tourism, in the total but in no purpose)."""
    data = data or survey_targets.load()
    out = {p: [] for p in purposes}
    for c in FIT:
        tot = sum(r["value"] for r in data["by_purpose"] if r["country"] == c and r["scope"] == "domestic" and r["band"][0] >= FROM_KM)
        for p in purposes:
            out[p].append(sum(r["value"] for r in survey_rows(c, p, data=data) if r["band"][0] >= FROM_KM) / tot)
    return {p: (min(v), max(v)) for p, v in out.items()}


def numbers(F, h, P, fits, purposes, data=None, log=print):
    """Every test's numbers for one set of purposes at their best fits (`best_fits`), read at the national origins
    `h` and the places `P`: a dict `tests_table` reads. Trips are one-way legs on the average day, both ways for a
    pair or a place's arrivals and departures together."""
    data = data or survey_targets.load()
    best = best_fits(fits, purposes)
    nat = {p: predict(h, p, r["shape"], r["form"], r["x"], r["rate"]) for p, r in best.items()}
    typ = {p: typical_reach(h, p, r["shape"], r["x"]) for p, r in best.items()}
    out = {"best": {p: (r["shape"], r["form"], r["x"], r["rate"], aicc(r), r["rms"]) for p, r in best.items()}}
    targets = {r["id"]: r for r in data["targets"]}
    band = lambda c, lo, hi: sum(band_sum(nat[p][0][c], lo, hi) for p in purposes)
    out["bands"] = {i: (band(targets[i]["country"], *targets[i]["band"]), targets[i]["value"]) for i in BAND_ROWS + ("gb-nts-100-up",)}
    out["bands_rows"] = {i: sum(r["value"] for p in PURPOSES for r in survey_rows(targets[i]["country"], p, data=data)
                                if r["band"][0] >= targets[i]["band"][0] and (targets[i]["band"][1] is None or (r["band"][1] is not None and r["band"][1] <= targets[i]["band"][1])))
                         for i in BAND_ROWS[:2]}
    out["fr"] = band("FR", 300, None)
    out["abroad"] = {c: (sum(nat[p][2][c] for p in purposes), sum(targets[i]["value"] for i in ids)) for c, ids in ABROAD.items()}
    ranges = row_shares(purposes, data=data)
    far = {p: past(nat[p][0]) for p in purposes}
    out["shares"] = {c: {p: (far[p][c] / sum(far[q][c] for q in purposes), *ranges[p]) for p in purposes} for c in FIT + CHECK}
    near = [k for k, (a, b) in enumerate(BANDS) if b is not None and b <= 300]
    out["ru_near"] = sum(band_sum(nat[p][0]["RU"], 25, 300) for p in purposes)

    # the places' trips: every place's residents to the places the tests name, the TOP biggest and Yakutsk
    pairs = {r["id"]: r for r in survey_targets.every_pair(data)}
    jp = [r for r in pairs.values() if r.get("set") == "jp_mlit_2015"]
    named = [pairs[i] for i in EUROPE + BRAZIL + FLORIDA + (COAST,)]
    top = [int(k) for k in np.argsort(-P.h.pop)[:TOP]]
    yak = P.at[YAKUTSK[0]]
    D = sorted(set(top) | {yak} | {P.at[z] for r in named + jp for end in r["places"] for z in end})
    col = {k: n for n, k in enumerate(D)}
    log(f"  {len(purposes)} purposes to {len(D)} places")
    T = {p: place_trips(F, P, p, r, typ[p], P.dest(D)) for p, r in best.items()}
    tot = sum(T.values())
    pair = lambda r: float(sum(tot[P.at[x], col[P.at[y]]] + tot[P.at[y], col[P.at[x]]] for x in r["places"][0] for y in r["places"][1]))
    out["pairs"] = {r["id"]: (pair(r), r["value"]) for r in named}
    out["jp_pairs"] = [(pair(r), r["value"]) for r in jp]
    arr = tot.sum(axis=0)
    out["top"] = [(P.ids[k], P.h.pop[k], arr[col[k]], T["tourism"][:, col[k]].sum()) for k in top]

    # Yakutsk: its trips with places 300 km+ away, both ways; its residents' 25-300 km trips over the whole field
    d = W.km(P.h.lon[yak], P.h.lat[yak], P.h.lon, P.h.lat)
    away = sum(place_trips(F, P, p, r, typ[p], P.dest(range(len(P.ids))), orig=[yak])[0] for p, r in best.items())
    out["yak_far"] = float(away[d >= 300].sum() + tot[d >= 300, col[yak]].sum())
    out["yak_near"] = 0.0
    for p, r in best.items():
        per, _, hf, _ = departures(P.h, p, r["shape"], r["form"], r["x"], r["rate"], typ[p])
        out["yak_near"] += float(per[yak] * hf[yak, np.isin(P.h.band_of, near)].sum())

    # the resort towns: trips into the r5 cell of each town's point from every place
    towns = {t["name"]: t for t in json.loads((ROOT / "pipeline/market_tourism.json").read_text(encoding="utf-8"))["towns"]}
    ts = [towns[n] for n in TOWNS]
    dt = P.cell_dest(F, [t["lon"] for t in ts], [t["lat"] for t in ts])
    Tt = {p: place_trips(F, P, p, r, typ[p], dt).sum(axis=0) for p, r in best.items()}
    out["towns"] = {t["name"]: (float(sum(v[n] for v in Tt.values())), float(Tt["tourism"][n]), t["visitors"] / 365.0 * TOWN_SHARE)
                    for n, t in enumerate(ts)}
    return out


def tests(F, draws, h=None, P=None, fits=None, log=print):
    """Stage 1b's whole read-only report on field F with `draws` (master_draws): the shape table and the tests, both
    sets of purposes, as text lines, and the numbers behind them. A caller may pass the national origins `h` (FIT,
    CHECK and Russia), the places `P` or the fits (`fit_all` over every purpose of SETS) it kept from a run."""
    import market_rows
    purposes = tuple(dict.fromkeys(SETS["four"] + SETS["three"]))
    h = h or Hist(F, draws, FIT + CHECK + ("RU",), log=log)
    P = P or Places(F, draws, place_cells(F.wf, list(market_rows.load(ROOT)), log=log), log=log)
    fits = fits or fit_all(h, purposes=purposes, log=log)
    nums = {name: numbers(F, h, P, fits, ps, log=log) for name, ps in SETS.items()}
    return ["## Shapes, rows weighed by country", ""] + shape_table(fits, purposes) + ["", "## Tests", ""] + tests_table(nums), nums


def spread(pairs):
    """(median model / count, typical gap about it: exp(RMS of log(model / count) about its mean) - 1, pairs)."""
    q = np.log([m / v for m, v in pairs if m > 0 and v > 0])
    return float(np.exp(np.median(q))), float(np.expm1(np.sqrt(np.mean((q - q.mean()) ** 2)))), len(q)


def shape_table(fits, purposes):
    """Every purpose's shapes and forms, best (least AICc) first, as markdown lines."""
    L = ["| purpose | shape | form | typical gap | AICc | falloff 100-1000 km | numbers |", "|---|---|---|---|---|---|---|"]
    for p in purposes:
        for r in sorted((fits[p, s, f] for s in SHAPES for f in FORMS), key=aicc):
            x = r["x"]
            nums = ", ".join(f"{k} {v:.3g}" for k, v in x.items())
            if r["shape"] == "bent":
                nums += f" (near {x['a_far'] + x['a_gap']:.2f}, far {x['a_far']:.2f})"
            if r["at_bound"]:
                nums += f" (at bound: {', '.join(r['at_bound'])})"
            L.append(f"| {p} | {r['shape']} | {r['form']} | {math.expm1(r['rms']):.1%} | {aicc(r):.1f} | {r['falloff']:.2f} | {nums} |")
    return L


def tests_table(nums):
    """The tests as text lines: each number beside its bar, pass or miss, one column per set of purposes (`nums`
    {set name: numbers(...)}), then the numbers behind them."""
    sets = list(nums)

    def cell(v, lo=None, hi=None):
        ok = (lo is None or v >= lo) and (hi is None or v <= hi)
        return f"{v:.2f} {'pass' if ok else 'miss'}"

    def bar(lo, hi):
        return f"{lo:.2f}-{hi:.2f}" if lo is not None and hi is not None else (f"at least {lo:.2f}" if lo is not None else f"at most {hi:.2f}")

    L = ["| test | bar | " + " | ".join(f"{s} purposes" for s in sets) + " |", "|---|---|" + "---|" * len(sets)]

    def row(name, lo, hi, get):
        L.append(f"| {name} | {bar(lo, hi)} | " + " | ".join(cell(get(nums[s]), lo, hi) for s in sets) + " |")

    names = {"us-nhts-100-300": "US 100-300 km", "us-nextgen-300-up": "US 300 km+", "jp-ir-100-300": "Japan 100-300 km", "jp-ir-300-up": "Japan 300 km+"}
    for i in BAND_ROWS:
        row(f"1. {names[i]}, model over floor ({i})", 1.0, 1.1, lambda n, i=i: n["bands"][i][0] / n["bands"][i][1])
    row(f"2. France domestic 300 km+, model over {FR_300_UP}", 0.85, 1.15, lambda n: n["fr"] / FR_300_UP)
    row("2. Britain 100 km+, model over floor (gb-nts-100-up)", 1.0, None, lambda n: n["bands"]["gb-nts-100-up"][0] / n["bands"]["gb-nts-100-up"][1])
    psum = lambda n, ids: sum(n["pairs"][i][0] for i in ids) / sum(n["pairs"][i][1] for i in ids)
    row("2. Madrid - Barcelona, Madrid - Valencia, Milan - Rome summed, over counts (floors)", 1.0, 1.25, lambda n: psum(n, EUROPE))
    row("3. New York - Miami, over count", 0.6, None, lambda n: psum(n, FLORIDA[:1]))
    row("3. New York - Orlando, over count", 0.6, None, lambda n: psum(n, FLORIDA[1:]))
    row("3. Los Angeles - New York, over count", None, 1.5, lambda n: psum(n, (COAST,)))
    row(f"4. Yakutsk's trips with places 300 km+ away, both ways, over its flights ({YAKUTSK[1]:,.0f} a day)", 0.8, 1.3, lambda n: n["yak_far"] / YAKUTSK[1])
    row("4. Yakutsk's 25-300 km trips a resident over Russia's", None, 1 / 3, lambda n: n["yak_near"] / n["ru_near"])
    inside = lambda n: sum(lo <= v <= hi for c in n["shares"].values() for v, lo, hi in c.values()) / sum(len(c) for c in n["shares"].values())
    row("5. Share of (country, purpose) shares past 100 km inside the rows' range (US, FR, GB, JP)", 1.0, 1.0, inside)
    odd = lambda n: odd_places(n["top"])[0]
    row(f"6. Of the {TOP} biggest places, the share with arrivals a resident outside 1/4-4x of their median", 0.0, 0.0, odd)
    for c in ABROAD:
        row(f"Carbon: trips abroad, {c}, model over rows", 0.8, 1.25, lambda n, c=c: n["abroad"][c][0] / n["abroad"][c][1])
    for t in TOWNS:
        row(f"Carbon: {t}, arrivals over visitors a day x {TOWN_SHARE}", 0.8, 1.25, lambda n, t=t: n["towns"][t][0] / n["towns"][t][2])
    row("Carbon: Rio - Sao Paulo and Rio - Campinas summed, over counts (floors)", 1.0, 1.25, lambda n: psum(n, BRAZIL))
    L += ["", "Three purposes against four, Japan's MLIT pairs (model over count; the spread is the typical gap about the median):", ""]
    for s in sets:
        m, g, k = spread(nums[s]["jp_pairs"])
        L.append(f"- {s}: median {m:.2f}, spread {g:.0%}, {k} pairs")
    for s in sets:
        n = nums[s]
        L += ["", f"### The numbers behind, {s} purposes", ""]
        L.append("Best fits: " + "; ".join(f"{p} {sh} {fo} (AICc {a:.1f}, gap {math.expm1(rms):.0%}; " + ", ".join(f"{k} {v:.3g}" for k, v in x.items()) + f", rate {rate:.4g})"
                                         for p, (sh, fo, x, rate, a, rms) in n["best"].items()))
        L.append("Bands, model / row: " + "; ".join(f"{i} {m:.5f} / {v:.5f}" for i, (m, v) in n["bands"].items())
                 + "; the US rows without commuting (the purpose rows summed): " + ", ".join(f"{i} {v:.5f}" for i, v in n["bands_rows"].items()))
        L.append(f"France 300 km+: model {n['fr']:.5f}, {n['fr'] / FR_300_UP_EMP:.2f}x stage 0's EMP microdata without commuting ({FR_300_UP_EMP})")
        L.append("Trips abroad a resident a day, model / rows: " + "; ".join(f"{c} {m:.5f} / {v:.5f}" for c, (m, v) in n["abroad"].items()))
        L.append("Pairs, model / count: " + "; ".join(f"{i} {m:,.0f} / {v:,.0f}" for i, (m, v) in n["pairs"].items()))
        L.append(f"Yakutsk: {n['yak_far']:,.0f} trips a day with places 300 km+ away; 25-300 km {n['yak_near']:.5f} a resident against Russia's {n['ru_near']:.5f}")
        L.append("Towns, arrivals (tourism alone) / visitors a day x 0.8: " + "; ".join(f"{t} {a:,.0f} ({b:,.0f}) / {v:,.0f}" for t, (a, b, v) in n["towns"].items()))
        L.append("Shares past 100 km, model (rows' range): " + "; ".join(f"{c} " + ", ".join(f"{p} {v:.0%} ({lo:.0%}-{hi:.0%})" for p, (v, lo, hi) in sh.items()) for c, sh in n["shares"].items()))
        share, med, lows, highs = odd_places(n["top"])
        fmt = lambda e: f"{e[0]} {e[2] / e[1]:.4f} (tourism {e[3] / e[2]:.0%})"
        L.append(f"The {TOP} biggest places' arrivals a resident a day: median {med:.4f}; lowest " + ", ".join(map(fmt, lows)) + "; highest " + ", ".join(map(fmt, highs)))
    return L


def odd_places(top, k=5):
    """(share of places with arrivals a resident outside 1/4-4x of the median, the median, the k lowest, the k
    highest) for `numbers`' top rows."""
    per = np.array([a / p for _, p, a, _ in top])
    med = float(np.median(per))
    o = np.argsort(per)
    return float(np.mean((per < med / 4) | (per > med * 4))), med, [top[i] for i in o[:k]], [top[i] for i in o[::-1][:k]]
