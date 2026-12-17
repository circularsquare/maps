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
  km^-a exp(-km / L).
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
INCOME_POWER = {"social": 0.5, "business": 1.0, "tourism": 1.1, "outings": 0.7}
DRAW_KINDS = ("people", "jobs", "visitors")
DRAWS = {"social": {"people": 1.0}, "business": {"jobs": 1.0}, "tourism": {"visitors": 1.0, "people": "city"},
         "outings": {"people": 1.0, "jobs": 1.0}}
SHAPES = {"power": ("a",), "exp": ("log10_L",), "cutoff": ("a", "log10_L")}
FORMS = {"saturating": "log10_stay", "power": "k"}
# bounds and starting points of each fitted number; stay is over `typical`, city in people per visitor a day
BOUNDS = {"a": (0.0, 5.0), "log10_L": (0.5, 5.0), "log10_stay": (-8.0, 4.0), "k": (-1.0, 3.0), "city": (-7.0, 1.0)}
STARTS = {"a": (0.5, 1.5, 3.0), "log10_L": (1.7, 2.5, 3.3), "log10_stay": (-3.0, 0.0), "k": (0.0, 0.7), "city": (-4.0, -2.0)}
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


class Hist:
    """Per origin (the field's r4 cells of `codes`): people, income, country, and each draw's sum per distance bin,
    at home (`home`) and abroad times the border factor (`abroad`), each {kind: (origins, bins)}."""

    def __init__(self, F, draws, codes, log=print):
        wf, rule = F.wf, F.rule
        iso = [c["iso2"] for c in wf.countries]
        lv = [wf.r5, wf.r4, wf.r3]
        up = {k: F.up(np.asarray(draws[k], float)) for k in DRAW_KINDS}
        self.on = tuple(rule["onset_km"])
        o = np.concatenate([np.nonzero((wf.r4.country == iso.index(c)) & (wf.r4.pop > 0))[0] for c in codes])
        self.code = np.array([iso[c] for c in wf.r4.country[o]])
        self.pop, self.inc = wf.r4.pop[o].astype(float), F.inc[1][o]
        nb = len(CENTRES)
        self.home = {k: np.zeros((len(o), nb)) for k in DRAW_KINDS}
        self.abroad = {k: np.zeros((len(o), nb)) for k in DRAW_KINDS}
        for n, i in enumerate(o):
            if n % 500 == 0:
                log(f"  origins {n}/{len(o)}")
            ci = int(wf.r4.country[i])
            parts = cells_around(wf, wf.r4.lon[i], wf.r4.lat[i])
            d = np.concatenate([p[2] for p in parts])
            c = np.concatenate([lv[l].country[ix] for l, ix, _ in parts])
            b = np.where(c == ci, 1.0, np.maximum(F.floor[ci, c], rule["border"] * self.inc[n] ** rule["border_eps"]))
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
        for kind, w in DRAWS[purpose].items():
            w = 10.0 ** x["city"] if w == "city" else w
            h, a = h + w * self.home[kind], a + w * self.abroad[kind]
        return h, a


def curve(shape, x, km, on=(25.0, 50.0)):
    """The distance curve at `km`: the 25-50 km start times the shape (x: its numbers by SHAPES' names)."""
    ramp = np.clip((np.asarray(km, float) - on[0]) / (on[1] - on[0]), 0, 1)
    km = np.asarray(km, float)
    g = np.ones_like(km)
    if "a" in SHAPES[shape]:
        g = g * km ** -x["a"]
    if "log10_L" in SHAPES[shape]:
        g = g * np.exp(-km / 10.0 ** x["log10_L"])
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


def predict(h, purpose, shape, form, x, rate=1.0):
    """({country: trips a resident on the average day to home destinations, per BANDS}, {country: the people-weighted
    stay-home term}, {country: trips a resident on the average day abroad})."""
    home, abroad = h.mix(purpose, x)
    f = curve(shape, x, CENTRES, h.on)
    hf = home * f
    reach = hf.sum(axis=1) + abroad @ f
    mine = np.isin(h.code, FIT)
    w = h.pop[mine]
    typical = float(np.exp(np.sum(w * np.log(np.maximum(reach[mine], 1e-300))) / w.sum()))
    s = stay_term(form, x, reach, typical)
    per = rate * h.inc ** INCOME_POWER[purpose] * s / np.where(reach > 0, reach, 1.0)
    bands = np.zeros((len(reach), len(BANDS)))
    for k in range(len(BANDS)):
        bands[:, k] = hf[:, h.band_of == k].sum(axis=1) * per
    away = (abroad @ f) * per
    out, kept, out_abroad = {}, {}, {}
    for c in np.unique(h.code):
        m = h.code == c
        out[c] = (h.pop[m] @ bands[m]) / h.pop[m].sum()
        kept[c] = float(h.pop[m] @ s[m] / h.pop[m].sum())
        out_abroad[c] = float(h.pop[m] @ away[m] / h.pop[m].sum())
    return out, kept, out_abroad


# --- the rows and the fit ---

def sample_noise(row):
    """A row's sampling noise in log terms, 1 / sqrt(its sample count), from its steps; NOISE_DEFAULT if none."""
    m = re.search(r"([\d,]+) sample (?:trips|legs)", row.get("steps", ""))
    return 1.0 / math.sqrt(int(m.group(1).replace(",", ""))) if m else NOISE_DEFAULT


def purpose_rows(purpose, countries=FIT, data=None, weigh="countries"):
    """[(country, band indices, value, weight, noise, id)] for one purpose's domestic rows. A shown row weighs 0.
    `weigh` (WEIGHS): "countries", each country's fitted rows together weigh the same, so a survey's finer bands
    don't outvote another's; "rows", each fitted row weighs the same. Either way the weights sum to the fitted rows."""
    if weigh not in WEIGHS:
        raise ValueError(f"weigh {weigh!r} is not one of {WEIGHS}")
    out = []
    for c in countries:
        try:
            rs = survey_targets.rows(c, "domestic", edges=list(EDGES), purpose=purpose, data=data)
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


def fit_all(h, weigh="countries", data=None, log=print):
    """Every purpose x shape x form, on FIT's rows: {(purpose, shape, form): fit}."""
    out = {}
    for p in PURPOSES:
        rows = purpose_rows(p, data=data, weigh=weigh)
        for shape in SHAPES:
            for form in FORMS:
                out[p, shape, form] = r = fit(h, p, shape, form, rows)
                log(f"{p:9s} {shape:6s} {form:10s} rms {r['rms']:.3f} falloff {r['falloff']:.2f} {r['x']}")
    return out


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
    best = {p: min((fits[p, s, f] for s in SHAPES for f in FORMS), key=aicc) for p in PURPOSES}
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
