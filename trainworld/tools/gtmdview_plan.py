"""gtmdview/plan-countries.json and plan-places.json: the twtrips page's "Before and after", "Airports" and "Visitors".

    venv/Scripts/python.exe trainworld/tools/gtmdview_plan.py     (from the tree root; about 10 min, two cores)

After is the game as compared with real: every trip comes from `longtrip_fit.Market.legs`, on the market rows and the registry's rule.
border_factors.json (border_fit.py) says what each country pair's number is and what set it; GTMD's figures come from
border_fit's inputs and flights from FR24 (flights/routes_fr24.json).
Before is the market ahead of the long trips switch (T-7790), whose rule is gone from the code. Its figures live only in
the two files, so each run reads them there and writes them back; a place or pair that is new since then has none.
"""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "gtmdview"
sys.path.insert(0, str(HERE.parent / "pipeline"))
import border_fit  # noqa: E402  (sets the thread cap before numpy loads)
import numpy as np  # noqa: E402
import longtrip_fit as fit  # noqa: E402
import world_field as W  # noqa: E402
from progress import Progress, line_buffered  # noqa: E402

AIR_KM, FALL_KM, NEAREST_KM = 150.0, 50.0, 75.0  # a catchment's reach and fall; the explorer's nearest-place mapping


def g3(x):
    x = float(x)
    return 0 if x == 0 or not np.isfinite(x) else float(f"{x:.3g}")


def col(xs, f=g3):
    return [f(x) for x in xs]


def log(*a):
    print(*a, flush=True)


def countries(inp, old):
    """Origin x destination country cells, a day per million residents: before, after, GTMD's own figure, source, the
    pair's number and, where a figure other than GTMD set it, the target; each origin's people in millions and totals,
    and the world's."""
    table = json.loads(border_fit.OUT.read_text(encoding="utf8"))
    n, iso3, pp = inp.n, inp.iso3, inp.pp
    after = border_fit.game_from_rows(inp)
    real = inp.gtmd_visits * 2 / 365
    per_m = lambda x, p: x / p * 1e6 if p > 0 else 0.0
    out, totals, millions = {}, {}, {}
    for a in np.nonzero(pp > 0)[0]:
        cells, was = {}, old["cells"].get(iso3[a], {})
        for k in range(n):
            if k == a:
                continue
            before, aft = was.get(iso3[k], [0])[0], per_m(after[a, k], pp[a])
            gt = per_m(real[a, k], inp.popA[a]) if np.isfinite(real[a, k]) else None
            if max(before, aft, gt or 0) < 0.01:
                continue
            key = f"{inp.iso2[a]}>{inp.iso2[k]}"
            source = table["sources"].get(key, "none")
            row = [before, g3(aft), None if gt is None else g3(gt), border_fit.SRC[source], table["factors"].get(key, 0)]
            if source != "gtmd" and key in table["targets"]:
                row.append(table["targets"][key])
            cells[iso3[k]] = row
        out[iso3[a]], millions[iso3[a]] = cells, round(pp[a] / 1e6, 4)
        totals[iso3[a]] = [old["totals"].get(iso3[a], [0])[0]] + [float(f"{x:.4g}") for x in (
            per_m(after[a].sum(), pp[a]), per_m(np.nansum(real[a]), inp.popA[a]))]
    names = {c: inp.wf.countries[k].get("name") or c for k, c in enumerate(iso3)}
    for c in ("JPN", "USA", "FRA", "GBR", "SRB", "POL"):
        log(f"{c}: abroad a resident a day before {totals[c][0] / 1e6:.5f}, after {totals[c][1] / 1e6:.5f}, "
            f"GTMD {totals[c][2] / 1e6:.5f}")
    world = [old["world"][0], round(float(after.sum()))]
    log(f"world: abroad a day before {world[0]:,}, after {world[1]:,}")
    return dict(world=world, sources=border_fit.SOURCES, cells=out, totals=totals, millions=millions, names=names)


def place_trips(m):
    """Average-day trips both ways between every two places, and each place's faraway visitors a day from abroad."""
    n = len(m.ids)
    P, visitors, tour = np.zeros((n, n), np.float32), np.zeros(n), np.zeros(n)
    with Progress("place rows", n) as p:
        for i in range(n):
            p.count, p.label = i, m.ids[i]
            js, _, home, legs, unassigned = m.legs(i)
            P[i, js] = fit.whole(legs) + unassigned
            visitors[js] += np.where(home, 0.0, legs[1]) * m.day
            tour[i] = m.tour(i)
    P += P.T.copy()
    P *= m.average_day(tour[:, None], tour[None, :]).astype(np.float32)
    return P, visitors


def verdict(ratio):
    return "past" if ratio < 1 else "near" if ratio <= 1.25 else "ok"


def places_json(m, wf, ci, iso3, old):
    reg = json.loads(fit.REG.read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in reg["cities"]}
    P, visitors = place_trips(m)
    fr = json.loads(fit.market_zones.flights().read_text(encoding="utf8"))
    codes = list(fr["airports"])
    at = {k: x for x, k in enumerate(codes)}
    pax = np.zeros(len(codes))
    route = Counter()
    for a, b, k, *_ in fr["routes"]:
        if a in at and b in at:
            pax[at[a]] += k / 365 / 1.3
            pax[at[b]] += k / 365 / 1.3
            route[tuple(sorted((at[a], at[b])))] += k / 365 / 1.3
    plon = np.array([fr["airports"][k][0] for k in codes])
    plat = np.array([fr["airports"][k][1] for k in codes])
    pc = np.array([wf.locate(x, y)[0] for x, y in zip(plon, plat)])
    # the explorer's mapping: each airport to the nearest place within 75 km
    nearest = np.full(len(codes), -1)
    # catchments: a place's far trips split over the airports within 150 km by passengers x exp(-km / 50)
    share = [[] for _ in codes]
    D = np.array([W.km(x, y, m.lon, m.lat) for x, y in zip(plon, plat)])
    close = D.argmin(1)
    reach = D[np.arange(len(codes)), close] <= NEAREST_KM
    nearest[reach] = close[reach]
    w = np.where((D <= AIR_KM) & (pax[:, None] > 0), pax[:, None] * np.exp(-D / FALL_KM), 0.0)
    total = w.sum(0)
    for x, i in np.argwhere(w > 0):
        share[x].append((i, w[x, i] / total[i]))
    cx = [(np.array([i for i, _ in s], int), np.array([v for _, v in s])) for s in share]

    pair_real = Counter()
    for (x, y), v in route.items():
        i, j = nearest[x], nearest[y]
        if i >= 0 and j >= 0 and i != j:
            pair_real[tuple(sorted((int(i), int(j))))] += v
    pairs = sorted(pair_real)
    pair_at = {q: k for k, q in enumerate(pairs)}
    ids, was = old["places"]["id"], old["pairs"]
    pair_was = {frozenset((ids[i], ids[j])): v for i, j, v in zip(was["i"], was["j"], was["before"])}
    pair_before = [pair_was.get(frozenset((m.ids[i], m.ids[j]))) for i, j in pairs]
    counts = Counter()
    for (i, j), b in zip(pairs, pair_before):
        for k, v in (("before", b), ("after", P[i, j])):
            if v is not None:
                counts[k, verdict(v / pair_real[(i, j)])] += 1
    log(f"flight place pairs {len(pairs)}, {sum(b is None for b in pair_before)} with no figure from before: "
        + ", ".join(f"{' '.join(k)} {v:,}" for k, v in sorted(counts.items())))

    ports, was = [a[0] for a in old["airports"]], old["routes"]
    route_was = {frozenset((ports[x], ports[y])): v for x, y, v in zip(was["x"], was["y"], was["before"])}
    rows = {k: [] for k in ("x", "y", "real", "pair", "before", "after")}
    for (x, y), v in sorted(route.items(), key=lambda kv: -kv[1]):
        (ix, sx), (iy, sy) = cx[x], cx[y]
        after = 0.0
        if len(ix) and len(iy):
            keep = ix[:, None] != iy[None, :]
            if pc[x] != pc[y]:
                keep &= ci[ix][:, None] != ci[iy][None, :]
            after = float((np.outer(sx, sy) * P[np.ix_(ix, iy)] * keep).sum())
        q = tuple(sorted((int(nearest[x]), int(nearest[y]))))
        for k, val in zip(rows, (x, y, g3(v), pair_at.get(q, -1), route_was.get(frozenset((codes[x], codes[y]))), g3(after))):
            rows[k].append(val)
    log(f"routes {len(rows['x'])}, {rows['before'].count(None)} with no figure from before")
    airports = []
    for x, k in enumerate(codes):
        lon, lat, city, country, *_ = fr["airports"][k]
        order = np.argsort(-cx[x][1])
        airports.append([k, city, country, round(lon, 3), round(lat, 3), g3(pax[x]), int(nearest[x]),
                         [int(cx[x][0][o]) for o in order], [round(float(cx[x][1][o]), 3) for o in order]])
    holiday = np.array([m.rows[z].get("hx", 0.0) for z in m.ids])
    drawn = np.flatnonzero(holiday > 0)
    places = dict(id=list(m.ids), name=[names.get(z, z) for z in m.ids], lon=col(m.lon, lambda x: round(float(x), 3)),
                  lat=col(m.lat, lambda x: round(float(x), 3)), people=col(m.pop), country=[iso3[k] for k in ci])
    # six digits, so a pair's past / near / ok comes out the same on the page
    g6 = lambda x: float(f"{float(x):.6g}")
    explorer = dict(i=[i for i, _ in pairs], j=[j for _, j in pairs], real=col((pair_real[q] for q in pairs), g6),
                    before=pair_before, after=col((P[i, j] for i, j in pairs), g6))
    return dict(places=places, airports=airports, routes=rows, pairs=explorer,
                visitors=dict(place=[int(i) for i in drawn], visitors=col(visitors[drawn]), holiday=col(holiday[drawn])))


def main():
    line_buffered()
    inp = border_fit.Inputs()
    for name, make in (("plan-countries.json", lambda old: countries(inp, old)),
                       ("plan-places.json", lambda old: places_json(inp.m, inp.wf, inp.ci, inp.iso3, old))):
        path = OUT / name
        data = make(json.loads(path.read_text(encoding="utf8")))
        path.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf8")
        log(f"{name}: {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
