"""T-6730 preview: turn the design round's outputs into gtmdview/plan-countries.json and plan-places.json (the twtrips
page's "Before and after", "Airports" and "Visitors" tabs).

    venv/Scripts/python.exe trainworld/tools/gtmdview_plan.py     (from the tree root; about 10 min, one core)

Inputs: the round's scratch folder (ROUND: stage1.npz, fit.npz, fit4c.npz, visitors.npz, terms.npz; its stage scripts
say how they were made), the market rows and rule as committed (the round read the same), and FR24
(flights/routes_fr24.json). Place-pair trips are worked out again here as the round's stage5.py did, for every pair at
once, so the page's flight pairs and airport catchments come from one matrix. Read-only on the pipeline.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import json  # noqa: E402
import sys  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "gtmdview"
sys.path.insert(0, str(HERE.parent / "pipeline"))
import borders  # noqa: E402
import longtrip_fit as fit  # noqa: E402
import world_field as W  # noqa: E402
from progress import Progress, line_buffered  # noqa: E402


def found(rel):
    return next(root / rel for root in HERE.parents if (root / rel).exists())


ROUND = found("artifacts/trainworld/scratch/t6730")
FR24 = found("flights/routes_fr24.json")
AIR_KM, FALL_KM, NEAREST_KM = 150.0, 50.0, 75.0  # plan part 2; the explorer's nearest-place mapping
OVERNIGHT = {("DE", "AT"): 11.718, ("DE", "IT"): 11.633, ("DE", "NL"): 7.091, ("DE", "FR"): 6.468, ("DE", "CH"): 3.348,
             ("DE", "PL"): 3.126, ("CA", "US"): 22.3, ("MX", "US"): 19.6}  # millions of visits a year (stage4c)
EU_RATIO = float(np.median([11.718 / 144.53, 7.091 / 120.85, 6.468 / 26.27, 3.348 / 35.90, 3.126 / 35.82]))
SOURCES = ["gtmd", "gtmd-crossings", "survey", "eurostat-standin", "air", "default", "land", "closed"]


def g3(x):
    x = float(x)
    return 0 if x == 0 or not np.isfinite(x) else float(f"{x:.3g}")


def col(xs, f=g3):
    return [f(x) for x in xs]


def countries(m, wf, R, ci, log):
    """Origin x destination country cells: today, after (at the round's s), GTMD, fit source, factor."""
    z1, f4 = np.load(ROUND / "stage1.npz"), np.load(ROUND / "fit4c.npz")
    M0, vf, v, A, pp, popA = z1["M"], z1["vf"], z1["v"], z1["A"], z1["pp"], z1["popA"]
    b, Mn, has, s0, neighbour = f4["b"], f4["Mn"], f4["has"], float(f4["s"]), f4["neighbour"]
    tau = np.load(ROUND / "fit.npz")["tau"]
    iso2 = [c["iso2"] for c in wf.countries]
    of2 = {c: k for k, c in enumerate(iso2)}
    nc = len(iso2) + 1
    off = ~np.eye(nc, dtype=bool)
    far = off & ~neighbour
    game = pp > 0
    real = vf * 2 / 365
    # the round's targets (stage4c), to name what each pair was fitted to
    tot = np.nan_to_num(real) + np.nan_to_num(real.T)
    share = np.where(np.isfinite(real) & (tot > 0), np.nan_to_num(real) / np.where(tot > 0, tot, 1),
                     popA[:, None] / (popA[:, None] + popA[None, :] + 1e-9))
    air_dir = A * share * (1 - tau)[:, None] * (1 - tau)[None, :]
    T = real.copy()
    survey = np.zeros((nc, nc), bool)
    for (a, c), x in OVERNIGHT.items():
        T[of2[a], of2[c]] = x * 1e6 * 2 / 365
        survey[of2[a], of2[c]] = True
    floor = far & (air_dir > np.nan_to_num(T))
    T = np.where(floor, air_dir, T)
    eu = np.array([c in set(R["open_area"]) for c in iso2] + [False])
    standin = neighbour & eu[:, None] & eu[None, :] & ~survey & np.isfinite(real)
    T = np.where(standin, real * EU_RATIO, T)
    closed = np.zeros((nc, nc), bool)
    bd = borders.load()
    for a in m.codes:
        for k, c in enumerate(iso2):
            if a != c and borders.national(a, c, bd) == 0.0:
                closed[of2[a], k] = True
    src = np.full((nc, nc), SOURCES.index("default"))
    src[neighbour] = SOURCES.index("land")
    src[has] = SOURCES.index("gtmd")
    src[has & np.isnan(v)] = SOURCES.index("gtmd-crossings")
    src[has & floor] = SOURCES.index("air")
    src[has & standin] = SOURCES.index("eurostat-standin")
    src[has & survey] = SOURCES.index("survey")
    src[closed] = SOURCES.index("closed")
    iso3 = [c.get("iso3") or c["iso2"] for c in wf.countries]
    per_m = lambda x, p: x / p * 1e6 if p > 0 else 0.0
    out, totals, names = {}, {}, {}
    for a in np.nonzero(game)[0]:
        if a == nc - 1:
            continue
        cells = {}
        for k in range(nc - 1):
            if k == a:
                continue
            today, after = per_m(M0[a, k], pp[a]), per_m(Mn[a, k], pp[a])
            gt = per_m(real[a, k], popA[a]) if np.isfinite(real[a, k]) else None
            if max(today, after, gt or 0) < 0.01:
                continue
            row = [g3(today), g3(after), None if gt is None else g3(gt), int(src[a, k]), g3(b[a, k])]
            if has[a, k] and (survey | floor | standin)[a, k]:
                row.append(g3(per_m(T[a, k], popA[a])))
            cells[iso3[k]] = row
        out[iso3[a]] = cells
        # four digits, as the plan's table
        totals[iso3[a]] = [float(f"{x:.4g}") for x in (
            per_m(M0[a].sum() - M0[a, a], pp[a]), per_m(Mn[a].sum() - Mn[a, a], pp[a]),
            per_m(np.nansum(real[a]), popA[a]), Mn[a, a] / M0[a, a] - 1 if M0[a, a] > 0 else 0)]
    for c, k in zip(iso3, range(nc - 1)):
        names[c] = wf.countries[k].get("name") or c
    for c in ("JPN", "USA", "FRA", "GBR"):
        log(f"{c}: abroad a resident a day today {totals[c][0] / 1e6:.5f}, after {totals[c][1] / 1e6:.5f}, "
            f"GTMD {totals[c][2] / 1e6:.5f}, domestic {totals[c][3]:+.1%}")
    return dict(s0=s0, sources=SOURCES, cells=out, totals=totals, names=names)


def place_pairs(m, R, ci, iso2, log):
    """Average-day trips both ways between every two places, today and after the plan (stage5.py `pair`)."""
    f4, vz = np.load(ROUND / "fit4c.npz"), np.load(ROUND / "visitors.npz")
    bA, sg, st = f4["b"], f4["sg"], f4["st"]
    E, kappa = vz["E"], float(vz["kappa"])
    n = len(m.ids)
    floor = borders.long_floor_matrix(R, iso2)
    gen = R["border"] * m.inc ** R["border_eps"]
    off_c = set(R.get("pull_off", ()))
    vis = np.where(m.ta > 0, (m.ta + kappa * E) / np.where(m.ta > 0, m.ta, 1), 1.0)
    every = np.arange(n)
    Db, Da = np.zeros((n, n), np.float32), np.zeros((n, n), np.float32)
    near = []
    with Progress("place rows", n) as p:
        for i in range(n):
            p.count, p.label = i, m.ids[i]
            d = m.km(i, every)
            gr, tl = m.directed(R, i, every, d, m.g[i], m.t[i])
            Db[i] = gr + tl
            same = ci == ci[i]
            b_old = np.maximum(floor[ci[i], ci], gen[i])
            r = np.where(same, 1.0, np.where(b_old > 0, bA[ci[i], ci] / np.where(b_old > 0, b_old, 1), 0.0))
            gam = 0.0 if m.codes[m.c[i]] in off_c else np.where(same, R.get("pull_gamma", 0.0), R.get("pull_gamma_x", 0.0))
            pull = np.where(m.px > 0, np.expm1(gam * m.px), 0.0)
            Da[i] = gr * r * sg[i] + tl / (1 + pull) * r * st[i] * vis
            near += [(i, int(j)) for j in np.nonzero((d < R["near_km"]) & (every > i))[0]]
    Pb, Pa = Db + Db.T, Da + Da.T
    del Db, Da
    place = [int(m.rows[z]["place"]) for z in m.ids]
    for i, j in near:
        v = m.near[i].get(place[j])
        if v is None:
            v = m.near[j].get(place[i], 0.0)
        was = float(Pb[i, j])
        Pb[i, j] = Pb[j, i] = 2 * v
        Pa[i, j] = Pa[j, i] = 2 * v * float(Pa[i, j]) / was if was > 0 else 2 * v
    log(f"near pairs {len(near)}; reading each place's touristiness")
    tour = np.zeros(n)
    with Progress("place tours", n) as p:
        for i in range(n):
            p.count, p.label = i, m.ids[i]
            tour[i] = m.tour(i)
    day = (m.day * (1 + m.tilt * (tour[:, None] + tour[None, :]))).astype(np.float32)
    Pb *= day
    Pa *= day
    np.fill_diagonal(Pb, 0)
    np.fill_diagonal(Pa, 0)
    return Pb, Pa, E, kappa, vz["arr"]


def verdict(ratio):
    return "past" if ratio < 1 else "near" if ratio <= 1.25 else "ok"


def places_json(m, wf, R, ci, iso2, log):
    reg = json.loads(fit.REG.read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in reg["cities"]}
    iso3 = [c.get("iso3") or c["iso2"] for c in wf.countries]
    Pb, Pa, E, kappa, arr = place_pairs(m, R, ci, iso2, log)
    n = len(m.ids)
    fr = json.loads(FR24.read_text(encoding="utf8"))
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
    for x in range(len(codes)):
        d = W.km(plon[x], plat[x], m.lon, m.lat)
        k = int(d.argmin())
        if d[k] <= NEAREST_KM:
            nearest[x] = k
    pair_real = Counter()
    for (x, y), v in route.items():
        i, j = nearest[x], nearest[y]
        if i >= 0 and j >= 0 and i != j:
            pair_real[tuple(sorted((int(i), int(j))))] += v
    pairs = sorted(pair_real)
    pair_at = {q: k for k, q in enumerate(pairs)}
    counts = {k: Counter() for k in ("today", "after", "today abroad", "after abroad")}
    for (i, j) in pairs:
        for k, P in (("today", Pb), ("after", Pa)):
            v = verdict(P[i, j] / pair_real[(i, j)])
            counts[k][v] += 1
            if ci[i] != ci[j]:
                counts[k + " abroad"][v] += 1
    log(f"flight place pairs {len(pairs)}: " + "; ".join(f"{k} {dict(v)}" for k, v in counts.items()))
    # catchments: a place's far trips split over the airports within 150 km by passengers x exp(-km / 50)
    share = [[] for _ in codes]
    for i in range(n):
        d = W.km(m.lon[i], m.lat[i], plon, plat)
        w = np.where((d <= AIR_KM) & (pax > 0), pax * np.exp(-d / FALL_KM), 0.0)
        if w.sum() > 0:
            for x in np.nonzero(w)[0]:
                share[x].append((i, w[x] / w.sum()))
    cx = [(np.array([i for i, _ in s], int), np.array([w for _, w in s])) for s in share]
    rows = {k: [] for k in ("x", "y", "real", "pair", "cb", "cah", "caa")}
    for (x, y), v in sorted(route.items(), key=lambda kv: -kv[1]):
        (ix, sx), (iy, sy) = cx[x], cx[y]
        cb = cah = caa = 0.0
        if len(ix) and len(iy):
            w = np.outer(sx, sy)
            keep = ix[:, None] != iy[None, :]
            cross = ci[ix][:, None] != ci[iy][None, :]
            if pc[x] != pc[y]:
                keep &= cross
            sub_b, sub_a = Pb[np.ix_(ix, iy)], Pa[np.ix_(ix, iy)]
            cb = float((w * sub_b * keep).sum())
            cah = float((w * sub_a * (keep & ~cross)).sum())
            caa = float((w * sub_a * (keep & cross)).sum())
        i, j = nearest[x], nearest[y]
        q = tuple(sorted((int(i), int(j))))
        for k, val in zip(rows, (x, y, g3(v), pair_at.get(q, -1) if i >= 0 and j >= 0 else -1, g3(cb), g3(cah), g3(caa))):
            rows[k].append(val)
    # the plan's named pairs, to check against stage5.log
    for a, c in (("par", "mae"), ("mad", "hud"), ("nyc", "abw"), ("lah", "riy"), ("lon", "par")):
        i, j = m.at[a], m.at[c]
        q = tuple(sorted((i, j)))
        ai, aj = ({int(x) for x in np.nonzero((W.km(m.lon[k], m.lat[k], plon, plat) <= NEAREST_KM) & (pax > 0))[0]}
                  for k in (i, j))
        sel = [k for k, (x, y) in enumerate(zip(rows["x"], rows["y"])) if x in ai and y in aj or x in aj and y in ai]
        log(f"{names[a]} - {names[c]}: real {pair_real.get(q, 0):,.0f}, today {Pb[i, j]:,.0f}, after {Pa[i, j]:,.0f}; "
            f"catchments real {sum(rows['real'][k] for k in sel):,.0f}, today {sum(rows['cb'][k] for k in sel):,.0f}, "
            f"after {sum(rows['cah'][k] + rows['caa'][k] for k in sel):,.0f}")
    airports = []
    for x, k in enumerate(codes):
        lon, lat, city, country, *_ = fr["airports"][k]
        order = np.argsort(-cx[x][1])
        airports.append([k, city, country, round(lon, 3), round(lat, 3), g3(pax[x]), int(nearest[x]),
                         [int(cx[x][0][o]) for o in order], [round(float(cx[x][1][o]), 3) for o in order]])
    vis_rows = np.nonzero((E > 0) | (m.px > 0))[0]
    gx, gh = R.get("pull_gamma_x", 0.0), R.get("pull_gamma", 0.0)
    ta = m.ta[vis_rows]
    visitors = dict(
        place=[int(i) for i in vis_rows], arrivals=col(arr[vis_rows]), visitors=col(E[vis_rows]),
        pull=col(np.where(ta > 0, 1 + kappa * E[vis_rows] / np.where(ta > 0, ta, 1), 1)),
        abroad=col(np.exp(gx * m.px[vis_rows])), home=col(np.exp(gh * m.px[vis_rows])))
    places = dict(id=list(m.ids), name=[names.get(z, z) for z in m.ids], lon=col(m.lon, lambda x: round(float(x), 3)),
                  lat=col(m.lat, lambda x: round(float(x), 3)), people=col(m.pop), country=[iso3[k] for k in ci])
    # six digits, so the page's past / near / ok counts come out as the plan's
    g6 = lambda x: float(f"{float(x):.6g}")
    explorer = dict(i=[i for i, _ in pairs], j=[j for _, j in pairs], real=col((pair_real[q] for q in pairs), g6),
                    today=col((Pb[i, j] for i, j in pairs), g6), after=col((Pa[i, j] for i, j in pairs), g6))
    return dict(kappa=round(kappa, 1), pull_off=sorted(R.get("pull_off", ())), places=places, airports=airports,
                routes=rows, pairs=explorer, visitors=visitors)


def main():
    line_buffered()
    log = lambda *a: print(*a, flush=True)
    m = fit.Market()
    wf = W.load()
    R = m.rule
    iso2 = [c["iso2"] for c in wf.countries]
    terms = np.load(ROUND / "terms.npz")
    if list(terms["ids"]) != m.ids:
        raise SystemExit("the market rows changed since the design round: its per-place outputs no longer line up")
    ci = terms["cidx"]
    out = {"plan-countries.json": countries(m, wf, R, ci, log), "plan-places.json": places_json(m, wf, R, ci, iso2, log)}
    for name, data in out.items():
        path = OUT / name
        path.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf8")
        log(f"{name}: {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
