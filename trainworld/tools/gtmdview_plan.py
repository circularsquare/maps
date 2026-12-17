"""T-6730 preview: gtmdview/plan-countries.json and plan-places.json (the twtrips page's "Before and after",
"Airports" and "Visitors" tabs).

    venv/Scripts/python.exe trainworld/tools/gtmdview_plan.py     (from the tree root; about 10 min, one core)

Inputs: "Before and after" reads pipeline/border_factors.json (border_fit.py) and border_fit's unit and today's legs.
The other two tabs read the round's scratch folder (ROUND: fit4c.npz, visitors.npz, terms.npz; its stage scripts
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
import border_fit  # noqa: E402
import borders  # noqa: E402
import longtrip_fit as fit  # noqa: E402
import world_field as W  # noqa: E402
from progress import Progress, line_buffered  # noqa: E402


def found(rel):
    return next(root / rel for root in HERE.parents if (root / rel).exists())


ROUND = found("artifacts/trainworld/scratch/t6730")
FR24 = found("flights/routes_fr24.json")
AIR_KM, FALL_KM, NEAREST_KM = 150.0, 50.0, 75.0  # plan part 2; the explorer's nearest-place mapping


def g3(x):
    x = float(x)
    return 0 if x == 0 or not np.isfinite(x) else float(f"{x:.3g}")


def col(xs, f=g3):
    return [f(x) for x in xs]


def countries(m, log):
    """Origin x destination country cells from border_fit's table (pipeline/border_factors.json) and its unit and
    today's legs: today, after (the game's factors), GTMD, source, factor, real factor and, where a figure other than
    GTMD set it, the target. The page's dial moves each pair along the line from real to after (the lift is linear in
    lambda). Trips at home do not move (the factors apply after the normalisers)."""
    table = json.loads(border_fit.OUT.read_text(encoding="utf8"))
    inp = border_fit.Inputs(m)
    n, code, iso3, pp = inp.n, inp.iso2, inp.iso3, inp.pp
    level, f = np.zeros((n, n)), np.zeros((n, n))
    src = np.full((n, n), border_fit.SRC["default"])
    target = np.full((n, n), np.nan)
    at = {c: k for k, c in enumerate(code)}
    for key, x in table["factors"].items():
        a, b = (at[c] for c in key.split(">"))
        level[a, b], f[a, b], src[a, b] = x, table["fitted"][key], border_fit.SRC[table["sources"][key]]
        target[a, b] = table["targets"].get(key, np.nan)
    after, real1 = level * inp.U, f * inp.U
    real = inp.gtmd_visits * 2 / 365
    per_m = lambda x, p: x / p * 1e6 if p > 0 else 0.0
    shown_target = ~np.isin(src, [border_fit.SRC["gtmd"], border_fit.SRC["gtmd-crossings"]])
    out, totals = {}, {}
    for a in np.nonzero(pp > 0)[0]:
        cells = {}
        for k in range(n):
            if k == a:
                continue
            today, aft = per_m(inp.M0[a, k], pp[a]), per_m(after[a, k], pp[a])
            gt = per_m(real[a, k], inp.popA[a]) if np.isfinite(real[a, k]) else None
            if max(today, aft, gt or 0) < 0.01:
                continue
            row = [g3(today), g3(aft), None if gt is None else g3(gt), int(src[a, k]), g3(level[a, k]), g3(f[a, k])]
            if shown_target[a, k] and np.isfinite(target[a, k]):
                row.append(g3(target[a, k]))
            cells[iso3[k]] = row
        out[iso3[a]] = cells
        # four digits, as the plan's table; trips at home stay as they are
        totals[iso3[a]] = [float(f"{x:.4g}") for x in (
            per_m(inp.M0[a].sum() - inp.M0[a, a], pp[a]), per_m(after[a].sum() - after[a, a], pp[a]),
            per_m(np.nansum(real[a]), inp.popA[a]), per_m(real1[a].sum() - real1[a, a], pp[a]))]
    names = {c: inp.wf.countries[k].get("name") or c for k, c in enumerate(iso3)}
    for c in ("JPN", "USA", "FRA", "GBR", "SRB", "POL"):
        log(f"{c}: abroad a resident a day today {totals[c][0] / 1e6:.5f}, after {totals[c][1] / 1e6:.5f}, "
            f"GTMD {totals[c][2] / 1e6:.5f}")
    return dict(lam=table["lambda"], sources=border_fit.SOURCES, cells=out, totals=totals, names=names)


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

    def write(name, data):
        path = OUT / name
        path.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf8")
        log(f"{name}: {path.stat().st_size:,} bytes")

    write("plan-countries.json", countries(m, log))
    terms = np.load(ROUND / "terms.npz")
    if list(terms["ids"]) != m.ids:
        raise SystemExit("the market rows changed since the design round: its per-place outputs no longer line up, "
                         "so plan-places.json is left as it was")
    write("plan-places.json", places_json(m, wf, R, terms["cidx"], iso2, log))


if __name__ == "__main__":
    main()
