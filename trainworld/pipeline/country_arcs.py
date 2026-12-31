"""T-8511: the trips between countries for the Demand window's map, `app/src/game/country-arcs.json`.

    python pipeline/country_arcs.py --tree    from the newest freeze, into a worktree's own app/src/game (never landed)

`freeze._freeze` calls `write` on the files it has frozen. The sums are those of the app's country view
(app/src/game/marketRule.ts `countrySums`), which checks/t1148-market-rule.mjs holds them to. The app adds the day and the
player's border multipliers, and picks which arcs show, so the file keeps a few more pairs than any view draws:

countries  [code, lon, lat, longer trips abroad, commuters abroad], the point the mean of its people
pairs      ["AA|BB", longer trips both ways, commuters both ways, border multiplier]
grid       the country at each `step` degrees from 180 W and `north`, as runs [number, length, ...]: 0 none, else 1 + the
           place in `countries`
land       coastlines, each ring a point and then steps, in 1/`q` degrees
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]
NAME = "country-arcs.json"
LAND = ROOT / "data/raw/world_field/ne_10m_land.zip"
# Pairs never drawn nor counted in a country's total: nobody crosses these borders.
NO_ARC = ("KP|KR", "RU|UA")
# A country's pairs kept: its biggest MOST of FLOOR trips, and at least its LEAST biggest.
FLOOR, MOST, LEAST = 200, 50, 10
STEP, NORTH, SOUTH = 0.5, 78, -57
Q = 5
SIMPLIFY, SMALLEST = 0.15, 0.3  # degrees, square degrees
EARTH_KM = 6371.0088


def sig(v, n=3):
    v = float(f"{v:.{n}g}")
    return int(v) if v.is_integer() else v


def market_rows(reg, rows):
    """The registered places' market rows, one a place, as the app's `setMarketRows` keeps them."""
    return list({rows[c["id"]]["place"]: rows[c["id"]] for c in reg["cities"] if c["id"] in rows}.values())


def country_sums(rows, rule):
    """(codes, free, long, commuters): matrices from country to country of the stored longer trips without and with the
    border number, and of commuters."""
    import numpy as np
    codes = sorted({r["country"] for r in rows})
    m, at = len(codes), {c: i for i, c in enumerate(codes)}
    cc = np.array([at[r["country"]] for r in rows])
    g, a, ta, pop, fx, tx, near_open, lon, lat = (np.array([float(r.get(k) or 0) for r in rows]) for k in
                                                  ("g", "a", "ta", "pop", "fx", "tx", "near_open", "lon", "lat"))
    lon, lat = np.radians(lon), np.radians(lat)
    u = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1)
    columns = {c: i for i, c in enumerate(sorted(rule["border_table"]))}
    table = {c: [float(x) for x in row.split()] for c, row in rule["border_table"].items()}
    number = np.array([[table[p][columns[q]] if p in table and q in columns else 0.0 for q in codes] for p in codes])
    (o0, o1), (t0, t1) = rule["onset_km"], rule["tail_onset_km"]
    near_km, k = rule["near_km"], rule["near_abroad"]

    def km_from(i):
        return 2 * EARTH_KM * np.arcsin(np.minimum(np.sqrt(((u - u[i]) ** 2).sum(1)) / 2, 1))

    free = np.zeros((m, m))
    for i in range(len(rows)):
        km = km_from(i)
        far = np.flatnonzero((km >= near_km) & (cc != cc[i]))
        d = km[far]
        x = np.clip(np.log(d / t0) / np.log(t1 / t0), 0, 1)
        on = x * x * (3 - 2 * x)
        ground = np.clip((d - o0) / (o1 - o0), 0, 1) * (1 - on) / np.maximum(d, rule["d0_km"]) ** rule["A"]
        tail = on / d ** rule["domestic_fall"]
        trips = k * near_open[i] * g[i] * ground * a[far] + fx[i] * tx[far] * pop[i] * tail * ta[far]
        free[cc[i]] += np.bincount(cc[far], trips, m)

    # a pair of near places holds its trips with the border number in, so it is split and divided out of them
    index = {r["place"]: i for i, r in enumerate(rows)}
    near = {}
    for i, r in enumerate(rows):
        for q, t in r.get("near") or []:
            j = index.get(q)
            if j is not None and cc[i] != cc[j]:
                near.setdefault((min(i, j), max(i, j)), t)
    for (i, j), t in near.items():
        p, q = cc[i], cc[j]
        out, back = k * near_open[i] * g[i] * a[j], k * near_open[j] * g[j] * a[i]
        w = number[p, q] * out + number[q, p] * back
        if t > 0 and w > 0 and 2 * EARTH_KM * np.arcsin(min(np.linalg.norm(u[i] - u[j]) / 2, 1)) < near_km:
            free[p, q] += 2 * t * out / w
            free[q, p] += 2 * t * back / w

    commuters = np.zeros((m, m))
    for i, r in enumerate(rows):
        for q, n in r.get("commute") or []:
            j = index.get(q)
            if j is not None and cc[i] != cc[j]:
                commuters[cc[i], cc[j]] += n
    return codes, free, number * free, commuters


def centres(rows, codes):
    """{code: (lon, lat)}: the mean on the sphere of its people."""
    import numpy as np
    out = {}
    for c in codes:
        mine = [r for r in rows if r["country"] == c]
        lon, lat = np.radians([r["lon"] for r in mine]), np.radians([r["lat"] for r in mine])
        w = np.array([max(r.get("pop") or 0, 1) for r in mine])
        x, y, z = (w * np.cos(lat) * np.cos(lon)).sum(), (w * np.cos(lat) * np.sin(lon)).sum(), (w * np.sin(lat)).sum()
        out[c] = round(float(np.degrees(np.arctan2(y, x))), 2), round(float(np.degrees(np.arctan2(z, np.hypot(x, y)))), 2)
    return out


def country_grid(reg, outlines, codes):
    """Natural Earth's land of the game's countries with the zones drawn over it, so disputed land follows the zones.
    Bigger shapes first: one inside another (Lesotho) stays."""
    import numpy as np
    from PIL import Image, ImageDraw
    import realms
    number = {c: i + 1 for i, c in enumerate(codes)}
    im = Image.new("I", (int(360 / STEP), int((NORTH - SOUTH) / STEP)), 0)
    draw = ImageDraw.Draw(im)

    def fill(points, code):
        draw.polygon([((x + 180) / STEP, (NORTH - y) / STEP) for x, y in points], fill=number[code])

    parts = [(p, c) for c, shape in realms.countries_ne(codes).items() for p in getattr(shape, "geoms", [shape])]
    for p, c in sorted(parts, key=lambda s: -s[0].area):
        if p.area > 0.02:
            fill(p.exterior.coords, c)
    country = {c["id"]: c.get("country") for c in reg["cities"]}
    rings = [(np.cumsum(np.array(r).reshape(-1, 2), 0) / outlines["q"], country[z])
             for z, rs in outlines["zones"].items() if country.get(z) in number for r in rs if len(r) >= 6]
    for points, c in sorted(rings, key=lambda s: -np.ptp(s[0], axis=0).prod()):
        fill(points, c)
    v = np.array(im).ravel()
    starts = np.concatenate([[0], np.flatnonzero(np.diff(v)) + 1])
    lengths = np.diff(np.append(starts, len(v)))
    return {"step": STEP, "north": NORTH, "width": im.width, "runs": np.stack([v[starts], lengths], 1).ravel().tolist()}


def land():
    import numpy as np
    import pyogrio
    shapes = pyogrio.read_dataframe(f"zip://{LAND}", columns=[]).geometry
    out = []
    for p in (p for g in shapes for p in getattr(g, "geoms", [g])):
        if p.area < SMALLEST or p.bounds[3] < -60:
            continue
        pts = np.round(np.array(p.simplify(SIMPLIFY).exterior.coords)[:, :2] * Q).astype(int)
        steps = np.diff(pts, axis=0, prepend=[[0, 0]])
        out.append([int(n) for i, s in enumerate(steps) if i == 0 or s.any() for n in s])
    return {"q": Q, "rings": out}


def table(reg, rows, outlines):
    """The file's content; None for a world of one country, which has no trips between any."""
    rows = market_rows(reg, rows)
    if len({r["country"] for r in rows}) < 2:
        return None
    codes, free, long, commuters = country_sums(rows, reg["market"]["rule"])
    pairs, by, total = {}, {c: [] for c in codes}, {c: [0.0, 0.0] for c in codes}
    for i, a in enumerate(codes):
        for j in range(i + 1, len(codes)):
            key = f"{a}|{codes[j]}"
            f, n, k = free[i, j] + free[j, i], long[i, j] + long[j, i], commuters[i, j] + commuters[j, i]
            if key in NO_ARC or n + k <= 0:
                continue
            pairs[key] = [key, sig(n), sig(k), sig(n / f) if f > 0 else 1]
            for c in (a, codes[j]):
                by[c].append((n + 2 * k, key))
                total[c][0] += n
                total[c][1] += k
    keep = set()
    for mine in by.values():
        mine.sort(reverse=True)
        keep |= {key for r, (trips, key) in enumerate(mine) if r < LEAST or (r < MOST and trips >= FLOOR)}
    at = centres(rows, codes)
    return {"countries": [[c, *at[c], *(sig(v, 4) for v in total[c])] for c in codes],
            "pairs": [pairs[key] for key in sorted(keep)],
            "grid": country_grid(reg, outlines, codes), "land": land()}


def write(game, packs, out):
    """The table of the game json in the folder `game` and the outlines in `packs` into the folder `out`; False where
    there is none."""
    read = lambda f: json.loads(f.read_text(encoding="utf-8"))
    got = table(read(game / "registry.json"), read(game / "market-rows.json"), read(packs / "outlines.json"))
    if got is None:
        return False
    import shared_lock
    shared_lock.write_atomic(out / NAME, json.dumps(got, separators=(",", ":")))
    return True


def main(argv):
    if argv != ["--tree"]:
        sys.exit(__doc__)
    if (ROOT.parent / ".git").is_dir():
        sys.exit("--tree writes a worktree's own copy; master's comes from a freeze")
    import gzip
    import freeze
    frozen, game = freeze.pick(ROOT), ROOT / "app/src/game"
    if not write(frozen / "game", frozen / "packs", game):
        sys.exit(f"{frozen.name}: one country, no pairs")
    out = game / NAME
    got = json.loads(out.read_text(encoding="utf-8"))
    size = lambda v: f"{len(gzip.compress(json.dumps(v, separators=(',', ':')).encode())) / 1000:.1f} KB"
    print(f"{out} from {frozen.name}: {len(got['countries'])} countries, {len(got['pairs'])} pairs; gzipped {size(got)}: "
          + ", ".join(f"{k} {size(v)}" for k, v in got.items()))
    seen = {c[0] for c in got["countries"]} - {got["countries"][n - 1][0] for n in got["grid"]["runs"][::2] if n}
    print("too small for the grid:", " ".join(sorted(seen)) or "none")
    print("biggest:", sorted(got["pairs"], key=lambda p: -p[1] - 2 * p[2])[:10])


if __name__ == "__main__":
    main(sys.argv[1:])
