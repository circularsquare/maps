"""T-2084: census totals by admin unit for tier 0's `admin_totals` hook, read from one config entry
per country (CONFIGS); no code per country.

    python pipeline/admin_totals.py check <ISO2>          the join: codes unique, every unit a total, parents' sums
    python pipeline/admin_totals.py ghsl <ISO2>           GHSL's people per unit, cached (the shares mode needs it)
    python pipeline/admin_totals.py dry <ISO2> [ids..]    per built pack: GHSL's people, and the census's after scaling
    python pipeline/admin_totals.py jobs <ISO2> [ids..]   per built pack: its jobs from the config's jobs table (nothing written)
    python pipeline/admin_totals.py shipped <ISO2> [code prefixes..] [--packs <dir>]   the registered packs' people per unit
                                                         against the totals, after a rebuild; a prefix's units listed

A config names a polygon file (layer, code field, name field) and a totals file (an .xlsx sheet, a
.csv or a layer of the same geodatabase; code and population fields), so it covers COD-AB beside
COD-PS, USCB's geodatabases, and a statistics office's own geography service saved to a file.
`parent` is a regex whose one group is a unit code's parent code: the check sums units by it against
the parent rows of the totals file (`parent` None for a file with none: its units are checked against
`national_total`, the published figure and the share they may fall short by). `no_total` and `no_polygon` list the
codes known to be on one side only (a lake's polygon; Chile's Antarctic comuna). `only`, a code regex, limits
a config to part of the country; the cells of other units keep GHSL's people. Modes (research/next-countries-data.md "The general fix"):
- "factor": each unit gets its census total (tier0.scale_to_units then gives the pack the part of it
  inside the outline, by GHSL's share).
- "shares", for an old count: each unit gets GHSL's people over its `hold` parent (default `parent`)
  times the unit's census share of that parent, so the years of growth since the count are GHSL's.

A config may carry `jobs`, a table of workplace counts by the same units (T-2108: the units' employees): the
pack's jobs are each unit's count spread over its cells by tier 0's proxy (the part of a unit the outline cuts by
GHSL's people), plus the jobs a resident the table leaves out (the World Bank's figure less the table's national
count over the census's people) spread over the pack by the proxy.

A country module's plan_hooks puts `admin_totals: admin_totals.hook("XX")` in its rows' config; for a
country with no module, this file's own plan_hooks does (a zone rule's "module": "admin_totals").
Files: downloads in data/raw/admin_totals/<ISO2>/ (or a `mirror` path under the maps folder read in
place), GHSL per unit in data/work/admin_totals/.
"""
import os
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import shapely
from shapely import make_valid

from geom import overlay, unite
import build_city as b
from country_rules import ADMIN_TOTALS_CONFIGS as CONFIGS

RAW = os.path.join(b.RAW, "admin_totals")
WORK = os.path.join(b.WORK, "admin_totals")
MAPS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(b.RAW))))  # data may be a junction (agent trees)


def source_path(spec):
    """The spec's file: in data/raw/admin_totals, else its mirror read in place, else fetched with plain
    curl (HDX answers a browser-like agent with an empty challenge, research/next-countries-data.md)."""
    path = os.path.join(RAW, spec["file"])
    if os.path.exists(path):
        return path
    if spec.get("mirror") and os.path.exists(os.path.join(MAPS, spec["mirror"])):
        return os.path.join(MAPS, spec["mirror"])
    if spec.get("made_by"):
        raise SystemExit(f"{path}: missing; make it with trainworld/{spec['made_by']}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.part"
    print(f"  downloading {spec['url']}", flush=True)
    subprocess.run(["curl", "-sS", "-L", "--fail", "-o", tmp, spec["url"]], check=True)
    if os.path.getsize(tmp) == 0 or (path.endswith(".zip") and not zipfile.is_zipfile(tmp)):
        os.remove(tmp)
        raise SystemExit(f"{spec['url']}: an empty or broken file (a bot check?); fetch it in a browser into {path}")
    os.replace(tmp, path)
    return path


def _codes(s):
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def _only(cfg, df):
    """The rows a partial config covers (its `only` regex on the code, units and parents alike); the
    rest of the country's units are no unit of the config, so their cells keep GHSL's people."""
    return df[df.code.str.fullmatch(cfg["only"])].reset_index(drop=True) if cfg.get("only") else df


def read_totals(cfg):
    """DataFrame code, pop: every row of the totals file, every level."""
    t = cfg["totals"]
    path = source_path(t)
    if path.endswith((".xlsx", ".xls")):
        df = pd.read_excel(path, sheet_name=t["sheet"], skiprows=t.get("skiprows"), dtype={t["code"]: str})
    elif path.endswith(".csv"):
        df = pd.read_csv(path, dtype={t["code"]: str}, skiprows=t.get("skiprows"))
    else:
        import pyogrio
        df = pyogrio.read_dataframe(path, layer=t["layer"], columns=[t["code"], t["pop"]], read_geometry=False)
    if not len(df):
        raise SystemExit(f"{path} {t.get('layer') or t.get('sheet')}: no rows")
    df = df[df[t["code"]].notna()]  # a sheet's notes under its table
    codes = _codes(df[t["code"]])
    if t.get("zfill"):  # a sheet that stores codes as numbers loses their leading zeros (INE Chile's 1101 for 01101)
        codes = codes.str.zfill(t["zfill"])
    return _only(cfg, pd.DataFrame({"code": codes, "pop": pd.to_numeric(df[t["pop"]], errors="coerce")}))


def read_polygons(cfg):
    """DataFrame code, name, geometry (lon/lat shapely)."""
    import pyogrio
    p = cfg["polygons"]
    path = source_path(p)
    gdf = pyogrio.read_dataframe(path, layer=p["layer"], columns=[p["code"], p["name"]])
    if not len(gdf):  # a geodatabase can open cleanly and return no features (research, Indonesia)
        raise SystemExit(f"{path} {p['layer']}: no features")
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(4326)
    return _only(cfg, pd.DataFrame({"code": _codes(gdf[p["code"]]), "name": gdf[p["name"]].astype(str).str.strip(),
                                    "geometry": make_valid(gdf.geometry.to_numpy())}))


_UNITS = {}


def units(iso):
    """DataFrame code, name, geometry, census, parent for the config's polygons with a total."""
    if iso not in _UNITS:
        cfg = CONFIGS[iso]
        pol, tot = read_polygons(cfg), read_totals(cfg)
        df = pol.merge(tot.drop_duplicates("code"), on="code", how="left").rename(columns={"pop": "census"})
        df = df[~df.code.isin(cfg.get("no_total", []))].reset_index(drop=True)
        df["parent"] = df.code.str.extract(cfg["parent"], expand=False) if cfg.get("parent") else None
        _UNITS[iso] = df
    return _UNITS[iso]


def join_check(iso):
    """(ok, lines): codes unique on both sides, every polygon a total and every unit row a polygon,
    units summed by parent equal to the parent rows, and to the national row."""
    cfg = CONFIGS[iso]
    pol, tot = read_polygons(cfg), read_totals(cfg)
    lines, ok = [], True

    def say(good, text):
        nonlocal ok
        ok &= bool(good)
        lines.append(f"{'ok  ' if good else 'BAD '} {text}")

    dp, dt = pol.code[pol.code.duplicated()], tot.code[tot.code.duplicated()]
    say(dp.empty, f"{len(pol):,} polygons, codes unique{'' if dp.empty else ': repeated ' + ', '.join(dp[:5])}")
    say(dt.empty, f"{len(tot):,} total rows, codes unique{'' if dt.empty else ': repeated ' + ', '.join(dt[:5])}")
    have = dict(zip(tot.code, tot["pop"]))
    missing = [c for c in pol.code if not np.isfinite(have.get(c, np.nan)) and c not in cfg.get("no_total", [])]
    say(not missing, f"polygons without a total: {len(missing)} {missing[:5]} (config no_total: {cfg.get('no_total', [])})")
    unit_rows = tot[tot.code.str.fullmatch(cfg["parent"])] if cfg.get("parent") else tot
    orphan = sorted(set(unit_rows.code) - set(pol.code) - set(cfg.get("no_polygon", [])))
    say(not orphan, f"{len(unit_rows):,} unit rows in the totals, without a polygon: {len(orphan)} {orphan[:5]} "
                    f"(config no_polygon: {cfg.get('no_polygon', [])})")
    u = units(iso)
    if cfg.get("parent"):
        by = u.groupby("parent")["census"].sum()
        off = [(p, s, have.get(p)) for p, s in by.items() if have.get(p) is None or abs(s - have[p]) > 0.5]
        say(not off, f"units summed into {len(by)} parents equal the parent rows; off: {len(off)} "
                     + ", ".join(f"{p} {s:,.0f} vs {t if t is None else f'{t:,.0f}'}" for p, s, t in off[:5]))
    if cfg.get("jobs"):
        have_j, polygons = read_jobs(cfg), set(pol.code)
        lost = {c: v for c, v in have_j.items() if c not in polygons}
        say(True, f"jobs table: {len(have_j):,} rows, {sum(have_j.values()):,.0f} workers; {len(lost)} rows without a polygon "
                  f"({sum(lost.values()):,.0f} workers); {len(polygons - set(have_j))} polygons without a row")
    if cfg.get("national_total"):  # a file with no parent or national rows: its units against the published total
        nat, within = cfg["national_total"]
        say(abs(u.census.sum() - nat) <= within * nat, f"units sum to {u.census.sum():,.0f}; the published total "
                                                       f"{nat:,.0f}, within {within:.2%}")
    elif cfg.get("only"):
        say(True, f"units sum to {u.census.sum():,.0f}; a partial config ({cfg['only']}), no national row")
    else:
        nat = have.get(cfg.get("national"))
        say(nat is not None and abs(u.census.sum() - nat) < 0.5, f"units sum to {u.census.sum():,.0f}; national row {nat if nat is None else f'{nat:,.0f}'}")
    return ok, lines


def read_jobs(cfg):
    """{code: workplace count} of the config's jobs table, every row (a blank count is 0)."""
    j = cfg["jobs"]
    df = pd.read_csv(source_path(j), dtype={j["code"]: str})
    return dict(zip(_codes(df[j["code"]]), pd.to_numeric(df[j["count"]], errors="coerce").fillna(0.0)))


def ghsl_table(iso, epoch=2020):
    """GHSL's people per unit over its whole polygon, {code: people}; cached, made again when the
    config's units change."""
    path = os.path.join(WORK, f"{iso}.ghsl_e{epoch}.csv")
    u = units(iso)
    if os.path.exists(path):
        t = pd.read_csv(path, dtype={"code": str})
        if set(t.code) == set(u.code):
            return dict(zip(t.code, t.ghsl))
    import tier0
    g = tier0.ghsl_people(u.geometry.to_numpy(), epoch)
    os.makedirs(WORK, exist_ok=True)
    pd.DataFrame({"code": u.code, "ghsl": np.round(g, 1)}).to_csv(path + ".part", index=False)
    os.replace(path + ".part", path)
    return dict(zip(u.code, g))


def held_shares(census, ghsl, parent):
    """Each unit's census share of its parent times GHSL's people over the parent: the totals of an old
    count with the parents' growth since left to GHSL (arrays, one per unit)."""
    census, ghsl = np.asarray(census, float), np.asarray(ghsl, float)
    df = pd.DataFrame({"c": census, "g": ghsl, "p": np.asarray(parent)})
    cs, gs = df.groupby("p")["c"].transform("sum"), df.groupby("p")["g"].transform("sum")
    return np.where(cs > 0, census * gs / cs.where(cs > 0, 1.0), 0.0)


def unit_totals(iso, ghsl):
    """Each unit's total by the config's mode, in units(iso)'s order; `ghsl()` gives GHSL's people per unit in that
    order, read only by the shares mode (the world plan passes its own grid's, T-2296)."""
    cfg, u = CONFIGS[iso], units(iso)
    if cfg["mode"] == "factor":
        return u.census.to_numpy(float)
    if cfg["mode"] != "shares":
        raise ValueError(f"{iso}: mode {cfg['mode']!r}")
    hold = u.code.str.extract(cfg.get("hold", cfg["parent"]), expand=False)
    return held_shares(u.census, ghsl(), hold)


def totals(iso, epoch=2020):
    """{code: the total the hook hands tier0} by the config's mode."""
    u = units(iso)
    return dict(zip(u.code, unit_totals(iso, lambda: [ghsl_table(iso, epoch).get(c, 0.0) for c in u.code])))


def hook(iso, epoch=2020):
    """tier0's admin_totals for a country's config: boundary -> [(name, geometry, total)], the units
    touching the boundary."""
    def admin_totals(boundary):
        u = units(iso)
        tot = totals(iso, epoch)
        geoms = u.geometry.to_numpy()
        hit = shapely.STRtree(geoms).query(boundary, predicate="intersects")
        names, codes = u["name"].to_numpy(), u["code"].to_numpy()
        out = [(f"{names[i]} {codes[i]}", geoms[i], tot[codes[i]]) for i in sorted(hit) if np.isfinite(tot[codes[i]])]
        print(f"  {CONFIGS[iso]['source']}: {len(out)} units touch the outline, {sum(r[2] for r in out):,.0f} people", flush=True)
        return out
    cfg = CONFIGS[iso]
    admin_totals.source = cfg["source"] + (", as shares within each parent of GHSL's people" if cfg["mode"] == "shares" else "")
    return admin_totals


def jobs_hook(iso, epoch=2020):
    """tier0's `jobs` for a country whose config has a jobs table: (city, boundary, sig, proxy weight) -> (jobs per
    signal cell, source text). Each unit's count, times the share of its GHSL people the pack's cells hold where the
    outline cuts it, is spread over the unit's cells by the weight; the jobs a resident the table leaves out (see the
    module text) go over the whole pack by the weight."""
    cfg = CONFIGS[iso]

    def jobs(city, boundary, sig, weight):
        import england
        import tier0
        u, count = units(iso), read_jobs(cfg)
        geoms = u.geometry.to_numpy()
        hit = np.array(sorted(shapely.STRtree(geoms).query(boundary, predicate="intersects")), int)
        shapely.prepare(boundary)
        inside = shapely.contains(boundary, geoms[hit])
        lat, lon = np.asarray(sig["lat"], float), np.asarray(sig["lon"], float)
        pairs = [(u.code.iat[i], geoms[i]) for i in hit]
        idx, _ = england.cell_units(lat, lon, pairs)
        ghs = np.asarray(sig.get("pop_ghs", sig["pop"]), float)
        held = np.bincount(idx[idx >= 0], weights=ghs[idx >= 0], minlength=len(hit))
        whole = ghsl_table(iso, epoch)
        share = np.ones(len(hit))
        for k, i in enumerate(hit):
            if not inside[k]:  # as tier0.scale_to_units: a unit GHSL puts no one in is wholly in or out by its point
                w = whole.get(pairs[k][0], 0.0)
                share[k] = min(held[k] / w, 1.0) if w > 0 else float(shapely.contains(boundary, geoms[i].representative_point()))
        mine = {c: count.get(c, 0.0) * s for (c, _), s in zip(pairs, share)}
        out = england.spread_totals(lat, lon, pairs, mine, weight)
        table = float(out.sum())
        jpr = tier0.worldbank(iso)
        nat_people = float(u.census.sum())
        gap = max(jpr[0] - sum(count.values()) / nat_people, 0.0)
        P, wt = float(np.sum(sig["pop"])), np.asarray(weight, float)
        out += gap * P * wt / max(wt.sum(), 1e-30)
        j = cfg["jobs"]
        print(f"  {j['source']}: {len(hit):,} units touch the outline ({int((share < 0.999).sum())} cut), {table:,.0f} workers, "
              f"plus {gap:.3f} a resident x {P:,.0f} people (World Bank {jpr[2]} {jpr[0]:.3f} a resident less the table's "
              f"{sum(count.values()) / nat_people:.3f}): {out.sum():,.0f} jobs, {out.sum() / max(P, 1):.3f} a resident", flush=True)
        return out, (f"{j['source']}, spread over each SA2's cells, plus {gap:.3f} jobs a resident it leaves out (working "
                     f"owners and others off the payroll: World Bank {jpr[2]} jobs a resident less the table's national count)")
    return jobs


def plan_hooks(row):
    """The keys for a planned row of a country with a config, so a zone rule's `module` can be this
    file with no country module."""
    iso, cfg = row["iso2"], CONFIGS[row["iso2"]]
    hooks = {"admin_totals": hook(iso)}
    if cfg.get("jobs"):
        hooks.update(jobs=jobs_hook(iso), jobs_url=cfg["jobs"]["url"])
    return hooks


# ---------------------------------------------------------------- the dry report

def outline(cid):
    import json
    from shapely.geometry import shape
    with open(os.path.join(b.WORK, f"{cid}.outline.geojson"), encoding="utf-8") as f:
        fc = json.load(f)
    return unite([make_valid(shape(ft["geometry"])) for ft in (fc["features"] if "features" in fc else [fc])])


def dry_pack(iso, cid, epoch=2020, quiet=True):
    """What the hook would do to a built pack, from its signal cache and outline (nothing written):
    {id, ghsl (its people today), census (after scaling), old (the old rule: each touching unit's
    whole total into its cells), units, cut, flagged, province (the parent holding most of its people)}."""
    import contextlib
    import io
    import tier0
    z = np.load(os.path.join(b.WORK, f"{cid}.tier0_signals.npz"))
    # a cache made before pop_ghs was kept (T-1150) holds GHSL's people as pop
    out = {"lat": z["lat"], "lon": z["lon"], "pop": z["pop"].astype(float).copy(),
           "pop_ghs": z["pop_ghs"] if "pop_ghs" in z.files else z["pop"]}
    before = float(out["pop"].sum())
    boundary = outline(cid)
    with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
        us = hook(iso, epoch)(boundary)
        rows = tier0.scale_to_units(out, boundary, us, epoch)
    old = before + sum(r["census"] - r["before"] for r in rows if r["before"] > 0)
    par = units(iso).set_index("code").parent
    prov = {}
    for (name, _, _), r in zip(us, rows):
        p = par.get(name.rsplit(" ", 1)[1])
        prov[p] = prov.get(p, 0.0) + r["after"]
    main = [r for r in rows if r["share"] >= 0.5]
    return {"id": cid, "ghsl": before, "census": float(out["pop"].sum()), "old": old, "units": len(us),
            "main_census": sum(r["census"] for r in main), "main_ghsl": sum(r["ghsl"] for r in main),
            "cut": sum(0.02 < r["share"] < 0.98 for r in rows), "flagged": sum(r["flag"] for r in rows),
            "province": max(prov, key=prov.get) if prov else None}


def dry_jobs(iso, cid, epoch=2020):
    """What the jobs hook would give a built pack, from its signal cache and outline (nothing written): {id, people, jobs
    (table plus the jobs it leaves out), proxy (tier 0's proxy alone, the rate x the people), moved (the share of jobs in
    other cells than the proxy puts them), top (the densest cell's share of jobs), top_proxy}."""
    import contextlib
    import io
    import plan_config
    import tier0
    z = np.load(os.path.join(b.WORK, f"{cid}.tier0_signals.npz"))
    sig = {k: z[k] for k in z.files}
    boundary = outline(cid)
    blend = plan_config.job_blend(iso)
    w = tier0.jobs_from(sig, 1.0, blend)
    with contextlib.redirect_stdout(io.StringIO()):
        jobs, _ = jobs_hook(iso, epoch)(cid, boundary, sig, w)
    P = float(sig["pop"].sum())
    proxy = tier0.jobs_from(sig, P * tier0.worldbank(iso)[0], blend, capped=True)
    return {"id": cid, "people": P, "jobs": float(jobs.sum()), "proxy": float(proxy.sum()),
            "moved": float(0.5 * np.abs(jobs / jobs.sum() - proxy / proxy.sum()).sum()),
            "top": float(jobs.max() / jobs.sum()), "top_proxy": float(proxy.max() / proxy.sum())}


def shipped(iso, prefixes=(), packs=b.PACKS):
    """Lines: the country's registered packs' people in each unit against the total the hook hands tier0 (T-4647),
    to read a rebuild back. A unit the packs' outlines cut holds only its inside part's share of its total, so the
    summary takes the units of 50,000+ at least 95% inside; units whose code starts with a prefix are listed."""
    import json
    import geopandas as gpd
    import read_pack
    from register import REG
    from shapely.geometry import shape
    from water import to_lonlat
    u = units(iso)
    want = u.code.map(totals(iso)).to_numpy(float)
    tree = shapely.STRtree(u.geometry.to_numpy())
    got, outlines, total = np.zeros(len(u)), [], 0.0
    ids = [c["id"] for c in json.loads(REG.read_text(encoding="utf-8"))["cities"] if c.get("country") == iso]
    for cid in ids:
        h, a = read_pack.load_pack(cid, packs)
        lon, lat = to_lonlat(a["x_m"].astype(float), a["y_m"].astype(float), h["origin"]["lon"], h["origin"]["lat"])
        pop, pts = a["pop"].astype(float), shapely.points(lon, lat)
        cells = shapely.STRtree(pts)
        for i in tree.query(shapely.box(lon.min(), lat.min(), lon.max(), lat.max())):
            got[i] += pop[cells.query(u.geometry[i], predicate="contains")].sum()  # the polygon as the input, which shapely prepares
        total += pop.sum()
        with open(os.path.join(packs, f"{cid}.boundary.geojson"), encoding="utf-8") as f:
            outlines += [shape(ft["geometry"]) for ft in json.load(f)["features"]]
    ea = lambda g: gpd.GeoSeries(g, crs=4326).to_crs(6933).area.to_numpy() / 1e6
    km2 = ea(u.geometry.to_numpy())
    whole = unite(make_valid(outlines))
    inside = ea([overlay(g, "intersection", whole) for g in u.geometry.to_numpy()]) / km2
    ratio = got / np.maximum(want, 1.0)
    out = [f"{iso}: {len(ids)} packs in {packs}, {total / 1e6:.2f}M people; {len(u)} units, totals {want.sum() / 1e6:.2f}M, "
           f"in the packs {got.sum() / 1e6:.2f}M"]
    for p in prefixes:
        out.append(f"units {p}*, people per km2: total -> packs")
        for i in sorted(np.flatnonzero(u.code.str.startswith(p)), key=lambda i: u.name[i]):
            out.append(f"  {u.name[i][:28]:<28} {km2[i]:7.1f} km2 {want[i]:>10,.0f} {want[i] / km2[i]:>7,.0f} -> {got[i]:>10,.0f} "
                       f"{got[i] / km2[i]:>7,.0f}  {ratio[i]:5.2f}x")
    whole = np.flatnonzero((want >= 50_000) & (inside >= 0.95))
    if len(whole):
        r = ratio[whole]
        near = int(((r >= 0.8) & (r <= 1.25)).sum())
        out.append(f"units of 50,000+ at least 95% inside the packs: {near} of {len(whole)} within 0.80-1.25x, median "
                   f"{np.median(r):.2f}x ({int((inside < 0.95).sum())} units partly or wholly outside)")
        s = whole[np.argsort(r)]
        for label, part in (("lowest", s[:6]), ("highest", s[::-1][:6])):
            out.append(f"  {label}: " + ", ".join(f"{u.name[i]} {ratio[i]:.2f}x" for i in part))
    return out


def plan_ids(iso):
    import plan_config
    rows, _ = plan_config.load()
    return [r["id"] for r in rows if r.get("iso2") == iso and os.path.exists(os.path.join(b.WORK, f"{r['id']}.tier0_signals.npz"))]


def main(argv):
    if len(argv) < 2 or argv[0] not in ("check", "ghsl", "dry", "jobs", "shipped"):
        raise SystemExit(__doc__)
    cmd, iso = argv[0], argv[1]
    if cmd == "check":
        ok, lines = join_check(iso)
        print("\n".join(lines))
        raise SystemExit(0 if ok else 1)
    if cmd == "shipped":
        rest = argv[2:]
        packs = rest[rest.index("--packs") + 1] if "--packs" in rest else b.PACKS
        print("\n".join(shipped(iso, [p for p in rest if p != "--packs" and p != packs], packs)))
        return
    if cmd == "ghsl":
        g = ghsl_table(iso)
        u = units(iso)
        print(f"{len(g):,} units: GHSL {sum(g.values()):,.0f}, census {u.census.sum():,.0f}")
        return
    ids = argv[2:] or plan_ids(iso)
    if cmd == "jobs":
        print("id\tpeople\tjobs\tjobs a resident\tproxy alone\tmoved\ttop cell\tproxy's top cell", flush=True)
        for cid in ids:
            r = dry_jobs(iso, cid)
            print(f"{r['id']}\t{r['people']:,.0f}\t{r['jobs']:,.0f}\t{r['jobs'] / r['people']:.3f}\t{r['proxy']:,.0f}\t{r['moved']:.1%}"
                  f"\t{r['top']:.2%}\t{r['top_proxy']:.2%}", flush=True)
        return
    print("id\tGHSL\tcensus\told rule\tunits\tcut\tFLAG\tparent\tmain units census\tmain units GHSL", flush=True)
    for cid in ids:
        r = dry_pack(iso, cid)
        print(f"{r['id']}\t{r['ghsl']:,.0f}\t{r['census']:,.0f}\t{r['old']:,.0f}\t{r['units']}\t{r['cut']}\t{r['flagged']}\t{r['province']}"
              f"\t{r['main_census']:,.0f}\t{r['main_ghsl']:,.0f}", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main(sys.argv[1:])
