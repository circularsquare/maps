"""T-458: Brazil's inputs for a tier 0 city (Sao Paulo first), through tier0's hooks.

- **Outline and units**: IBGE's 2022 census tracts (setores censitarios, the "malha com atributos"
  GeoPackage of the state), dissolved by municipality; the pack's municipalities by IBGE code.
- **Population**: Census 2022 people by tract (v0001), spread inside each tract by GHSL.
- **Jobs, work from home, curve** (a household travel survey, the general method any city with one
  can use): the Sao Paulo Metro's Pesquisa Origem-Destino 2017 microdata. Workers by survey zone of
  their first job (expanded by the person factor), scaled to the 2022 population, spread inside
  each zone by the jobs proxy; work from home is the share of workers whose job is at home; the
  curve is fitted to workers' home-to-job straight-line distances in bands (tier0.fit_curve_bands).

- **Jobs of a planned row** (T-3747): RAIS's active jobs by establishment; a private one's at its CEP's work
  addresses in CNEFE 2022 (else its CEP prefix's, else its municipio's), a public body's spread over its municipio by the
  jobs proxy, then jobs by the proxy up to the row's people at work (PNAD's rate by state). Each row keeps only
  the share of a key's jobs at addresses inside its outline.

    python pipeline/brazil.py sao                (writes the units and survey caches and prints what they hold)
    python pipeline/brazil.py check [ids]        plan_jobs on built rows' res-9 cells against their jobs now; reads only
"""
import glob
import json
import os
import sys

import numpy as np
import shapely
from shapely import make_valid
from shapely.geometry import mapping, shape

from geom import overlay, unite
import build_city as b
import england
import netget
import row_caches

# The 39 municipalities of the Regiao Metropolitana de Sao Paulo (IBGE codes), as the OD 2017 survey's
# Municipios_2017 layer lists them.
RMSP = [3503901, 3505708, 3506607, 3509007, 3509205, 3510609, 3513009, 3513801, 3515004, 3515103, 3515707,
        3516309, 3516408, 3518305, 3518800, 3522208, 3522505, 3523107, 3525003, 3526209, 3528502, 3529401,
        3530607, 3534401, 3539103, 3539806, 3543303, 3544103, 3545001, 3546801, 3547304, 3547809, 3548708,
        3548807, 3549953, 3550308, 3552502, 3552809, 3556453]
MUNIS = {"sao": RMSP}
SETORES_URL = ("https://ftp.ibge.gov.br/Censos/Censo_Demografico_2022/Agregados_por_Setores_Censitarios/"
               "malha_com_atributos/setores/gpkg/UF/{uf}/{uf}_setores_CD2022.gpkg")
SURVEYS = {"sao": {"url": "https://transparencia.metrosp.com.br/sites/default/files/OD-2017.zip",
                   "name": "Metro de Sao Paulo, Pesquisa Origem-Destino 2017", "crs": "EPSG:22523"}}
# Home-to-job straight-line distance bands (km) for the curve fit; the survey's coordinates are exact
# to the address, so no road factor.
BAND_EDGES_KM = [0.0, 2.0, 4.0, 7.0, 10.0, 15.0, 20.0, 30.0, 45.0, 1e9]


def raw(city, *p):
    return os.path.join(b.RAW, city, *p)


def setores_file(city, uf="SP"):
    """The pack's census tracts (code, municipality, people) as a GeoPackage; its path."""
    out = raw(city, row_caches.BR_SETORES.format(city))
    if os.path.exists(out):
        return out
    import pyogrio
    src = raw(city, f"{uf}_setores_CD2022.gpkg")
    if not os.path.exists(src):
        b.fetch(SETORES_URL.format(uf=uf), src)
    codes = ",".join(f"'{c}'" for c in MUNIS[city])
    df = pyogrio.read_dataframe(src, columns=["CD_SETOR", "CD_MUN", "NM_MUN", "v0001"], where=f"CD_MUN IN ({codes})")
    df["v0001"] = df["v0001"].fillna(0).astype(float)
    df["geometry"] = df.geometry.make_valid()
    if df.CD_MUN.nunique() != len(MUNIS[city]):
        raise SystemExit(f"{city}: {df.CD_MUN.nunique()} municipalities of {len(MUNIS[city])} in the tracts")
    pyogrio.write_dataframe(df, out + ".part.gpkg")
    os.replace(out + ".part.gpkg", out)
    return out


def setores(city):
    import pyogrio
    return pyogrio.read_dataframe(setores_file(city))


def units_file(city):
    """The municipalities (tracts dissolved) with name, code and 2022 population; its path."""
    out = raw(city, row_caches.BR_UNITS.format(city))
    if os.path.exists(out):
        return out
    df = setores(city)
    feats = []
    for code, g in df.groupby("CD_MUN"):
        geom = unite(g.geometry.values).buffer(0)
        feats.append({"type": "Feature", "properties": {"code": code, "name": g.NM_MUN.iloc[0], "pop": int(g.v0001.sum())},
                      "geometry": mapping(geom)})
    with open(out + ".part", "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": feats}, f, ensure_ascii=False)
    os.replace(out + ".part", out)
    return out


def units(city):
    with open(units_file(city), encoding="utf-8") as f:
        return [(ft["properties"], shape(ft["geometry"])) for ft in json.load(f)["features"]]


def boundary_file(city):
    """The municipalities dissolved, for tier0's `boundary_file`; its path."""
    out = raw(city, row_caches.BR_OUTLINE.format(city))
    if not os.path.exists(out):
        g = unite([u[1] for u in units(city)]).buffer(0)
        with open(out + ".part", "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"city": city},
                                                                   "geometry": mapping(g)}]}, f)
        os.replace(out + ".part", out)
    return out


def census_population(city, boundary, sig):
    """Census 2022 people by tract, spread inside each tract by GHSL; tier0's `population` hook."""
    df = setores(city)
    shapes = list(zip(df.CD_SETOR, df.geometry.values))
    out = england.spread_totals(sig["lat"], sig["lon"], shapes, dict(zip(df.CD_SETOR, df.v0001)), sig["pop_ghsl"])
    pts = shapely.points(sig["lon"], sig["lat"])
    for p, g in units(city):
        shapely.prepare(g)
        sel = shapely.contains(g, pts)
        have = sig["pop_ghsl"][sel].sum()
        print(f"  census {p['name']}: {p['pop']:,}; GHSL {have:,.0f} ({have / max(p['pop'], 1) - 1:+.1%})", flush=True)
    print(f"  census 2022 by tract: {len(df):,} tracts, {df.v0001.sum():,.0f} people; spread {out.sum():,.0f}; "
          f"GHSL {sig['pop_ghsl'].sum():,.0f}", flush=True)
    return out, "IBGE Census 2022 people by census tract (Agregados por setores censitarios), spread inside each by GHSL GHS-POP E2020"


def unit_states(units):
    """The states (UF) holding the plan's municipalities (geoBoundaries ADM2 ids), each by its
    representative point in geoBoundaries ADM1, the files the world plan read."""
    import world_plan as wp
    feats = {}
    for adm in ("ADM1", "ADM2"):
        with open(wp.RAW / "geoboundaries" / f"BRA_{adm}.geojson", encoding="utf-8") as f:
            feats[adm] = json.load(f)["features"]
    from shapely import STRtree
    want = set(units)
    gs = [make_valid(shape(f["geometry"])) for f in feats["ADM2"] if f["properties"]["shapeID"] in want]
    if len(gs) != len(want):
        raise ValueError(f"{len(want) - len(gs)} plan units not in geoBoundaries BRA ADM2")
    # every state a unit overlaps by 1%: a coastal unit's representative point can lie outside the simplified state
    # coast, and the simplified lines can put most of a border unit in its neighbour (Itapoa, in Santa Catarina, mostly
    # in Parana's polygon: pgu read no Santa Catarina tracts and Itapoa came out empty, T-2702); tracts are taken by
    # their own point in the outline, so an extra state costs only its read
    top = [make_valid(shape(s["geometry"])) for s in feats["ADM1"]]
    tree = STRtree(top)
    out = set()
    for g in gs:
        for i in tree.query(g, predicate="intersects"):
            if overlay(g, "intersection", top[i]).area > 0.01 * g.area:
                out.add(feats["ADM1"][i]["properties"]["shapeISO"][3:])
    return sorted(out)


def plan_setores(city, boundary, ufs):
    """The census tracts, from the states' files, whose representative point is in the boundary:
    DataFrame CD_SETOR, v0001, geometry. Cached per city; the state files are shared between cities."""
    import pyogrio
    out = raw(city, row_caches.BR_PLAN_SETORES.format(city))
    if not os.path.exists(out):
        import pandas as pd
        frames = []
        for uf in ufs:
            src = os.path.join(b.RAW, "tier0", "brazil", f"{uf}_setores_CD2022.gpkg")
            if not os.path.exists(src):
                os.makedirs(os.path.dirname(src), exist_ok=True)
                b.fetch(SETORES_URL.format(uf=uf), os.path.relpath(src, b.RAW))
            df = pyogrio.read_dataframe(src, columns=["CD_SETOR", "v0001"], bbox=boundary.bounds)
            df["geometry"] = df.geometry.make_valid()
            shapely.prepare(boundary)
            frames.append(df[shapely.contains(boundary, df.geometry.representative_point().to_numpy())])
        df = pd.concat(frames, ignore_index=True)
        df["v0001"] = df["v0001"].fillna(0).astype(float)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        pyogrio.write_dataframe(df, out + ".part.gpkg")
        os.replace(out + ".part.gpkg", out)
        print(f"  census 2022 tracts: {len(df):,} in the outline from {', '.join(ufs)}", flush=True)
    return pyogrio.read_dataframe(out)


def plan_population(city, boundary, sig, ufs):
    """Census 2022 people by tract, spread inside each tract by GHSL; tier0's `population` hook for
    any planned Brazilian city (census_population's, with the tracts taken by the outline)."""
    df = plan_setores(city, boundary, ufs)
    out = england.spread_totals(sig["lat"], sig["lon"], list(zip(df.CD_SETOR, df.geometry.values)),
                                dict(zip(df.CD_SETOR, df.v0001)), sig["pop_ghsl"])
    print(f"  census 2022 by tract: {len(df):,} tracts, {df.v0001.sum():,.0f} people; GHSL {sig['pop_ghsl'].sum():,.0f}", flush=True)
    return out, "IBGE Census 2022 people by census tract (Agregados por setores censitarios), spread inside each by GHSL GHS-POP E2020"


def plan_hooks(row):
    """T-555, T-3747: the country keys for any planned Brazilian row: population by census tract, jobs from RAIS
    (plan_jobs). Work from home is the country's share in work_from_home.json. Not carried: the curve, which
    comes from the Metro's OD 2017 survey of Sao Paulo alone, and Guarulhos's boardings and O&D share."""
    ufs = unit_states(row["units"]["BRA"])
    return {"population": lambda city, boundary, sig: plan_population(city, boundary, sig, ufs),
            "jobs": lambda city, boundary, sig, weight: plan_jobs(city, boundary, sig, weight, ufs),
            "jobs_url": RAIS_PAGE}


# ---------------------------------------------------------------- jobs (T-3747)
# Any planned Brazilian row: formal jobs from RAIS's establishments placed by CNEFE's address points, public bodies'
# jobs over their municipio, and the work RAIS leaves out (informal, own-account, employers) up to PNAD's rate.

BR_RAW = os.path.join(b.RAW, "tier0", "brazil")
RAIS_YEAR = 2025
RAIS_URL = f"ftp://ftp.mtps.gov.br/pdet/microdados/RAIS/{RAIS_YEAR}/RAIS_ESTAB_PUB.7z"
RAIS_PAGE = "https://www.gov.br/trabalho-e-emprego/pt-br/assuntos/estatisticas-trabalho/microdados-rais-e-caged"
CNEFE_URL = ("ftp://ftp.ibge.gov.br/Cadastro_Nacional_de_Enderecos_para_Fins_Estatisticos/Censo_Demografico_2022/"
             "Arquivos_CNEFE/CSV/UF/{code}_{uf}.zip")
UF = {11: "RO", 12: "AC", 13: "AM", 14: "RR", 15: "PA", 16: "AP", 17: "TO", 21: "MA", 22: "PI", 23: "CE", 24: "RN",
      25: "PB", 26: "PE", 27: "AL", 28: "SE", 29: "BA", 31: "MG", 32: "ES", 33: "RJ", 35: "SP", 41: "PR", 42: "SC",
      43: "RS", 50: "MS", 51: "MT", 52: "GO", 53: "DF"}
# PNAD Continua table 4093, people of 14 and over at work in the reference week (thousands), and table 4097's public
# employees, the year's four quarters; IBGE's population estimate for 1 July (table 6579), the same year
PNAD_URL = f"https://apisidra.ibge.gov.br/values/t/4093/n3/all/v/4090/p/{RAIS_YEAR}01-{RAIS_YEAR}04/c2/6794"
PNAD_PUBLIC_URL = f"https://apisidra.ibge.gov.br/values/t/4097/n3/all/v/4090/p/{RAIS_YEAR}01-{RAIS_YEAR}04/c11913/31727"
ESTIMATE_URL = f"https://apisidra.ibge.gov.br/values/t/6579/n3/all/v/9324/p/{RAIS_YEAR}"
# CNEFE's COD_ESPECIE of addresses where people work: farm (3), school (4), health (5), other purpose (6), religious
# (8); dwellings (1, 2) and buildings under construction (7) only for a CEP with none of these
WORK_ESPECIE = (3, 4, 5, 6, 8)
RAIS_SEP = ","
# RAIS jobs by where their workers are: at the establishment's CEP; public (natureza juridica 1xxx, and the state's
# companies, empresa publica 2011 and sociedade de economia mista 2038, as PNAD's public sector counts them), whose
# bodies register staff working all over a municipio or the country at one address (Belo Horizonte's state
# education secretariat 385,390 jobs on one CEP, Ebserh's federal hospitals 53,091 in Brasilia); and at clients'
# sites, the firms whose staff work for others (CNAE division 78 temporary and agency labour, 8011 security, 8111
# building services, 8121 cleaning). The last two are spread over the municipio by the jobs proxy.
KIND_AT_CEP, KIND_PUBLIC, KIND_AWAY = 0, 1, 2
PUBLIC_COMPANIES = ("2011", "2038")
AWAY_CNAE = ("78", "8011", "8111", "8121")


def _sevenzip():
    import shutil
    for p in (shutil.which("7z"), r"C:\Program Files\7-Zip\7z.exe", r"C:\Program Files (x86)\7-Zip\7z.exe"):
        if p and os.path.exists(p):
            return p
    raise SystemExit("7-Zip (7z.exe) is needed to read RAIS's .7z")


def rais_ceps():
    """RAIS's active jobs on 31 December by municipio (IBGE 6-digit), CEP and kind (KIND_AT_CEP, KIND_PUBLIC,
    KIND_AWAY), cached in data/raw/tier0/brazil/rais_<year>_cep.npz; with the establishments read."""
    import subprocess
    import pandas as pd
    path = os.path.join(BR_RAW, f"rais_{RAIS_YEAR}_cep.npz")
    if os.path.exists(path):
        z = np.load(path)
        return {k: z[k] for k in z.files}
    src = os.path.join(BR_RAW, "rais", f"RAIS_ESTAB_PUB_{RAIS_YEAR}.7z")
    if not os.path.exists(src):
        os.makedirs(os.path.dirname(src), exist_ok=True)
        b.fetch(RAIS_URL, os.path.relpath(src, b.RAW))
    cols = {"Município - Código": "mun", "CEP Estab": "cep", "Natureza Jurídica - Código": "nat", "Qtd Vínculos Ativos": "jobs",
            "CNAE 2.0 Classe - Código": "cnae"}
    proc = subprocess.Popen([_sevenzip(), "e", "-so", src], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    parts, n = [], 0
    for t in pd.read_csv(proc.stdout, sep=RAIS_SEP, encoding="latin-1", usecols=list(cols), dtype=str, chunksize=1_000_000):
        t = t.rename(columns=cols)
        n += len(t)
        j = pd.to_numeric(t.jobs, errors="coerce").fillna(0)
        nat, cnae = t.nat.str.strip(), t.cnae.str.strip().str.zfill(7)
        public = nat.str[:1].eq("1") | nat.isin(PUBLIC_COMPANIES)
        away = cnae.str[:2].isin(AWAY_CNAE) | cnae.str[:4].isin(AWAY_CNAE)
        t = pd.DataFrame({"mun": pd.to_numeric(t.mun, errors="coerce").fillna(0).astype(np.int32),
                          "cep": pd.to_numeric(t.cep, errors="coerce").fillna(0).astype(np.int32),
                          "kind": np.where(public, KIND_PUBLIC, np.where(away, KIND_AWAY, KIND_AT_CEP)).astype(np.int8),
                          "jobs": j})[j > 0]
        parts.append(t.groupby(["mun", "cep", "kind"], as_index=False).jobs.sum())
    proc.wait()
    t = pd.concat(parts).groupby(["mun", "cep", "kind"], as_index=False).jobs.sum()
    out = {"mun": t.mun.to_numpy(np.int32), "cep": t.cep.to_numpy(np.int32), "kind": t.kind.to_numpy(np.int8),
           "jobs": t.jobs.to_numpy(float), "establishments": np.array(n)}
    np.savez_compressed(path + ".part.npz", **out)
    os.replace(path + ".part.npz", path)
    k = out["kind"]
    print(f"  RAIS {RAIS_YEAR}: {n:,} establishments, {out['jobs'].sum():,.0f} active jobs ({out['jobs'][k == KIND_PUBLIC].sum():,.0f} "
          f"public, {out['jobs'][k == KIND_AWAY].sum():,.0f} at clients' sites) on {len(np.unique(out['cep'])):,} CEPs", flush=True)
    return out


def cnefe_cells():
    """CNEFE 2022's addresses by CEP, municipio (IBGE 6-digit) and res-9 cell: work addresses (WORK_ESPECIE) and all
    addresses, cached in data/raw/tier0/brazil/cnefe_cep_cells.npz from the 27 states' files."""
    import h3
    import pandas as pd
    path = os.path.join(BR_RAW, "cnefe_cep_cells.npz")
    if os.path.exists(path):
        z = np.load(path)
        return {k: z[k] for k in z.files}
    import zipfile
    frames = []
    for code, uf in UF.items():
        z = os.path.join(BR_RAW, "cnefe", f"{code}_{uf}.zip")
        if not os.path.exists(z):
            os.makedirs(os.path.dirname(z), exist_ok=True)
            b.fetch(CNEFE_URL.format(code=code, uf=uf), os.path.relpath(z, b.RAW))
        parts, n = [], 0
        with zipfile.ZipFile(z) as zf:
            member = next(m for m in zf.namelist() if m.lower().endswith(".csv"))
            with zf.open(member) as f:
                for t in pd.read_csv(f, sep=";", usecols=["COD_MUNICIPIO", "CEP", "LATITUDE", "LONGITUDE", "COD_ESPECIE"],
                                     dtype={"COD_MUNICIPIO": np.int32, "CEP": np.float64, "LATITUDE": np.float64,
                                            "LONGITUDE": np.float64, "COD_ESPECIE": np.float64}, chunksize=2_000_000):
                    n += len(t)
                    t = t.dropna()
                    # 11 m squares, so a few million lookups make the cells, not every address
                    parts.append(pd.DataFrame({"cep": t.CEP.astype(np.int32), "mun": (t.COD_MUNICIPIO // 10).astype(np.int32),
                                               "la": (t.LATITUDE * 1e4).round().astype(np.int32),
                                               "lo": (t.LONGITUDE * 1e4).round().astype(np.int32),
                                               "work": t.COD_ESPECIE.isin(WORK_ESPECIE).astype(np.int32), "all": 1})
                                 .groupby(["cep", "mun", "la", "lo"], as_index=False)[["work", "all"]].sum())
        t = pd.concat(parts).groupby(["cep", "mun", "la", "lo"], as_index=False)[["work", "all"]].sum()
        t["h3"] = np.fromiter((h3.str_to_int(h3.latlng_to_cell(a / 1e4, o / 1e4, 9)) for a, o in zip(t.la, t.lo)),
                              np.uint64, len(t))
        t = t.groupby(["cep", "mun", "h3"], as_index=False)[["work", "all"]].sum()
        frames.append(t)
        print(f"  CNEFE {uf}: {n:,} addresses, {int(t.work.sum()):,} work addresses, {t.cep.nunique():,} CEPs, "
              f"{len(t):,} CEP cells", flush=True)
    t = pd.concat(frames, ignore_index=True)
    out = {"cep": t.cep.to_numpy(np.int32), "mun": t.mun.to_numpy(np.int32), "h3": t.h3.to_numpy(np.uint64),
           "work": t.work.to_numpy(np.float32), "all": t["all"].to_numpy(np.float32)}
    np.savez_compressed(path + ".part.npz", **out)
    os.replace(path + ".part.npz", path)
    return out


def _sidra(url, name):
    with open(netget.cached_json(url, os.path.join(BR_RAW, name), timeout=60), encoding="utf-8") as f:
        return json.load(f)[1:]


def state_rates():
    """Per state (IBGE code): {"pnad": people at work a resident (PNAD), "rais": RAIS's jobs a resident, "public": the
    factor on RAIS's public bodies' jobs}. Public bodies' jobs are scaled to PNAD's public employees of the state:
    federal bodies register staff who work all over Brazil in Brasilia (DF's RAIS has 2.9 times its public employees;
    other states 0.9-1.3). PNAD's figures are the year's mean, all over IBGE's population estimate."""
    work, public, pop = {}, {}, {}
    for r in _sidra(PNAD_URL, f"pnad_4093_{RAIS_YEAR}.json"):
        work.setdefault(int(r["D1C"]), []).append(float(r["V"]) * 1000.0)
    for r in _sidra(PNAD_PUBLIC_URL, f"pnad_4097_public_{RAIS_YEAR}.json"):
        public.setdefault(int(r["D1C"]), []).append(float(r["V"]) * 1000.0)
    for r in _sidra(ESTIMATE_URL, f"estimate_6579_{RAIS_YEAR}.json"):
        pop[int(r["D1C"])] = float(r["V"])
    d = rais_ceps()
    uf = d["mun"] // 10000
    out = {}
    for c in UF:
        rp = float(d["jobs"][(uf == c) & (d["kind"] == KIND_PUBLIC)].sum())
        out[c] = {"pnad": float(np.mean(work[c])) / pop[c], "rais": float(d["jobs"][uf == c].sum()) / pop[c],
                  "public": float(np.mean(public[c])) / max(rp, 1.0)}
    return out


def _cell_index(sig, boundary, h):
    """Index of each h3 cell in sig: its own cell, else the nearest sig cell when the cell's centre is inside the
    boundary, else -1."""
    import h3
    from scipy.spatial import cKDTree
    cells = np.asarray(sig["h3"], np.uint64)
    order = np.argsort(cells)
    pos = np.minimum(np.searchsorted(cells[order], h), len(cells) - 1)
    out = np.where(cells[order][pos] == h, order[pos], -1)
    rest = np.flatnonzero(out < 0)
    if len(rest):
        ll = np.array([h3.cell_to_latlng(h3.int_to_str(int(c))) for c in h[rest]]).reshape(-1, 2)
        shapely.prepare(boundary)
        ins = shapely.contains_xy(boundary, ll[:, 1], ll[:, 0])
        if ins.any():
            lat0 = float(np.mean(boundary.bounds[1::2]))
            k = np.cos(np.radians(lat0))
            _, near = cKDTree(np.c_[np.asarray(sig["lon"]) * k, sig["lat"]]).query(np.c_[ll[ins, 1] * k, ll[ins, 0]])
            out[rest[ins]] = near
    return out


def _share(keys, w, cell, want):
    """Shares of each wanted key by weight, including cell -1 so an outside match still uses up the key."""
    import pandas as pd
    t = pd.DataFrame({"k": keys, "w": w, "c": cell})
    t = t[(t.w > 0) & t.k.isin(want)]
    t = t.groupby(["k", "c"], as_index=False).w.sum()
    t["w"] /= t.groupby("k").w.transform("sum")
    return t


def plan_jobs(city, boundary, sig, weight, ufs):
    """tier0's jobs hook for any planned Brazilian row (T-3747): RAIS's private jobs of the row's municipios at their
    CEP's work addresses (CNEFE; a CEP with none, at its addresses), else at the work addresses of the CEP's first five
    digits in its municipio, else the municipio's; public bodies' jobs over their municipio by weight; then, by
    weight over the whole row, the jobs that bring it up to its people at work (PNAD's rate by state x its people):
    informal work, own-account work and employers, none in RAIS. Only the share of each key's formal jobs at
    addresses inside the row counts. A row whose formal jobs pass its people at work keeps them all."""
    import pandas as pd
    df = plan_setores(city, boundary, ufs)
    units = [(c, g) for c, g in zip(df.CD_SETOR, df.geometry.values)]
    idx, near = england.cell_units(sig["lat"], sig["lon"], units)
    tract_mun = np.array([int(str(c)[:7]) // 10 for c in df.CD_SETOR])
    for u, p in near.items():  # a tract holding no cell lends its municipio to the nearest cell that has none
        if idx[p] < 0:
            idx[p] = u
    cell_mun = np.where(idx >= 0, tract_mun[np.maximum(idx, 0)], 0)
    if (cell_mun == 0).any():  # cells in no tract (the outline's edge) take the nearest tract's municipio
        from scipy.spatial import cKDTree
        have = np.flatnonzero(cell_mun > 0)
        _, k = cKDTree(np.c_[sig["lon"][have], sig["lat"][have]]).query(np.c_[sig["lon"][cell_mun == 0], sig["lat"][cell_mun == 0]])
        cell_mun[cell_mun == 0] = cell_mun[have[k]]
    muns = np.unique(cell_mun)
    wt = np.asarray(weight, float)
    pop = np.asarray(sig["pop"], float)
    out = np.zeros(len(wt))

    def by_weight(sel, total):
        s = wt[sel].sum()
        out[sel] += total * (wt[sel] / s if s > 0 else 1.0 / sel.sum())

    r = rais_ceps()
    mine = np.isin(r["mun"], muns)
    priv = mine & (r["kind"] == KIND_AT_CEP)
    left = pd.DataFrame({"mun": r["mun"][priv].astype(np.int64), "cep": r["cep"][priv].astype(np.int64), "jobs": r["jobs"][priv]})
    c = cnefe_cells()
    keep = np.isin(c["mun"], muns) | np.isin(c["cep"], left.cep.unique())
    c = {k: v[keep] for k, v in c.items()}
    cell = _cell_index(sig, boundary, c["h3"])
    cep, mun = c["cep"].astype(np.int64), c["mun"].astype(np.int64)
    own = np.where(pd.Series(c["work"]).groupby(cep).transform("sum").to_numpy() > 0, c["work"], c["all"])
    before = float(left.jobs.sum())
    steps = {}
    for name, kc, wc, kr in (("CEP", cep, own, lambda t: t.cep.to_numpy()),
                             ("CEP prefix", mun * 100000 + cep // 1000, c["work"], lambda t: (t.mun * 100000 + t.cep // 1000).to_numpy()),
                             ("municipio", mun, c["work"], lambda t: t.mun.to_numpy())):
        k = kr(left)
        sh = _share(kc, wc, cell, k)
        got = left.assign(k=k).merge(sh, on="k")
        got = got[got.c >= 0]
        jobs = got.jobs.to_numpy() * got.w.to_numpy()
        np.add.at(out, got.c.to_numpy(), jobs)
        hit = np.isin(k, sh.k.unique())
        steps[name] = float(jobs.sum())
        left = left[~hit]
    steps["by weight"] = float(left.jobs.sum())
    for m, j in left.groupby("mun").jobs.sum().items():
        by_weight(cell_mun == m, j)
    rates = state_rates()
    sel = mine & (r["kind"] == KIND_PUBLIC)
    pub = pd.Series(r["jobs"][sel]).groupby(r["mun"][sel]).sum()
    pub *= np.array([rates[m // 10000]["public"] for m in pub.index])
    sel = mine & (r["kind"] == KIND_AWAY)
    away = pd.Series(r["jobs"][sel]).groupby(r["mun"][sel]).sum()
    before += pub.sum() + away.sum()
    sh = _share(mun, c["all"], cell, muns)
    inside = sh.w.where(sh.c >= 0, 0).groupby(sh.k).sum()
    for counts in (pub, away):
        counts *= inside.reindex(counts.index, fill_value=1.0)
    for m, j in list(pub.items()) + list(away.items()):
        by_weight(cell_mun == m, j)
    formal = out.sum()
    cell_uf = cell_mun // 10000
    workers = sum(rates[int(u)]["pnad"] * pop[cell_uf == u].sum() for u in np.unique(cell_uf))
    extra = max(workers - formal, 0.0)
    by_weight(np.ones(len(out), bool), extra)
    P = max(pop.sum(), 1.0)
    J = sum(steps.values())
    print(f"  RAIS {RAIS_YEAR}: {formal:,.0f} formal jobs in {len(muns)} municipios ({pub.sum():,.0f} public, scaled to "
          f"PNAD's public employees, and {away.sum():,.0f} at clients' sites, by weight; the rest by " + ", ".join(f"{k} {v / max(J, 1):.1%}" for k, v in steps.items()) + f"); plus {extra:,.0f} "
          f"more up to the row's people at work ({workers:,.0f}, PNAD's rate by state); "
          f"{before - formal:,.0f} jobs at addresses outside the row dropped; {out.sum():,.0f} jobs, "
          f"{out.sum() / P:.3f} a resident", flush=True)
    return out, (f"RAIS {RAIS_YEAR} (MTE/PDET), active jobs by establishment at their CEP's addresses in IBGE CNEFE "
                 f"2022, public bodies' (scaled to PNAD Continua {RAIS_YEAR}'s public employees by state) and those of "
                 f"firms working at clients' sites over their municipio, plus jobs by the proxy up to the row's people at work (PNAD Continua's rate "
                 f"by state x its people)")


# ---------------------------------------------------------------- the household travel survey

def _survey_dir(city):
    d = raw(city, "od")
    hit = glob.glob(os.path.join(d, "**", "OD_2017_v1.dbf"), recursive=True)
    if not hit:
        z = os.path.join(d, "OD-2017.zip")
        if not os.path.exists(z):
            b.fetch(SURVEYS[city]["url"], z)
        import zipfile
        with zipfile.ZipFile(z) as zf:
            zf.extractall(d, [n for n in zf.namelist() if "Banco" in n or "Shape-OD2017" in n])
        hit = glob.glob(os.path.join(d, "**", "OD_2017_v1.dbf"), recursive=True)
    return os.path.dirname(os.path.dirname(hit[0]))


def _wmedian(v, w):
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, c[-1] / 2)])


def survey(city):
    """The survey's derived tables (cached JSON): people, workers by zone of the first job, the work
    from home share, home-to-job distance bands, and the zones as lon/lat polygons."""
    out = raw(city, row_caches.BR_SURVEY.format(city))
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            return json.load(f)
    import pyogrio
    base = _survey_dir(city)
    df = pyogrio.read_dataframe(glob.glob(os.path.join(base, "Banco*", "OD_2017_v1.dbf"))[0], read_geometry=False,
                                columns=["F_PESS", "FE_PESS", "CD_ATIVI", "ZONATRA1", "TRAB1_RE", "CO_DOM_X", "CO_DOM_Y",
                                         "CO_TR1_X", "CO_TR1_Y"])
    p = df[df.F_PESS == 1]
    people = float(p.FE_PESS.sum())
    w = p[p.CD_ATIVI.isin([1, 2]) & p.ZONATRA1.between(1, 517)]
    jobs = w.groupby(w.ZONATRA1.astype(int)).FE_PESS.sum()
    home = float(w.FE_PESS[w.TRAB1_RE == 1].sum())
    c = w[(w.TRAB1_RE == 2) & w.CO_TR1_X.notna() & w.CO_DOM_X.notna()]
    d = np.hypot(c.CO_TR1_X - c.CO_DOM_X, c.CO_TR1_Y - c.CO_DOM_Y).to_numpy() / 1000.0
    band = np.searchsorted(BAND_EDGES_KM, d, side="right") - 1
    counts = np.bincount(band, weights=c.FE_PESS.to_numpy(), minlength=len(BAND_EDGES_KM) - 1)
    zf = pyogrio.read_dataframe(glob.glob(os.path.join(base, "Mapas*", "Shape*", "Zonas_2017_region.shp"))[0],
                                columns=["NumeroZona"]).to_crs("EPSG:4326")
    zones = {int(z): mapping(make_valid(g).buffer(0)) for z, g in zip(zf.NumeroZona, zf.geometry)}
    res = {"source": SURVEYS[city]["name"], "url": SURVEYS[city]["url"], "people": people,
           "workers_in_zones": float(w.FE_PESS.sum()), "jobs_by_zone": {str(k): float(v) for k, v in jobs.items()},
           "work_at_home": home / float(w.FE_PESS.sum()), "band_edges_km": BAND_EDGES_KM,
           "band_counts": counts.tolist(), "commute_median_km": _wmedian(d, c.FE_PESS.to_numpy()),
           "commute_mean_km": float(np.average(d, weights=c.FE_PESS.to_numpy())),
           "zones": zones}
    with open(out + ".part", "w", encoding="utf-8") as f:
        json.dump(res, f)
    os.replace(out + ".part", out)
    return res


def survey_bands(city):
    """The bands with 0-2 and 2-4 km merged: between 2 km zones every neighbour pair sits at 2 or
    2.8 km, so the model cannot split them, and fitting the split drives the power to 2.3 (T-458)."""
    s = survey(city)
    e, c = s["band_edges_km"], s["band_counts"]
    return [e[0]] + e[2:], [c[0] + c[1]] + c[2:]


def survey_jobs(city, boundary, sig, weight):
    """Jobs per signal cell: the survey's workers by zone of their first job, scaled from the survey's
    population to the census's, spread inside each zone by weight; tier0's `jobs` hook."""
    s = survey(city)
    pop2022 = sum(p["pop"] for p, _ in units(city))
    k = pop2022 / s["people"]
    shapes = [(z, shape(g)) for z, g in s["zones"].items()]
    totals = {z: v * k for z, v in s["jobs_by_zone"].items()}
    out = england.spread_totals(sig["lat"], sig["lon"], shapes, totals, weight)
    print(f"  survey jobs: {len(totals)} zones, {sum(s['jobs_by_zone'].values()):,.0f} workers in 2017 x {k:.4f} "
          f"(census 2022 {pop2022:,} / survey {s['people']:,.0f} people) = {out.sum():,.0f}", flush=True)
    return out, f"{s['source']}, workers by zone of their first job (517 zones), scaled to the 2022 census population"


def check(args):
    """plan_jobs on built rows' res-9 cells (data/built/res9), the pack's jobs as the weight: jobs against the pack's,
    the largest cell's share, and the share of jobs that changes cell; reads only, writes nothing outside data/raw."""
    import built_dirs
    import plan_config
    import read_pack
    rows, _ = plan_config.load()
    rows = {r["id"]: r for r in rows if "BRA" in (r.get("units") or {})}
    print("state  people at work a resident (PNAD), RAIS's jobs a resident, public bodies' factor")
    for c, g in state_rates().items():
        print(f"  {UF[c]}  {g['pnad']:.3f}  {g['rais']:.3f}  {g['public']:.2f}")
    lines = []
    for rid in args or ["rec", "goi", "sal"]:
        row = rows[rid]
        header, a = read_pack.load_pack(rid, packs=built_dirs.res9())
        with open(os.path.join(b.PACKS, f"{rid}.boundary.geojson"), encoding="utf-8") as f:
            boundary = unite([make_valid(shape(ft["geometry"])) for ft in json.load(f)["features"]]).buffer(0)
        import h3
        ll = np.array([h3.cell_to_latlng(h3.int_to_str(int(c))) for c in a["h3"]])
        sig = {"h3": a["h3"].astype(np.uint64), "lat": ll[:, 0], "lon": ll[:, 1], "pop": a["pop"].astype(float)}
        before = a["jobs"].astype(float)
        print(f"{rid} {row['name']}:", flush=True)
        after, _ = plan_jobs(rid, boundary, sig, before, unit_states(row["units"]["BRA"]))
        P, B, A = sig["pop"].sum(), before.sum(), after.sum()
        moved = 0.5 * np.abs(after / A - before / B).sum()
        zone = a["zone"].astype(np.int64) if "zone" in a else np.zeros(len(before), np.int64)
        zb, za = np.bincount(zone, weights=before), np.bincount(zone, weights=after)
        lines.append((rid, P, B, A, before.max(), after.max(), zb.max() / B, za.max() / A, moved))
    # the gate's figures (checks/pack_gate.py) on res-9 cells: the densest cell, it over the root of the jobs in
    # thousands, the largest 2 km zone's share; now and with RAIS
    print(f"{'row':<6} {'people':>11} {'jobs now':>10} {'RAIS':>10} {'ratio':>6} {'a res.':>6} {'top cell':>15} "
          f"{'vs size':>9} {'top zone':>11} {'moved':>6}")
    for rid, P, B, A, cb, ca, zb, za, mv in lines:
        print(f"{rid:<6} {P:>11,.0f} {B:>10,.0f} {A:>10,.0f} {A / B:>6.2f} {A / P:>6.3f} {cb:>7,.0f} {ca:>7,.0f} "
              f"{cb / np.sqrt(B / 1000):>4.0f} {ca / np.sqrt(A / 1000):>4.0f} {zb:>5.1%} {za:>5.1%} {mv:>6.1%}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:2] == ["check"]:
        check(sys.argv[2:])
        sys.exit(0)
    city = sys.argv[1]
    us = units(city)
    g = unite([u[1] for u in us])
    km2 = 111.32 * 110.57 * 0.917  # degrees squared to km2 near 23.5 S
    print(f"{city}: {len(us)} municipalities, census 2022 {sum(p['pop'] for p, _ in us):,}, outline {g.geom_type}, "
          f"{len(getattr(g, 'geoms', [g]))} parts, {sum(len(q.interiors) for q in getattr(g, 'geoms', [g]))} holes, "
          f"about {g.area * km2:,.0f} km2, bounds {tuple(round(v, 3) for v in g.bounds)}")
    s = survey(city)
    tot = sum(s["band_counts"])
    print(f"survey: {s['people']:,.0f} people, {s['workers_in_zones']:,.0f} workers with a job zone, "
          f"work at home {s['work_at_home']:.1%}; home-to-job bands {s['band_edges_km'][:-1]}: "
          + " ".join(f"{c / tot:.3f}" for c in s["band_counts"]))
