"""python pipeline/census_targets/write.py <cc> with downloads in data/raw/census/<cc>/.
Counts are as published, including fractional survey weights. Only distinct mapped packs make a pair.
"""
import argparse
import csv
import io
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from census_targets import HERE, RAW, TIER, pack_units, read, registered  # noqa: E402

DL = RAW / "census"


def jp(packs):
    import build_city
    import japan

    units = {u: p for p in packs for u in build_city.CITIES[p]["prefectures"]}
    municipalities = {}
    for unit, pid in units.items():
        if len(unit) > 2:
            features = read(TIER / "japan" / f"municipalities_{unit}.geojson")["features"]
            municipalities.update({f["properties"]["code"]: pid for f in features})

    def place(code):
        # Table 4 lists Sapporo's wards separately from the city in the Ishikari outline.
        if code.startswith("011"):
            return units["01-ishikari"]
        return municipalities.get(code, units.get(code[:2]))

    for pref in sorted({u[:2] for u in units}):
        for w, h, n in japan.flows_table(pref)[["w", "h", "n"]].itertuples(index=False, name=None):
            if h not in ("home", "all"):
                yield place(h), place(w), n


def local_units(packs, iso, convert, key):
    import build_city

    planned = {u: p for p in packs for u in pack_units(p, iso)}
    owners = dict(zip(convert(list(planned)), planned.values()))
    for p in packs:
        for unit in build_city.CITIES[p].get(key, []):
            owners[unit] = p
    return owners


def fr(packs):
    import france

    owners = local_units(packs, "FRA", france.nuts_departements, "departements")

    def place(code):
        return owners.get(code[:3] if code.startswith("97") else code[:2])

    for h, w, n in france.flux().itertuples(index=False):
        yield place(h), place(w), n


def nl(packs):
    from plan_sources import NUTS

    def norm(name):
        return re.sub("[^a-z]", "", name.lower().replace("(cr)", ""))

    owners = {u: p for p in packs for u in pack_units(p, "NLD")}
    regions = read(RAW / "worldplan" / NUTS[0])["features"]
    by_name = {norm(r.get("NUTS_NAME") or r["NAME_LATN"]): owners[r["NUTS_ID"]]
               for r in (f["properties"] for f in regions) if r["NUTS_ID"] in owners}
    regs = read(DL / "nl/85481NED_WoonregioS.json")["value"]
    areas = {r["Key"].strip(): by_name.get(norm(r["Title"])) for r in regs if r["Key"].startswith("CR")}
    for r in read(DL / "nl/85481NED_2024_corop.json")["value"]:
        yield areas.get(r["WoonregioS"].strip()), areas.get(r["WerkregioS"].strip()), (r["BanenVanWerknemers_1"] or 0) * 1000


def it(packs):
    owners = {u: p for p in packs for u in pack_units(p, "ITA")}
    communes = {}
    provinces = defaultdict(Counter)
    with (DL / "it/Elenco-comuni-italiani.csv").open(encoding="latin-1", newline="") as f:
        rows = csv.reader(f, delimiter=";")
        header = [s.replace("\n", " ") for s in next(rows)]
        code = next(i for i, h in enumerate(header) if h.startswith("Codice Comune numerico con 110"))
        nuts = next(i for i, h in enumerate(header) if h.startswith("Codice NUTS3 2024"))
        for r in rows:
            if len(r) > nuts and r[code].strip():
                c = int(r[code])
                communes[c] = r[nuts]
                provinces[c // 1000][r[nuts]] += 1

    # A commune merged since 2011 takes its old province's most common NUTS-3.
    fallback = {k: v.most_common(1)[0][0] for k, v in provinces.items()}

    def place(prov, town):
        return owners.get(communes.get(int(prov) * 1000 + int(town), fallback.get(int(prov))))

    with zipfile.ZipFile(DL / "it/matrici_pendolarismo_2011.zip") as z:
        name = next(n for n in z.namelist() if n.endswith(".txt"))
        with io.TextIOWrapper(z.open(name), encoding="latin-1") as rows:
            for line in rows:
                r = line.split()
                if len(r) >= 14 and r[0] == "L" and r[5:7] == ["2", "2"]:
                    yield place(r[2], r[3]), place(r[7], r[8]), float(r[13])


def de(packs):
    import germany
    import openpyxl

    owners = local_units(packs, "DEU", germany.nuts_kreise, "kreise")
    # The inbound sheet mirrors the outbound one. Only five-digit headings and destinations are Kreise.
    book = openpyxl.load_workbook(DL / "de/krpend-k-0-202306-xlsx.xlsx", read_only=True)
    try:
        home = None
        for row in book["Auspendler Kreise"].iter_rows(min_row=9, values_only=True):
            if row[0] and row[2] is None:
                home = owners.get(row[0])
            elif home and row[2] in owners:
                yield home, owners[row[2]], row[4]
    finally:
        book.close()


# 2011 districts merged since, to their 2023 district (ITL3 2025 is built from 2023 districts)
MERGED = {**{k: "bournemouth christchurch and poole" for k in ("bournemouth", "christchurch", "poole")},
          **{k: "dorset" for k in ("east dorset", "north dorset", "purbeck", "west dorset", "weymouth and portland")},
          **{k: "west suffolk" for k in ("forest heath", "st edmundsbury")},
          **{k: "east suffolk" for k in ("suffolk coastal", "waveney")},
          **{k: "somerset" for k in ("mendip", "sedgemoor", "south somerset", "taunton deane", "west somerset")},
          **{k: "buckinghamshire" for k in ("aylesbury vale", "chiltern", "south bucks", "wycombe")},
          **{k: "north northamptonshire" for k in ("corby", "east northamptonshire", "kettering", "wellingborough")},
          **{k: "west northamptonshire" for k in ("daventry", "northampton", "south northamptonshire")},
          **{k: "cumberland" for k in ("allerdale", "carlisle", "copeland")},
          **{k: "westmorland and furness" for k in ("barrowinfurness", "eden", "south lakeland")},
          **{k: "north yorkshire" for k in ("craven", "hambleton", "harrogate", "richmondshire", "ryedale", "scarborough", "selby")},
          "shepway": "folkestone and hythe"}


def gb(packs):
    import england
    import shapely
    from shapely.geometry import shape

    def norm(name):
        name = re.sub(r",? (city|county) of$", "", name.lower().replace("-", ""))
        return re.sub("[^a-z ]", "", name).strip()

    owners = {u: p for p in packs for u in pack_units(p, "GBR")}
    itl = [(f["properties"]["ITL325CD"], shapely.make_valid(shape(f["geometry"])))
           for f in read(TIER / "itl3_jan2025_uk_bgc.geojson")["features"]]
    districts = {}
    for f in read(TIER / "lad_dec2023_uk_bgc.geojson")["features"]:
        pt = shapely.make_valid(shape(f["geometry"])).representative_point()
        code = next((c for c, g in itl if g.contains(pt)), None)
        districts[norm(f["properties"]["LAD23NM"])] = owners.get(code)

    areas = {}
    with (DL / "gb/msoa11_names.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            lad = norm(re.sub(r" [0-9]+$", "", r["GEOGRAPHY_NAME"]))
            lad = MERGED.get(lad, lad)
            areas[r["GEOGRAPHY_CODE"]] = districts.get(lad) or districts.get("the " + lad) or districts.get(lad.removeprefix("the "))
    for h, w, n in england.wu01ew().itertuples(index=False):
        yield areas.get(h), areas.get(w), n


def us(packs):
    from plan_zones import commute_flows

    owners = local_units(packs, "USA", list, "counties")
    # ACS uses Connecticut planning regions. Approximate each by its largest old county by population.
    regions = {"09110": "09003", "09120": "09001", "09130": "09007", "09140": "09009", "09150": "09015",
               "09160": "09005", "09170": "09009", "09180": "09011", "09190": "09001"}
    owners.update({region: owners.get(county) for region, county in regions.items()})
    for home, destinations in commute_flows("USA").items():
        for work, count in destinations.items():
            yield owners.get(home), owners.get(work), int(count)


SOURCES = {
    "us": (us, "ACS 2016-2020 5-year, residence county to workplace county, workers 16+", 2020, False, None),
    "jp": (jp, "Census table 4, employed people by municipality, home workplaces excluded", 2020, True, None),
    "fr": (fr, "INSEE MOBPRO, employed people by commune of usual workplace", 2022, True, ["FR"]),
    "nl": (nl, "CBS StatLine 85481NED, December employee jobs by COROP (provisional)", 2024, True, ["NL"]),
    "it": (it, "ISTAT Matrice del pendolarismo, daily work trips between communes (L)", 2011, False, ["IT"]),
    "de": (de, "BA Pendlerverflechtungen nach Kreisen, employees subject to social insurance, 30 June",
           2023, True, ["DE"]),
    "gb": (gb, "Census WU01EW, MSOA of residence to workplace in England and Wales", 2011, False,
           [f"TL{x}" for x in "CDEFGHIJKL"]),
}


def write(cc):
    flows, source, year, counts_home_workers, area = SOURCES[cc]
    packs = registered(cc)
    pairs = Counter()
    for home, work, count in flows(packs):
        if home and work and home != work and count:
            pairs[f"{home}>{work}"] += count
    if not pairs:
        raise ValueError(f"{cc}: no mapped pairs")
    target = dict(source=source, year=year, counts_home_workers=counts_home_workers, area=area,
                  packs=packs, pairs=dict(sorted(pairs.items())))
    (HERE / f"{cc}.json").write_text(json.dumps(target, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{cc}: {len(packs)} packs, {len(pairs)} pairs, {sum(pairs.values()):,.3f} commuters", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cc", choices=SOURCES, type=str.lower)
    write(parser.parse_args().cc)
