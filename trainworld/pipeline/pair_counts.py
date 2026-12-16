"""T-5960: the all-mode pair sets, each converted once from its raw download into survey_pairs/<set>.json, which
survey_targets.json names under one card (`pair_sets`) and survey_targets.pairs reads beside the hand rows.

    python pipeline/pair_counts.py jp [CSV]    MLIT net-flow survey FY2015, prefecture to prefecture (annual,
                                               main mode), onto the 41 Japanese packs
    python pipeline/pair_counts.py us [DIR]    NextGen NHTS OD 2022 (annual passenger OD zip and the zone
                                               shapefile zip), onto the US places

Every row is a count between two game places in the game's unit: one-way trips a day, both ways together, on the
average day (annual / 365), all modes, domestic. A row's ends are the places summed to the source's zones; pairs
inside one place drop, and pairs under MIN_DAY a day are left out (small cells are noise). Each row keeps its steps
and both ends' people, so a reader sees how well the zones line up.

Japan: the packs are built from MLIT's own zones (japan_zones.py: a prefecture zone is its prefecture, Hokkaido's
three zones and Sapporo's pack are its four standard regions; the metro packs below), so the map is exact.
The US: a NextGen zone joins the place whose outline holds most of its people (the world field's r5 cells by their
centres); a zone no place holds the most of is left out. Zone people and the shared people (the zone's people inside
its place) are recorded beside the place's own, and the zones left out are printed and kept in the file
(`left_out`). Only trips over US_MIN_MI route miles count.
"""
import argparse
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import shared_lock  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).with_name("survey_pairs")
ROWS = ROOT / "app/src/game/market-rows.json"
SOURCES = ROOT / "data/sources"
MIN_DAY = 1000.0
# A US row counts NextGen's trips over 150 route miles (its band edge nearest 250 km): the game works out a far pair at
# its two centres, so only long trips are its like; a zone of the rest of a state borders metro areas hundreds of km
# from its place's centre, and the short trips across that line are most of its count (Dallas - Lubbock 86k a day,
# 12k of them over 150 miles)
US_MIN_MI = 150

# MLIT's zones: prefectures by JIS code, Hokkaido in four (1 north, 48 east, 49 centre, 50 south)
HOKKAIDO = {"01-kamikawa": 1, "01-rumoi": 1, "01-soya": 1, "01-tokachi": 48, "01-okhotsk": 48, "01-kushiro": 48,
            "01-nemuro": 48, "01-oshima": 50, "01-hiyama": 50}
# the metro packs (notes/T-420.md; Sapporo's pack is central Hokkaido, T-3688); every other pack is in japan_zones.json
JP_METRO = {"tyo": [8, 11, 12, 13, 14], "osa": [26, 27, 28, 29], "ngo": [21, 23, 24], "fuk": [40], "sdj": [4],
            "hij": [34], "spk": [49]}
JP_MODES = ("air", "rail", "ferry", "bus", "car")


def jp_zones():
    """{pack id: [MLIT zone codes]} for every Japanese pack, each of MLIT's 50 zones in exactly one."""
    plan = json.loads((Path(__file__).with_name("japan_zones.json")).read_text(encoding="utf-8"))["zones"]
    out = dict(JP_METRO)
    for z, v in plan.items():
        out[z] = sorted({HOKKAIDO[u] if u.startswith("01-") else int(u) for u in v["units"]})
    codes = sorted(c for cs in out.values() for c in cs)
    if codes != sorted(set(range(1, 48)) | {48, 49, 50}):
        raise ValueError(f"Japan's packs don't cover MLIT's 50 zones once each: {codes}")
    return out


def jp_flows(path):
    """{(origin code, destination code): [air, rail, ferry, bus, car, all]} in thousands a year, one way."""
    text = Path(path).read_bytes().decode("cp932")
    out = {}
    for r in list(csv.reader(io.StringIO(text)))[2:]:
        if r and r[0].strip():
            out[(int(r[0]), int(r[2]))] = [float(x) if x.strip() else 0.0 for x in r[4:10]]
    return out


def jp_pair(flows, a, b):
    """Both ways between two sets of MLIT zones, thousands a year by mode and all."""
    tot = np.zeros(6)
    for x in a:
        for y in b:
            for k in ((x, y), (y, x)):
                tot += flows.get(k, 0.0)
    return tot


def jp_rows(path):
    flows = jp_flows(path)
    zones = jp_zones()
    rows = json.loads(ROWS.read_text(encoding="utf-8"))
    jp = sorted(z for z, r in rows.items() if r["country"] == "JP")
    if sorted(zones) != jp:
        raise ValueError(f"Japan's market places {jp} are not the mapped packs {sorted(zones)}")
    out = []
    for i, a in enumerate(jp):
        for b in jp[i + 1:]:
            t = jp_pair(flows, zones[a], zones[b])
            day = t[5] * 1000 / 365
            if day < MIN_DAY:
                continue
            ends = " - ".join("+".join(f"{c:02d}" for c in zones[z]) for z in (a, b))
            split = ", ".join(f"{m} {v:,.0f}" for m, v in zip(JP_MODES, t[:5]) if v > 0)
            out.append({"id": f"jp-mlit-{a}-{b}", "places": [[a], [b]], "countries": ["JP", "JP"], "value": round(day),
                        "people": [round(rows[a]["pop"]), round(rows[b]["pop"])],
                        "steps": f"MLIT zones {ends}: {t[5]:,.0f} thousand a year both ways ({split}) x 1,000 / 365 = {day:,.0f}"})
    return out, {}


def us_zone_shapes(shapes_zip):
    """(zone ids, shapely geometries in lon/lat) from the NextGen zone shapefile zip."""
    import pyogrio
    z = zipfile.ZipFile(shapes_zip)
    shp = next(n for n in z.namelist() if n.lower().endswith(".shp"))
    df = pyogrio.read_dataframe(f"/vsizip/{Path(shapes_zip).as_posix()}/{shp}")
    if df.crs is not None and df.crs.to_epsg() not in (4269, 4326, None):
        df = df.to_crs(4326)
    return list(df["zone_id"]), list(df.geometry.buffer(0))


def us_units(zone_ids, geoms, places):
    """{zone id: place id} by the most people (world field r5 cells by their centres), and per zone (people,
    people inside its place)."""
    import shapely
    from shapely.geometry import shape
    import world_field as W
    wf = W.load()
    us = next(n for n, c in enumerate(wf.countries) if c["iso2"] == "US")
    r5 = wf.r5
    k = np.nonzero((r5.country == us) & (r5.pop > 0))[0]
    pts = shapely.points(r5.lon[k], r5.lat[k])
    tree = shapely.STRtree(pts)
    zone_of = np.full(len(k), -1)
    g, cell = tree.query(np.array(geoms), predicate="contains")
    zone_of[cell] = g
    place_of = np.full(len(k), -1)
    outlines = []
    for n, z in enumerate(places):
        p = ROOT / f"data/packs/{z}.boundary.geojson"
        d = shared_lock.read_json(p)
        for f in (d["features"] if d.get("type") == "FeatureCollection" else [d]):
            outlines.append((n, shape(f.get("geometry", f)).buffer(0)))
    g, cell = tree.query(np.array([o for _, o in outlines]), predicate="contains")
    place_of[cell] = np.array([n for n, _ in outlines])[g]
    return join_zones(zone_of, place_of, r5.pop[k], zone_ids, places)


def join_zones(zone_of, place_of, pop, zone_ids, places):
    """Each cell's zone and place index (-1: none) and people -> ({zone id: the place holding over half its
    people}, {zone id: (people, people in that place)}, the zones with people that no place holds over half of, as
    [zone id, people, the largest place's share])."""
    unit, people, left = {}, {}, []
    for zi, zid in enumerate(zone_ids):
        mine = zone_of == zi
        total = float(pop[mine].sum())
        if total <= 0:
            continue
        held = mine & (place_of >= 0)
        by = np.bincount(place_of[held], pop[held], len(places))
        best = int(np.argmax(by))
        if by[best] > total / 2:
            unit[zid] = places[best]
            people[zid] = (total, float(by[best]))
        else:
            left.append([zid, round(total), round(float(by[best]) / total, 3)])
    return unit, people, left


US_MODES = ("air", "rail", "vehicle", "atf")


def us_flow(r):
    """One NextGen OD row (one way, a year): [every length, over US_MIN_MI miles, each of US_MODES over it]."""
    x = lambda c: float(r[c] or 0)
    return ([x("annual_total_trips"), x("distance_150_300") + x("distance_gt300")]
            + [x(f"{m}_150_300mi") + x(f"{m}_gt300mi") for m in US_MODES])


def us_rows(folder):
    folder = Path(folder)
    rows = json.loads(ROWS.read_text(encoding="utf-8"))
    places = sorted(z for z, r in rows.items() if r["country"] == "US")
    zone_ids, geoms = us_zone_shapes(folder / "NextGen_OD_Zone_ESRI_11152022.zip")
    unit, people, left = us_units(zone_ids, geoms, places)
    for zid, n, share in left:
        print(f"zone {zid} left out: {n:,} people, the most in one place {share:.0%}")
    modes = US_MODES
    acc, unknown, known = {}, set(), set(zone_ids)
    z = zipfile.ZipFile(folder / "2022_Passenger_OD_Annual.zip")
    name = next(n for n in z.namelist() if n.lower().endswith("_data.csv"))
    with z.open(name) as f:
        for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8")):
            o, d = r["origin_zone_id"], r["destination_zone_id"]
            unknown |= {o, d} - known
            a, b = unit.get(o), unit.get(d)
            if a is None or b is None or a == b:
                continue
            key = tuple(sorted((a, b)))
            acc.setdefault(key, np.zeros(2 + len(modes)))
            acc[key] += us_flow(r)
    if unknown:
        raise ValueError(f"OD zones missing from the zone shapefile: {sorted(unknown)[:10]}")
    zones_of = {}
    for zid, p in unit.items():
        zones_of.setdefault(p, []).append(zid)
    out = []
    for (a, b), v in sorted(acc.items()):
        day = v[1] / 365
        if day < MIN_DAY:
            continue
        zp = [sum(people[x][0] for x in zones_of[p]) for p in (a, b)]
        shared = [sum(people[x][1] for x in zones_of[p]) for p in (a, b)]
        split = ", ".join(f"{m} {x:,.0f}" for m, x in zip(modes, v[2:]) if x > 0)
        out.append({"id": f"us-nextgen-{a}-{b}", "places": [[a], [b]], "countries": ["US", "US"], "value": round(day),
                    "people": [round(rows[a]["pop"]), round(rows[b]["pop"])],
                    "zone_people": [round(x) for x in zp], "shared_people": [round(x) for x in shared],
                    "steps": f"zones {'+'.join(sorted(zones_of[a]))} - {'+'.join(sorted(zones_of[b]))}: {v[1]:,.0f} a year "
                             f"over {US_MIN_MI} miles both ways ({split}; {v[0]:,.0f} at every length) / 365 = {day:,.0f}"})
    return out, {"left_out": left}


SETS = {"jp": ("jp_mlit_2015", jp_rows, SOURCES / "mlit_netflow_2015/jp2015_pref_annual_rep.csv"),
        "us": ("us_nextgen_2022", us_rows, SOURCES / "nhts_nextgen_2022")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("set", choices=sorted(SETS))
    ap.add_argument("raw", nargs="?", help="the raw download (default under data/sources)")
    a = ap.parse_args(argv)
    sid, conv, default = SETS[a.set]
    raw = Path(a.raw or default)
    rows, extra = conv(raw)
    OUT.mkdir(exist_ok=True)
    doc = {"set": sid, "from": raw.name, **extra, "rows": rows}
    text = "{\n" + ",\n".join(f' "{k}": {json.dumps(v)}' for k, v in doc.items() if k != "rows")
    text += ',\n "rows": [\n' + ",\n".join("  " + json.dumps(r, ensure_ascii=False) for r in rows) + "\n ]\n}\n"
    shared_lock.write_atomic(OUT / f"{sid}.json", text)
    print(f"wrote {OUT / (sid + '.json')}: {len(rows)} pairs over {MIN_DAY:,.0f} a day")
    return 0


if __name__ == "__main__":
    sys.exit(main())
