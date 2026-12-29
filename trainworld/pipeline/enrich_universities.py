"""T-152: optional university attendance inputs from IPEDS 2023, for any US city pack
(New York first; the other registered cities T-142). `enrich_universities.py <city>`.

Active degree-granting reporting institutions; degree/certificate-seeking
undergraduates plus graduates, excluding exclusively distance-education students.
For mergers and campus locations see docs/data-register.md "The United States' sources".
"""
import csv
import hashlib
import json
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Point

import build_city as b
import campus_pools
import tier0
from enrich_airports import cell_of
import packio
import spread
import wfh

YEAR = 2023
FILES = (f"hd{YEAR}", f"ef{YEAR}a_dist", f"ef{YEAR - 1}a_dist")
FORMER = Path(__file__).with_name("university_former_names.csv")
NON_SITE = re.compile(r"\b(?:farms?|field|extension|research|laborator\w*|offices?|outreach|recreation|"
                      r"greenhouse|institute|observatory|airport|mail services|adult education|community college)\b")
BASE = "https://nces.ed.gov/ipeds/datacenter/data/"


def source(name):
    path = b.fetch(BASE + name + ".zip", name + ".zip")
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        with z.open(name) as f:
            result = pd.read_csv(f, encoding="utf-8-sig", encoding_errors="replace")
    result.columns = result.columns.str.strip().str.upper()
    return result, digest


def eligible(enrollment):
    """Eligible students by UNITID (degree-seeking undergraduates + graduates, less exclusively
    online), and the UNITIDs whose counts are invalid."""
    levels = enrollment[enrollment.EFDELEV.isin([3, 12])].copy()
    # A structural blank (A=not applicable) is zero ONLY when the reported non-distance
    # cohort already equals the total. Other missing/negative counts remain unknown.
    if {"XEFDEEXC", "EFDENON"} <= set(levels.columns):
        proven_in_person = (levels.EFDEEXC.isna() & (levels.XEFDEEXC == "A") &
                            (levels.EFDENON == levels.EFDETOT) & (levels.EFDETOT >= 0))
        levels.loc[proven_in_person, "EFDEEXC"] = 0
    # A missing/negative online count without that evidence is not zero enrollment.
    valid = (levels.EFDETOT.notna() & levels.EFDEEXC.notna() &
             (levels.EFDETOT >= 0) & (levels.EFDEEXC >= 0) & (levels.EFDEEXC <= levels.EFDETOT))
    invalid_ids = set(levels.loc[~valid, "UNITID"])
    levels = levels[valid].copy()
    totals = levels.groupby("UNITID")[["EFDETOT", "EFDEEXC"]].sum()
    totals["eligible"] = totals.EFDETOT - totals.EFDEEXC
    return totals, invalid_ids


def merged_sites(directory, previous):
    """T-142: an institution that absorbed others this year (their ACT "C", NEWID pointing at it)
    reports one total at its own directory point, which put all twelve Connecticut community
    colleges (2023) at Hartford. Split its total over its own and the absorbed campuses' points
    by each one's own eligible enrollment the year before. {UNITID: [(unitid, name, lat, lon,
    share)]}; an institution without prior counts stays whole."""
    if previous is None:
        return {}
    prior, _ = eligible(previous)
    absorbed = directory[(directory.NEWID > 0) & (directory.ACT.astype(str).str.strip() == "C")]
    sites = {}
    for target, group in absorbed.groupby("NEWID"):
        rows = pd.concat([directory[directory.UNITID == target], group])
        rows = rows[np.isfinite(rows.LATITUDE) & np.isfinite(rows.LONGITUD)]
        weights = np.array([max(0.0, float(prior.eligible.get(u, 0.0))) for u in rows.UNITID])
        if len(rows) < 2 or weights.sum() <= 0:
            continue
        sites[int(target)] = [(int(r.UNITID), r.INSTNM, float(r.LATITUDE), float(r.LONGITUD), float(w / weights.sum()))
                              for r, w in zip(rows.itertuples(), weights) if w > 0]
    return sites


def institutions(directory, enrollment, boundary, previous=None):
    """Select non-overlapping level rows and exclude online-only pupils, not campuses.
    `previous`: the year before's enrollment, to split this year's mergers (`merged_sites`)."""
    if directory.UNITID.duplicated().any() or enrollment.duplicated(["UNITID", "EFDELEV"]).any():
        raise ValueError("duplicate IPEDS institution/level rows")
    totals, invalid_ids = eligible(enrollment)
    sites = merged_sites(directory, previous)
    shapely.prepare(boundary)  # T-425: the whole IPEDS directory is tested against the outline
    matched, excluded = [], []
    for r in directory.itertuples():
        if not np.isfinite(r.LATITUDE) or not np.isfinite(r.LONGITUD):
            excluded.append({"unitid": int(r.UNITID), "reason": "missing_coordinates"})
            continue
        pieces = sites.get(int(r.UNITID), [(int(r.UNITID), r.INSTNM, float(r.LATITUDE), float(r.LONGITUD), 1.0)])
        inside = [p for p in pieces if boundary.covers(Point(p[3], p[2]))]
        if not inside:
            continue
        reason = None
        if str(r.ACT).strip() not in {"A", "N", "R"} or r.CYACTIVE != 1 or r.NEWID > 0:
            reason = "child_merged_or_inactive"
        elif r.DEGGRANT != 1:
            reason = "not_degree_granting"
        elif r.UNITID in invalid_ids:
            reason = "invalid_enrollment_or_online_count"
        elif r.UNITID not in totals.index:
            reason = "missing_enrollment"
        elif totals.loc[r.UNITID, "eligible"] <= 0:
            reason = "no_in_person_eligible_enrollment"
        if reason:
            excluded.append({"unitid": int(r.UNITID), "name": r.INSTNM, "reason": reason})
            continue
        t = totals.loc[r.UNITID]
        for unitid, name, lat, lon, share in inside:
            row = dict(unitid=int(r.UNITID), name=r.INSTNM, lat=lat, lon=lon,
                       enrollment=int(round(t.eligible * share)),
                       total_degree_seeking_and_grad=int(round(t.EFDETOT * share)),
                       exclusively_online=int(round(t.EFDEEXC * share)), system=str(r.F1SYSNAM).strip())
            if r.UNITID in sites:
                row |= dict(campus_unitid=unitid, campus=name, share=share)
            matched.append(row)
    return matched, excluded


def adult_weights(blocks):
    cols = ["B01001_E001"] + [f"B01001_E{i:03d}" for i in [3, 4, 5, 6, 27, 28, 29, 30]]
    keys = wfh.tract_key(blocks.geoid.str[:11].to_numpy())
    age = wfh.extract("b01001", cols, keys, b.RAW, b.fetch).set_index("key")
    for c in cols:
        age[c] = pd.to_numeric(age[c], errors="raise").clip(lower=0)
    age["adults"] = age.B01001_E001 - age[cols[1:]].sum(axis=1, min_count=8)
    age["share"] = age.adults / age.B01001_E001.replace(0, np.nan)
    ordinary = age[~age.index.str.startswith("09-")]
    county = ordinary.groupby(ordinary.index.str[:5])[["adults", "B01001_E001"]].sum()
    county_share = (county.adults / county.B01001_E001.replace(0, np.nan)).dropna().to_dict()
    metro = age.adults.sum() / age.B01001_E001.sum()
    shares = age.share.reindex(keys).to_numpy()
    missing = ~np.isfinite(shares)
    shares = np.where(missing, [county_share.get(g, metro) for g in blocks.geoid.str[:5]], shares)
    if not np.isfinite(shares).all() or ((shares < 0) | (shares > 1)).any():
        raise ValueError("invalid adult origin shares")
    return blocks["pop"].to_numpy() * shares, int(missing.sum())


def college_name(name):
    s = campus_pools._fold(name).replace("&", " and ").replace("'", "").replace(".", "")
    return re.sub(r"\bst\b", "saint", re.sub(r"[\W_]+", " ", s).strip().removeprefix("the "))


def college_names(directory):
    names = {}

    def add(name, unit):
        if " " in name and len(name) >= campus_pools.NAME_MIN:
            names.setdefault(name, set()).add(unit)

    for row in directory.itertuples():
        name = college_name(row.INSTNM)
        add(name, row.UNITID)
        add(re.sub(r" (main campus|system|district)$", "", name), row.UNITID)
        for alias in str(row.IALIAS).split("|"):
            add(college_name(alias), row.UNITID)
    with FORMER.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for alias in row["names"].split("|"):
                add(college_name(alias), int(row["unitid"]))
    return campus_pools._Names(names)


def college_owner(names, name):
    s = college_name(name)
    matches = names.held_labels(s)
    if not matches:
        return None
    longest = max(len(label) for label, _ in matches)
    owners = set()
    for label, units in matches:
        if len(label) == longest:
            if NON_SITE.search(s.replace(label, " ", 1)):
                return None
            owners.update(units)
    return next(iter(owners)) if len(owners) == 1 else None


def college_sites(directory, records, campuses, boundary):
    two_year = set(directory.loc[directory.C21BASIC.isin([*range(1, 15), 23]), "UNITID"])
    wanted = {r["unitid"] for r in records if "campus_unitid" not in r} & two_year
    if not wanted:
        return {}
    names = college_names(directory)
    valid = directory[np.isfinite(directory.LATITUDE) & np.isfinite(directory.LONGITUD)]
    addresses = shapely.STRtree(shapely.points(valid.LONGITUD, valid.LATITUDE))
    units = valid.UNITID.to_numpy()
    sites = campuses[campuses.kind.isin(tier0.CAMPUS_KINDS) & (campuses.name != "")]
    sites = sites[~tier0.not_campus(sites.name) & shapely.contains_xy(boundary, sites.lon.to_numpy(float), sites.lat.to_numpy(float))]
    groups = {}
    for site in sites.sort_values("m2", ascending=False).itertuples():
        unit = college_owner(names, site.name)
        if unit not in wanted:
            continue
        point = Point(site.lon, site.lat)
        shape = shapely.make_valid(shapely.from_wkt(site.wkt)) if site.wkt else point
        if any(units[i] != unit for i in addresses.query(shape, predicate="covers")):
            continue
        group = groups.setdefault(unit, [])
        if not any(g.covers(point) for _, g in group):
            group.append((site, shape))
    return groups


def shared_campuses(record, group, index, nres_of):
    if len(group) < 2:
        return []
    k = np.cos(np.radians(record["lat"]))
    address = Point(k * record["lon"], record["lat"])
    distance = [111200 * shapely.transform(g, lambda xy: xy * [k, 1]).distance(address) for _, g in group]
    if max(distance) <= 2000:
        return []
    placed = []
    for (site, _), d in zip(group, distance):
        spread = tier0.campus_spread(site.wkt, site.m2, index, nres_of)
        if spread is None:
            cell, _ = cell_of(index, site.lat, site.lon, 500.0)
            if cell is None:
                print(f"  off every cell: {site.name}", flush=True)
                continue
            spread = ([cell], np.ones(1))
        placed.append((site, d, spread))
    if len(placed) < 2 or all(d <= 2000 for _, d, _ in placed):
        return []
    ha = np.array([s.m2 / 1e4 if s.m2 > 0 else tier0.CAMPUS_POINT_HA for s, _, _ in placed])
    main = min(range(len(placed)), key=lambda i: (placed[i][1] > 2000, placed[i][1] > 0, -ha[i]))
    counts = campus_pools.allot(record["enrollment"], ha, main)
    return [(s.name, float(count), spread) for (s, _, spread), count in zip(placed, counts)]


def university_inputs(boundary, index, cell_count, spread_at=None, *, campuses=None, nres_of=None):
    inputs, hashes = zip(*(source(name) for name in FILES))
    directory, current, previous = inputs
    records, excluded = institutions(directory, current, boundary, previous)
    groups = college_sites(directory, records, campuses, boundary) if campuses is not None and "C21BASIC" in directory else {}
    weights = np.zeros(cell_count, np.float64)
    matched, omitted, snaps = [], [], []
    spread_sites = 0
    for r in records:
        lat, lon = r["lat"], r["lon"]
        shared = shared_campuses(r, groups.get(r["unitid"], []), index, nres_of)
        if shared:
            for _, count, (cells, shares) in shared:
                np.add.at(weights, cells, count * shares)
            matched.append(r | {"campuses": [dict(name=name, students=count) for name, count, _ in shared]})
            spread_sites += 1
            continue
        outline = spread_at(lat, lon) if spread_at else None
        if outline is not None:
            cells, shares = outline
            np.add.at(weights, cells, r["enrollment"] * shares)
            matched.append(r | {"cells": len(set(cells))})
            spread_sites += 1
            continue
        cell, distance = cell_of(index, lat, lon, 500.0)
        if cell is None:
            print(f"  off every cell: {r['name']} ({r['enrollment']} students)", flush=True)
            omitted.append(r | {"reason": "no_existing_cell_within_500m"})
            continue
        if distance:
            snaps.append(dict(unitid=r["unitid"], distance_m=distance))
        weights[cell] += r["enrollment"]
        matched.append(r | {"cell": cell})
    enrollment = weights.astype("<f4")
    enrolled = float(enrollment.sum(dtype=np.float64))
    source_total = sum(r["enrollment"] for r in records)
    placed = sum(r["enrollment"] for r in matched)
    if source_total and (not placed or (placed < 0.95 * source_total and len(omitted) > max(1, 0.05 * len(records)))):
        raise ValueError("university location coverage below 95%")
    metadata = dict(
        coverage="Matched active degree-granting IPEDS reporting institutions in the pack boundary; undergraduate degree/certificate-seeking and graduate students, excluding exclusively online enrollment",
        year=YEAR, enrolled=enrolled, institutions=len({r["unitid"] for r in matched}),
        sites=len(matched), merged_campus_sites=sum(1 for r in matched if "campus_unitid" in r),
        exclusively_online_excluded=sum(r["exclusively_online"] for r in records),
        location_match_share=placed / source_total if source_total else 1.0,
        source_total=source_total, spread_sites=spread_sites, attendance_factor=0.6, decay_m=6000,
        limitations=f"One address except mapped two-year branches and mergers in {YEAR} (split by {YEAR - 1} enrollment); adult homes and attendance/timing estimated; no nondegree undergraduates or staff",
        sources=[BASE + name + ".zip" for name in FILES],
        source_sha256={name + ".zip": digest for name, digest in zip(FILES, hashes)})
    audit = dict(metadata=metadata, institutions=matched, excluded=excluded, omitted=omitted, snaps=snaps)
    report = f"{len(matched)} IPEDS sites, {enrolled:,.0f} students of {source_total:,}, {spread_sites} sites spread over their outlines"
    return enrollment, metadata, audit, report


def main(city="nyc"):
    cfg = b.CITIES[city]
    boundary = b.build_boundary(city, cfg)
    stem = os.path.join(b.PACKS, city)
    with open(stem + ".json") as f:
        header = json.load(f)
    with open(stem + ".bin", "rb") as f:
        buf = f.read()
    a = next(a for a in header["arrays"] if a["name"] == "h3")
    cells = np.frombuffer(buf, dtype="<u8", count=a["count"], offset=a["offset"])
    index = {int(c): i for i, c in enumerate(cells)}
    enrollment, metadata, audit, _ = university_inputs(boundary, index, len(cells))
    blocks = pd.read_csv(os.path.join(b.WORK, city + ".blocks.csv.gz"), dtype={"geoid": str})
    blocks["university_adults"], fallback = adult_weights(blocks)
    mask, _ = b.build_water(cfg, boundary)
    ids, values, stats = spread.spread(blocks, set(cfg["counties"]), b.fetch, mask, *cfg["origin"], cols=("university_adults",))
    positions = np.searchsorted(cells, ids)
    hit = (positions < len(cells)) & (cells[np.minimum(positions, len(cells)-1)] == ids)
    if values["university_adults"][~hit].sum() > 0.01:
        raise ValueError("adult origins outside existing pack")
    adults = np.zeros(len(cells), dtype="<f4")
    adults[positions[hit]] = values["university_adults"][hit]
    buf = packio.replace_cell_arrays(header, buf, {"university_adults": adults, "university_enrollment": enrollment})
    metadata.update(adult_weight=float(adults.sum(dtype=np.float64)), fallback_blocks=fallback,
                    adult_origin="2020 block population x ACS 2023 tract age 18+ share; full county FIPS fallback, metro fallback for Connecticut")
    metadata["sources"].append("https://api.census.gov/data/2023/acs/acs5/groups/B01001.html")
    header["university"] = metadata
    packio.write(stem, header, buf)
    audit.update(spread=stats, adult_origin_input_total=float(blocks.university_adults.sum()))
    with open(os.path.join(b.WORK, city + ".universities.audit.json"), "w") as f:
        json.dump(audit, f, indent=2)
    print(json.dumps(header["university"], indent=2), flush=True)


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:2])
