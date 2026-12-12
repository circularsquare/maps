"""T-1933: a US airport's jobs on its terminals, in build_city.py between the job adjustments and the block spread.

LODES puts an airport's jobs on a few big census blocks (JFK: two, 18,000 jobs), and the spread (spread.py)
shares a block over its land by pixel, so the runways and aprons carry the jobs as a field of equal cells. The
people work in the terminals, so the blocks holding an airport's point or any of its terminals give their jobs
to the airport's terminal cells instead, weighted by footprint as its ground trips are (enrich_airports.main,
`airport_trips`): one cluster, where the trips go. Only the job columns move; the block's people stay on its land.

Only airports with a passenger count are served (the others have no `airport_trips`), and at most the airport's
staff (`enrich_airports.staff_of`: 800 a million passengers both ways) leave a block, so a block that also
holds a business park keeps the rest. A block holding two airports goes to the first.

A moved share becomes a block-table row of its own with no polygon, sitting on the terminal: the spread puts a
block without polygon on the cell of its point, and every step after it (regions, commute_by_county, totals) sees
an ordinary row.
"""
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Point

JOB_COLS = ("jobs", "work_c", "errand_jobs", "leisure_jobs")


def move_to_terminals(df, polygons, city, boundary):
    """df: the block table (geoid, lat, lon, pop, ...); polygons: {geoid: lon/lat polygon}.
    Returns (df with the airports' jobs on their terminals, one dict per airport served)."""
    import enrich_airports as ea
    aps = ea.airports_in(boundary, city)
    if not aps or not polygons:
        return df, []
    faa = ea.enplanements()
    found = ea.terminals(city, boundary, aps)
    geoids = list(polygons)
    tree = shapely.STRtree([polygons[g] for g in geoids])
    df = df.astype({c: np.float64 for c in JOB_COLS})
    row = {g: i for i, g in enumerate(df["geoid"])}
    taken, rows, report = set(), [], []
    for ap in aps:
        boardings, _ = ea.boardings_of(ap, faa)
        if not boardings:
            continue
        sites = ea.sites_of(found, ap)
        m2 = sum(s[2] for s in sites)
        points = [Point(ap["lon"], ap["lat"])] + [Point(s[1], s[0]) for s in sites]
        hit = {geoids[k] for p in points for k in tree.query(p, predicate="within")}
        blocks = sorted(g for g in hit if g in row and g not in taken)
        have = sum(df["jobs"].iat[row[g]] for g in blocks)
        share = min(1.0, ea.staff_of(ap, boardings)[0] / have) if have > 0 else 0.0
        if share * have < 1.0:
            continue
        for g in blocks:
            taken.add(g)
            i = row[g]
            for k, (lat, lon, area, *_rest) in enumerate(sites):
                new = df.iloc[i].copy()
                for c in df.select_dtypes("number").columns:
                    new[c] = df[c].iat[i] * share * area / m2 if c in JOB_COLS else 0.0
                new["geoid"], new["lat"], new["lon"] = f"{g}~{ap['ident']}{k}", lat, lon
                rows.append(new)
            for c in JOB_COLS:
                df.iat[i, df.columns.get_loc(c)] *= 1.0 - share
        report.append(dict(ident=ap["ident"], name=ap["name"], blocks=len(blocks), jobs=have * share,
                           of=have, terminals=len(sites)))
        print(f"  {ap['ident']} {ap['name']}: {have * share:,.0f} of {have:,.0f} jobs in {len(blocks)} block(s) "
              f"moved onto {len(sites)} terminal site(s)", flush=True)
    if rows:
        df = pd.concat([df, pd.DataFrame(rows).infer_objects()], ignore_index=True)
    return df, report
