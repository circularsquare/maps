"""T-7495: whole small countries inside a neighbour's plan row ("guests": Monaco in Nice).

Invariant: a guest's land is in the row's outline, exactly its published people and jobs (guests.csv) lie on that land,
and the host's own cells get what they would get without it. Everything else (rates, commute reach, borders, money)
treats the land as the host's.

A row is a host when its `units` name a country of guests.csv. The table has one line per unit, `unit` being the name
in the outline file (the country's `unit_sources` entry, kind osm_units.AS_DRAWN); `jobs`, `source` and `url` stand once
per country, on its first line. A guest cell has its centre in a guest unit and outside the outline the host's country
module draws, so where the two sources overlap the host keeps its cell.
"""
import csv
import json
import os
from functools import cached_property, lru_cache

import numpy as np

TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "guests.csv")


@lru_cache(maxsize=None)
def table():
    """{ISO3: {country, people {unit name: n}, jobs, source, url}}."""
    out = {}
    with open(TABLE, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            c = out.setdefault(r["iso3"], {"country": r["country"], "people": {}, "jobs": float(r["jobs"] or 0),
                                           "source": r["source"], "url": r["url"]})
            c["people"][r["unit"]] = float(r["people"])
    return out


def of(row, sources):
    """The row's Guests, or None when it holds none."""
    isos = [iso for iso in row["units"] if iso in table()]
    return Guests(row, sources, isos) if isos else None


class Guests:
    def __init__(self, row, sources, isos):
        self.row, self.sources, self.isos = row, sources, isos
        self.module_outline = None  # callable -> the path of the outline the host's country module draws, if it does

    @cached_property
    def units(self):
        """[(ISO3, unit name, lon/lat geometry)], every unit of guests.csv."""
        import osm_units
        out = []
        for iso in self.isos:
            got = osm_units.plan_units({"id": self.row["id"], "units": {iso: self.row["units"][iso]}}, self.sources)
            if sorted(name for _, name, _, _ in got) != sorted(table()[iso]["people"]):
                raise SystemExit(f"{self.row['id']}: the row's {iso} units {sorted(u[1] for u in got)} are not guests.csv's")
            out += [(iso, name, g) for _, name, g, _ in got]
        return out

    @cached_property
    def module_land(self):
        """The land of the outline the host's module draws (lon/lat), or None."""
        if self.module_outline is None:
            return None
        import shapely
        from shapely.geometry import shape
        from geom import unite
        with open(self.module_outline(), encoding="utf-8") as f:
            land = unite([shapely.make_valid(shape(ft["geometry"])) for ft in json.load(f)["features"]])
        shapely.prepare(land)
        return land

    def unit_at(self, lat, lon):
        """Per point, the index into `units` of the guest unit it is in, -1 on the host's land."""
        import england
        import shapely
        at, _ = england.cell_units(lat, lon, [(name, g) for _, name, g in self.units])
        if self.module_land is not None:
            at[shapely.contains_xy(self.module_land, lon, lat)] = -1
        return at

    def place(self, sig, at, pop, jobs, blend):
        """Write the guests' published figures into pop and jobs (per cell of sig; `at` is its unit_at): people inside
        each unit by GHSL, jobs over the whole country by the jobs proxy of its own cells."""
        import england
        import tier0
        for iso in self.isos:
            t = table()[iso]
            here = np.flatnonzero([i >= 0 and self.units[i][0] == iso for i in at])
            if not len(here):
                raise SystemExit(f"{self.row['id']}: no cell in {t['country']}")
            own = tier0.cells_of(sig, here)
            units = [(name, g) for c, name, g in self.units if c == iso]
            pop[here] = own["pop"] = england.spread_totals(own["lat"], own["lon"], units, t["people"], own["pop_ghsl"])
            w = tier0.jobs_from(own, 1.0, blend)
            jobs[here] = t["jobs"] * w / w.sum()
            print(f"  {t['country']}: {len(here):,} cells, {pop[here].sum():,.0f} people and {jobs[here].sum():,.0f} jobs "
                  "as published (guests.csv)", flush=True)

    def header_sources(self):
        """The pack header's `sources` entries."""
        return [{"what": f"people and jobs of {t['country']}",
                 "name": f"{sum(t['people'].values()):,.0f} people, {t['jobs']:,.0f} jobs. {t['source']}", "url": t["url"]}
                for t in (table()[iso] for iso in self.isos)]
