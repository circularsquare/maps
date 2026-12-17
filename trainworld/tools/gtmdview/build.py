"""Rebuild the static 2019 visitor map from the shared raw files."""

import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "data/raw"


def outline(geometry):
    polygons = geometry["coordinates"]
    if geometry["type"] == "Polygon":
        polygons = [polygons]

    def point(lon, lat):
        x = 540 + lon * 3 * (1 - 0.28 * (lat / 90) ** 2)
        return f"{x:.1f},{(85 - lat) * 3.5:.1f}"

    return "".join("M" + " ".join(point(*p) for p in ring) + "Z"
                   for polygon in polygons for ring in polygon)


def country_tables():
    pops, iso2 = {}, {}
    population = Path("religiondots/data/geo/ne_10m_admin_0_countries.geojson")
    source = next(root / population for root in HERE.parents if (root / population).is_file())
    for feature in json.loads(source.read_text("utf8"))["features"]:
        props = feature["properties"]
        code = props["ISO_A3_EH"]
        # Dependencies can share the parent ISO code and overwrite its population.
        if props["ISO_A3"] == code or props["ADM0_A3"] == code:
            if props["POP_EST"] > 0:
                pops[code] = [props["POP_EST"], props["POP_YEAR"]]
            if len(props["ISO_A2_EH"]) == 2:
                iso2[code] = props["ISO_A2_EH"]
    return pops, iso2


def build():
    shapes, names, flows = {}, {}, {}
    pops, iso2 = country_tables()
    for feature in json.loads((RAW / "ne_110m_admin_0_countries.geojson").read_text("utf8"))["features"]:
        props = feature["properties"]
        code = props["ISO_A3_EH"]
        if code == "-99":
            code = props["ADM0_A3"]
        shapes[code] = outline(feature["geometry"])

    with (RAW / "gtmd2/GTMD2_trips.csv").open(encoding="utf8", newline="") as src:
        rows = csv.reader(src)
        header = next(rows)
        year, origin, dest, a, b, flow = map(header.index, (
            "year", "iso3code_i", "iso3code_j", "country_i", "country_j", "gtmd2_vflow_int"))
        for row in rows:
            if row[year] != "2019":
                continue
            i, j = row[origin], row[dest]
            names[i], names[j] = row[a], row[b]
            if i in pops and row[flow]:
                rate = float(row[flow]) * 2 / 365 / pops[i][0] * 1_000_000
                assert math.isfinite(rate) and rate >= 0
                flows.setdefault(i, {})[j] = float(f"{rate:.7g}")

    print(len(names), "units", sum(map(len, flows.values())), "rates")
    print("No outline:", sorted(names.keys() - shapes.keys()))
    print("No population:", sorted(names.keys() - pops.keys()))
    print("No unit:", sorted(shapes.keys() - names.keys()))
    print("Other years:", {k: v[1] for k, v in pops.items() if k in names and v[1] != 2019})
    print("No rates:", sorted(names.keys() - flows.keys() - {j for row in flows.values() for j in row}))
    for i, j in [("DEU", "AUT"), ("CAN", "USA"), ("GBR", "ESP"), ("JPN", "KOR"), ("SGP", "MYS"), ("HKG", "CHN")]:
        print(i, j, flows[i].get(j))
    target = HERE / "data.json"
    target.write_text(json.dumps(dict(names=names, shapes=shapes, pops=pops, flows=flows, iso2=iso2),
                                 separators=(",", ":")), encoding="utf8")
    print(target.stat().st_size, "bytes")


if __name__ == "__main__":
    build()
