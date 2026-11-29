"""T-2108: New Zealand's employee counts by SA2 for admin_totals "NZ" jobs, from Stats NZ's Business Demography
(February 2025, SA2 2023 geography; ArcGIS Online layer "Change in the number of employees by statistical area 2",
CC BY 4.0). `ec2025` is the employee count of the geographic units in the SA2 (people on a payroll at their
workplace's SA2; working owners with no payroll are not in it), `gc2025` their number. Stats NZ rounds both
(employees to 10 or 50). No key.

    python tools/country/nz_employees.py

Writes data/raw/admin_totals/NZ/nz_employees_2025.csv (code, name, ec, gc), codes as SA22023_V1_00 (the polygons').
"""
import csv
import os
import sys

TW = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(TW, "pipeline"))
import netget  # noqa: E402

DIR = os.path.join(TW, "data", "raw", "admin_totals", "NZ")
OUT = os.path.join(DIR, "nz_employees_2025.csv")
URL = ("https://services2.arcgis.com/vKb0s8tBIA3bdocZ/arcgis/rest/services/2025_employees_by_statistical_area_2_2/"
       "FeatureServer/0/query")


def main():
    rows, offset = [], 0
    while True:
        q = {"where": "1=1", "outFields": "SA22023_V1_00,SA22023_V1_00_NAME,ec2025,gc2025", "returnGeometry": "false",
             "orderByFields": "SA22023_V1_00", "resultOffset": offset, "resultRecordCount": 1000, "f": "json"}
        data = netget.request(URL, method="post", data=q, timeout=300).json()
        if "error" in data:
            raise SystemExit(f"{URL}: {data['error']}")
        feats = [f["attributes"] for f in data.get("features", [])]
        rows += feats
        if not feats or not data.get("exceededTransferLimit"):
            break
        offset += len(feats)
    codes = [r["SA22023_V1_00"] for r in rows]
    if len(set(codes)) != len(codes) or len(codes) < 2000:  # the layer leaves out SA2s with no digitised geometry
        raise SystemExit(f"{len(rows)} rows, {len(set(codes))} codes: expected one row a SA2 and about 2,300")
    os.makedirs(DIR, exist_ok=True)
    with open(OUT + ".part", "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["code", "name", "ec", "gc"])
        for r in rows:
            w.writerow([r["SA22023_V1_00"], r["SA22023_V1_00_NAME"], r["ec2025"] if r["ec2025"] is not None else "",
                        r["gc2025"] if r["gc2025"] is not None else ""])
    os.replace(OUT + ".part", OUT)
    ec = sum(r["ec2025"] or 0 for r in rows)
    print(f"{len(rows)} SA2s, {ec:,} employees, {sum(r['ec2025'] is None for r in rows)} with no count -> {OUT}")


if __name__ == "__main__":
    main()
