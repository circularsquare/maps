"""Prepare OCHA Lebanon Response Plan 2026 district estimates for admin_totals.

Run tools/country/lebanon_lrp.py [admin_totals directory] to stage and check both inputs.
"""
import sys
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline"))
import admin_totals


def main():
    if len(sys.argv) > 1:
        admin_totals.RAW = sys.argv[1]
    raw = Path(admin_totals.MAPS) / "religiondots/data/raw/lb"
    cfg = admin_totals.CONFIGS["LB"]
    polygons = Path(admin_totals.RAW) / cfg["polygons"]["file"]
    totals = Path(admin_totals.RAW) / cfg["totals"]["file"]
    polygons.parent.mkdir(parents=True, exist_ok=True)
    # The archive also contains emergency boundaries and other administrative levels.
    with ZipFile(raw / "lbn_admin_boundaries.geojson.zip") as archive:
        archive.extract(polygons.name, polygons.parent)

    lrp = pd.read_excel(raw / "05.-2026-lrp-population-package.xlsx", sheet_name="ALL POPULATION SUMMARY",
                        header=13, usecols=["District", "TOTAL POPULATION (2026)"])
    lrp.columns = ["name", "pop"]
    lrp = lrp.dropna(subset=["name"]).set_index("name", verify_integrity=True)
    national = lrp.loc["TOTAL", "pop"]
    lrp = lrp.drop("TOTAL")
    if lrp["pop"].sum() != national:
        raise SystemExit(f"District populations do not sum to the LRP total of {national:,}")
    districts = admin_totals.read_polygons(cfg)[["code", "name"]]
    rows = districts.merge(lrp, on="name", how="outer", validate="one_to_one")
    missing = rows[rows.isna().any(axis=1)]
    if len(rows) != 26 or not missing.empty:
        raise SystemExit(f"Expected 26 matched districts, got {len(rows)} rows. Incomplete rows:\n{missing}")
    rows.sort_values("code").to_csv(totals, index=False)
    admin_totals.main(["check", "LB"])


if __name__ == "__main__":
    main()
