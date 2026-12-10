"""Checks for a level of split units (parts), any country. Run it after every split build and
report what it flags before showing any one part (SPLITTING.md says why).

    python helper1m/scripts/split_check.py pakistan 4 2023
    python helper1m/scripts/split_check.py india 4 2011 --out parts_check.csv

Reads data/<country>/level<N>.gpkg (or boundaries/adm<N>.gpkg) with columns code, name,
parent; data/<country>/population.csv for the year; GHSL 2025 1 km. Units whose code ends
"-00" (carried whole) are skipped. Prints:
  pieces       parts in 2+ pieces of 1%+ of their area (and whether their parent is too)
  compactness  4 pi A / P^2 of each part's largest piece (circle 1, square 0.79)
  GHSL gap     each part's count against GHSL people on its land, GHSL scaled to the
               parent's total; parts off by both --gap people and 60%
  sizes        smallest and largest part, median
"""
import argparse
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "2")
import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from rasterio.features import geometry_mask  # noqa: E402
from rasterio.windows import from_bounds  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
GHSL = os.path.join(REPO, "trainworld", "data", "raw", "worldplan",
                    "GHS_POP_E2025_GLOBE_R2023A_54009_1000_V1_0.tif")
CRS = "ESRI:54009"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("country")
    ap.add_argument("level", type=int)
    ap.add_argument("year", type=int)
    ap.add_argument("--gpkg", help="the parts (default data/<country>/level<N>.gpkg)")
    ap.add_argument("--gap", type=float, default=100_000, help="flag parts off by this many")
    ap.add_argument("--out", help="write every part's row here (csv)")
    a = ap.parse_args()
    data = os.path.join(REPO, "helper1m", "data", a.country)
    path = a.gpkg or os.path.join(data, f"level{a.level}.gpkg")
    if not os.path.exists(path):
        path = os.path.join(data, "boundaries", f"adm{a.level}.gpkg")
    g = gpd.read_file(path).to_crs(CRS)
    g = g[(g.code.astype(str).str[-3:] != "-00") & g.geometry.notna()]
    pop = pd.read_csv(os.path.join(data, "population.csv"), dtype={"code": str})
    pop = pop[(pop.level == a.level) & (pop.year == a.year)].set_index("code")["pop"]
    parents = None
    for lv in (a.level - 1,):
        p = os.path.join(data, f"level{lv}.gpkg")
        p = p if os.path.exists(p) else os.path.join(data, "boundaries", f"adm{lv}.gpkg")
        if os.path.exists(p):
            parents = gpd.read_file(p).to_crs(CRS).set_index("code").geometry
    rows = []
    with rasterio.open(GHSL) as src:
        for parent, sub in g.groupby("parent"):
            x0, y0, x1, y1 = sub.total_bounds
            # whole cells: a fractional window reads rounded but its transform is not, which
            # shifts the mask against the data by up to a cell
            win = from_bounds(x0 - 1000, y0 - 1000, x1 + 1000, y1 + 1000, src.transform)
            win = win.round_offsets(op="floor").round_lengths(op="ceil")
            arr = src.read(1, window=win, boundless=True, fill_value=0).astype(float)
            arr[arr < 0] = 0
            t = src.window_transform(win)
            gh = {}
            for _, r in sub.iterrows():
                m = ~geometry_mask([r.geometry], arr.shape, t)
                gh[r.code] = arr[m].sum()
            count = {c: float(pop.get(str(c), np.nan)) for c in gh}
            tot = np.nansum(list(count.values())) / max(sum(gh.values()), 1)
            ppieces = (len(getattr(parents.get(parent), "geoms", [0]))
                       if parents is not None and parent in parents.index else 0)
            for _, r in sub.iterrows():
                ps = list(getattr(r.geometry, "geoms", [r.geometry]))
                ar = np.array([p.area for p in ps])
                big = ps[int(np.argmax(ar))]
                rows.append(dict(parent=parent, code=r.code, name=r["name"], count=count[r.code],
                                 ghsl=round(gh[r.code] * tot), pieces=int((ar > 0.01 * ar.sum()).sum()),
                                 parent_pieces=ppieces,
                                 compact=4 * np.pi * big.area / big.length ** 2))
    d = pd.DataFrame(rows)
    d["gap"] = d["count"] - d.ghsl
    d["ratio"] = (d["count"] / d.ghsl.clip(lower=1)).round(2)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    print(f"{path}: {len(d)} parts in {d.parent.nunique()} units, {a.year}")
    print(f"sizes: {d['count'].min():,.0f} to {d['count'].max():,.0f}, median {d['count'].median():,.0f}")
    pc = d[d.pieces > 1]
    print(f"\npieces: {len(pc)} parts in 2+ pieces, {int((pc.parent_pieces > 1).sum())} of them in a "
          "parent that is in pieces too")
    if len(pc):
        print(pc.sort_values("pieces", ascending=False).head(15)[
            ["code", "name", "pieces", "parent_pieces"]].to_string(index=False))
    print(f"\ncompactness: median {d.compact.median():.2f}, under 0.2: {(d.compact < 0.2).sum()}, "
          f"under 0.1: {(d.compact < 0.1).sum()}")
    mis = d.groupby("parent").apply(lambda x: x.gap.abs().sum() / 2 / x["count"].sum())
    print("\nGHSL gap: share of each unit's people on another part's land (by GHSL), worst:")
    print(mis.sort_values(ascending=False).head(10).round(2).to_string())
    bad = d[(d.gap.abs() > a.gap) & ((d.ratio > 1.6) | (d.ratio < 0.6))]
    print(f"\n{len(bad)} parts off by {a.gap:,.0f}+ people and 60%+:")
    if len(bad):
        print(bad.sort_values("gap")[["code", "name", "count", "ghsl", "ratio"]].to_string(index=False))
    if a.out:
        d.to_csv(a.out, index=False)
        print("wrote", a.out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
