# Ascentshed

Inverse watershed. Instead of water descending to basins, "flow" ascends to
peaks: every cell is labelled by the peak its steepest-ascent path ends at (its
prominence parent). Basins are then carved into **N territories of comparable
integrated heft** — the relief analog of an equal-population choropleth.

## Pipeline

| step | function | notes |
|------|----------|-------|
| 1. terrain | `terrain.synthetic` / `terrain.load_dem` | full topo+bathy; bathymetry **not** masked; returns cos-lat area weight |
| 2. ascent basins | `ascentshed.ascent_basins` | D8 steepest-ascent, vectorized successor + pointer-doubling roots |
| 3. divide tree | `ascentshed.build_tree` | union-find over **basin-graph** edges (RAG) in descending saddle order → key col, prominence, parent, adjacency, area-weighted stats. ~70× faster than the per-cell `merge_tree` and validated identical |
| 4. partition | `ascentshed.balanced_regions` | balanced multi-source growth on the basin adjacency graph |
| measure | `ascentshed.territory_volumes` | exact area-weighted heft per territory from the grid |

`merge_tree` (the original per-cell priority-flood) is kept only as a reference
oracle; `build_tree` is the one to use. On the full-res Alps tile (3.1 M cells)
the whole pipeline runs in ~3 s.

## Two metrics, kept distinct

- **prominence-volume** `Σ_basin (h − key_col)` — relative to each peak's own key
  col. Ranks which peaks matter (favors relief mass over thin spires / flat
  ground). Used for seed selection and pruning. Does **not** conserve or tile.
- **heft** `Σ_cells (h − base)` — relative to a common base (sea level / global
  min). Conserves and tiles, so it is equalizable. This is what the balanced
  partition targets.

## Key findings (why the obvious approaches fail)

1. **Greedy prune doesn't balance.** Absorbing the smallest peak first gives a
   near-identical map whether scored by prominence or volume, and surviving
   territories are wildly unequal (CV ≈ 1.8). It's an *ultras* map, not an
   equal-heft map.
2. **Cutting the rooted divide tree can't balance either.** The divide tree is
   star-like at big peaks — the global max can directly parent ~40% of all
   basins (357/858 in the fractal test). You cannot peel siblings off the root,
   so the root territory keeps all the base mass and dominates (CV ≈ 1.8). Edge-
   cutting a rooted tree is the wrong operation.
3. **Region-growing on the basin adjacency graph works.** Letting *sibling*
   basins merge (they're adjacent across a saddle, just not parent/child in the
   tree) and growing N seeds by always extending the lightest region yields
   equal-heft connected territories: **CV ≈ 0.13–0.3**, one territory per major
   massif. See `compare_synthetic.png`.

Seeds are chosen by prominence-weighted farthest-point sampling
(`seed_peaks`) so they sit on real peaks but spread out (pure prominence-ranked
seeds cluster and starve each other into slivers).

## Run

    python run_synthetic.py        # validation + compare_synthetic.png

Real DEM: swap `terrain.synthetic` for `terrain.load_dem(path)` (GeoTIFF,
topo+bathy). `load_dem` returns a `cos(lat)` cell-area weight for geographic
rasters — feed it into the heft as a per-cell area so balance is true area·height
mass, not pixel-count mass.

## Status / next

- [x] vectorized basins, divide tree (fast RAG-based `build_tree`), prominence + volume
- [x] balanced equal-heft partition (adjacency-graph region growing)
- [x] real DEM tile (Alps) sanity check — `run_dem.py` → `alps_regions.png`, CV ≈ 0.27–0.39
- [x] area-weight the heft (cos lat) end-to-end; bathymetry/sea base handling
- [ ] **first GEBCO run: big regional subset at full res** (showcases base-to-peak island scoring)
- [ ] optional boundary-rebalancing pass to kill the last slivers at high N
- [ ] cartographic render (coastlines, labels at seed peaks); smoother divides

## DEM data

`fetch_tiles.py <lon0 lat0 lon1 lat1 z out.tif>` grabs + merges AWS open
elevation tiles (no auth) for quick land tests. For topo+bathy use GEBCO_2024:
subset/export GeoTIFF at <https://download.gebco.net/>, drop it in
`../data/ascentshed/`, then `python run_dem.py <that.tif> 1 <N>`.

## Notes moved from agent memory (2026-11-30)

The working record from the June sessions, kept as written.

New project at `maps/ascentshed/` (started 2026-06-29). Inverse watershed: every
cell labelled by the peak its steepest-ascent path reaches; basins carved into N
territories of comparable integrated heft (relief analog of an equal-population
map). Built from a Claude-web brief + a first-stab `~/Downloads/ascentshed.py`.

Core files: `ascentshed.py` (pipeline + algorithms), `terrain.py` (synthetic +
`load_dem` GeoTIFF loader), `run_synthetic.py` (validation → compare_synthetic.png).
Run with **base Python 3.9 (C:\Python39)** — has rasterio 1.4.3, numpy 2.0, scipy,
mpl. The maps venv was repaired on 2026-10-08 and imports rasterio 1.4.3 and geopandas too.

**CORRECTED APPROACH (2026-06-29, user-driven):** equal-heft `balanced_regions`
was a WRONG TURN — it colours cells by mass-balancing, not by where they flow up,
so a "red" cell does not ascend to the red peak. Equal-heft and flow-faithful are
mutually exclusive (topography sets region sizes; forcing equal size abandons flow).
Also `simplify_basins`/`prune` remap each basin to its divide-TREE ancestor, which
is often spatially distant → basins stranded as isolated inland islands (NOT a
bathymetry/sea artifact — user proved it with inland islands far from any coast).

**The faithful method is `agglomerate(label, tree, N, score='volume')`:** raw ascent
basins → repeatedly merge the smallest-volume region into the neighbour across its
highest saddle (shallowest divide = the massif it's a shoulder of), tie-break to the
higher peak, on the basin ADJACENCY graph. Every merge is between touching regions
⇒ every region is a single connected blob (verified 30/30 on Japan, max pieces=1).
This is the user's own proposed algorithm and it is the inverse watershed, coarsened
by significance; sizes are unequal (honest). Sea is NOT special — don't mask it;
the whole tile (incl. seafloor) partitions. Runner: `run_territories.py`.
`balanced_regions`/`seed_*`/`heft`/sea-masking are deprecated leftovers.

**Render (`run_territories.py`, args: tif ds N [names0/1]):** region = HUE (random,
reroll if within 4% of a bordering region), elevation = LIGHTNESS via a fixed
piecewise-linear curve (`_ELEV_XP/_FP`, user-tuned: −12000→0 … 0→0.4 … 8000→1.0),
saturation 0.6; HSV→RGB. Thin black coastline contour (z>base); small ^ marker +
text label (60 biggest NAMED regions) at each region's summit. `load_dem` decimates
on read (out_shape) so continent tiles fit memory. CJK font registered from
asia1m/chinese.msyh.ttf so Japanese/Korean/Russian peak names render.

**Peak naming (`peaknames.py`):** OSM `natural=peak`+name via Overpass (mirrors +
429 retry/backoff, 5° chunks, cached to `<stem>_peaks.json`); each peak dropped on
its region; region named after highest peak. Writes `<stem>_names.csv`. Continent
scale = hundreds of chunks/slow → pass names=0 to skip (used for europe).

Done so far: japan (ds2,N500,named), europe (ds4,N1500, lon −25..42 lat 34..72,
no names — Alps/Pyrenees/Caucasus/Norway light up beautifully). Regions carved in
data/ascentshed/gebco/. Possible next: full-res, more regions, name a sub-region,
tune water darkness.

**GEBCO workflow (done):** user downloaded global GEBCO_2026 GeoTIFF (~4GB zip →
8 tiles of 90°×90° at 15 arc-sec, ~7.5GB) to ~/Downloads, extracted to
`data/ascentshed/gebco_global/`, `gdalbuildvrt` (anaconda) → one seamless
86400×43200 VRT, then `split_gebco.py` windows out regional GeoTIFFs to
`data/ascentshed/gebco/`. Run: `python -u run_dem.py <region.tif> <downsample> <N> <min_prom_m>`.
gdalbuildvrt is at C:\Users\anita\anaconda3\Library\bin (base py3.9 has no osgeo CLI).

**Real-DEM gotchas (all fixed):** (1) heft must be CLIPPED land mass Σarea·max(z-sea,0),
not raw Σz — raw goes negative over ocean. (2) Partition LAND basins only; sea is
background, masked by elevation z<=base in the render (NOT by label, since a land
basin includes submarine flank cells that must not be coloured). (3) Real DEM yields
~1 basin/pixel-bump (160k for Japan @6M cells) → `simplify_basins(min_prom)` collapses
low-prominence noise first (also needed or balanced_regions is unusably slow). (4)
Seeds on tiny islands can't grow → slivers; fixed by component-proportional seeding +
a post-growth merge of sub-(min_frac·target) territories (drops realised N a bit).
Japan @ds2,N30,min_prom80 → CV 0.54, N=23; central Honshu massif is one big basin
(caps CV). Output: japan_regions.png. Pipeline now O(basins), full-res regional feasible.

Next: boundary smoothing (lacy at basin granularity), full-res runs, more regions,
global-consistent stitch. See reference_asia1m_coastline for repo DEM/raster
conventions and project_maps_untracked for gitignore of large intermediates.
