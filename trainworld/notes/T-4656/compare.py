"""Pack people (tier0_signals 'pop', res-9 cell centres) against a published figure per unit, for units the pack's
cells cover (T-4656). args: pack-ids(comma) polygons.gpkg layer code name pop [min_pop] [scale]
scale multiplies the published figure (e.g. growth to the pack's year) and is printed."""
import sys, os, json
import numpy as np, pyogrio, shapely
sys.stdout.reconfigure(encoding='utf-8')
WORK = 'C:/Users/anita/projects/maps/trainworld/data/work'
ids, path, layer, code, name, popf = sys.argv[1:7]
min_pop = float(sys.argv[7]) if len(sys.argv) > 7 else 50000
scale = float(sys.argv[8]) if len(sys.argv) > 8 else 1.0
gdf = pyogrio.read_dataframe(path, layer=None if layer == '-' else layer)
if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
    gdf = gdf.to_crs(4326)
geoms = np.array([shapely.make_valid(g) for g in gdf.geometry], dtype=object)
tree = shapely.STRtree(geoms)
from pyproj import Geod
geod = Geod(ellps='WGS84')
rows = []
for pid in ids.split(','):
    z = np.load(os.path.join(WORK, f'{pid}.tier0_signals.npz'))
    pts = shapely.points(z['lon'], z['lat'])
    pi, gi = tree.query(pts, predicate='within')
    pp = np.bincount(gi, weights=z['pop'][pi], minlength=len(geoms))
    pg = np.bincount(gi, weights=z['pop_ghs'][pi] if 'pop_ghs' in z.files else z['pop'][pi], minlength=len(geoms))
    nc = np.bincount(gi, minlength=len(geoms))
    for j in np.flatnonzero(nc):
        km2 = abs(geod.geometry_area_perimeter(geoms[j])[0]) / 1e6
        cov = nc[j] * 0.105 / max(km2, 1e-6)
        census = float(gdf[popf].iloc[j]) * scale if gdf[popf].iloc[j] == gdf[popf].iloc[j] else float('nan')
        rows.append((pid, str(gdf[code].iloc[j]), str(gdf[name].iloc[j]), census, pp[j], pg[j], km2, cov))
tot_c = sum(r[3] for r in rows if r[7] >= 0.7 and r[3] == r[3]); tot_p = sum(r[4] for r in rows if r[7] >= 0.7 and r[3] == r[3])
print(f'covered units: published {tot_c:,.0f}, pack {tot_p:,.0f}, ratio {tot_p / max(tot_c, 1):.2f} (scale {scale})')
big = [r for r in rows if r[7] >= 0.7 and r[3] == r[3] and max(r[3], r[4]) >= min_pop]
k0 = tot_p / max(tot_c, 1)
big.sort(key=lambda r: -abs(np.log(max(r[4], 1) / max(r[3], 1) / k0)))
for r in big[:int(os.environ.get('TOP', 25))]:
    print(f'{r[0]} {r[1]:>12s} {r[2][:30]:30s} pub {r[3]:>10,.0f} pack {r[4]:>10,.0f} x{r[4] / max(r[3], 1):5.2f} rel {r[4] / max(r[3], 1) / k0:5.2f} ghs x{r[5] / max(r[3], 1):5.2f} {r[6]:7.1f} km2')
json.dump([list(map(lambda x: x if not isinstance(x, (np.floating,)) else float(x), r)) for r in rows], open(os.environ.get('OUT', os.devnull), 'w'), default=float)
