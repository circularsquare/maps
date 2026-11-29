"""Scratch test: a pack's cached tier0 signals scaled by an admin_totals units file, nothing written."""
import sys, os
sys.path.insert(0, sys.argv[1]); sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, shapely, pyogrio
import tier0
pid, units_path = sys.argv[2], sys.argv[3]
z = np.load(os.path.join('C:/Users/anita/projects/maps/trainworld/data/work', f'{pid}.tier0_signals.npz'))
out = {k: z[k].copy() for k in z.files}
pts = shapely.points(out['lon'], out['lat'])
boundary = shapely.union_all(shapely.buffer(pts, 0.004, quad_segs=2))
g = pyogrio.read_dataframe(units_path, layer='units')
units = [(c, geom, p) for c, geom, p in zip(g['code'], g.geometry, g['pop']) if geom.intersects(boundary)]
before = out['pop'].copy()
tier0.scale_to_units(out, boundary, units)
print(f'{pid}: {before.sum():,.0f} -> {out["pop"].sum():,.0f}')
tree = shapely.STRtree(pts)
for c, geom, p in units:
    sel = tree.query(geom, predicate='contains')
    if p >= 100000 and len(sel):
        print(f'  {c} {p:>10,.0f} before {before[sel].sum():>10,.0f} after {out["pop"][sel].sum():>10,.0f}')
