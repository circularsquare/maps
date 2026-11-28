
"""GHS-POP people per residential m3 by geoBoundaries ADM2 unit; flags a unit whose rate steps STEP x from its
neighbours' (people-weighted median of the units touching it). GHS-POP's rate is one figure inside each of its
own census units, so a step that large is its inputs' totals on the wrong polygons (T-4647)."""
import sys, os, json, math
sys.path.insert(0, sys.argv[1])
import numpy as np, shapely
from shapely.geometry import shape
import tier0
from affine import Affine
from rasterio import features
D, iso, out_dir = sys.argv[2], sys.argv[3], sys.argv[4]
STEP, MIN_POP = 3.0, 50_000
path = os.path.join(D, 'raw', 'worldplan', 'geoboundaries', f'{iso}_ADM2.geojson')
if not os.path.exists(path):
    print(iso, 'no ADM2 file'); sys.exit()
fs = json.load(open(path, encoding='utf-8'))['features']
names = [f['properties'].get('shapeName') or '' for f in fs]
geoms = [shapely.make_valid(shape(f['geometry'])) for f in fs]
cache = os.path.join(out_dir, f'steps_{iso}.npz')
if os.path.exists(cache):
    z = np.load(cache); P, V = z['P'], z['V']
else:
    fwd, _ = tier0._moll()
    moll = [shapely.transform(g, lambda xy: np.column_stack(fwd.transform(xy[:, 0], xy[:, 1]))) for g in geoms]
    tree = shapely.STRtree(moll)
    xmin, ymin, xmax, ymax = shapely.total_bounds(np.array(moll, dtype=object))
    PIX, X0M, Y0M, block = tier0.PIX_M, tier0.MOLL_X0, tier0.MOLL_Y0, 5000
    c0, c1 = math.floor((xmin - X0M) / PIX), math.ceil((xmax - X0M) / PIX)
    r0, r1 = math.floor((Y0M - ymax) / PIX), math.ceil((Y0M - ymin) / PIX)
    P, V = np.zeros(len(fs)), np.zeros(len(fs))
    for ca in range(c0 - c0 % block, c1, block):
        for ra in range(r0 - r0 % block, r1, block):
            cs, ce, rs, re_ = max(ca, c0), min(ca + block, c1), max(ra, r0), min(ra + block, r1)
            bx, by = X0M + cs * PIX, Y0M - rs * PIX
            hit = tree.query(shapely.box(bx, Y0M - re_ * PIX, X0M + ce * PIX, by))
            if not len(hit): continue
            pop = tier0.moll_window('pop', bx, by, ce - cs, re_ - rs, 2020, np.float32)
            if not pop.any(): continue
            tv = tier0.moll_window('tot_v', bx, by, ce - cs, re_ - rs, 2020, np.float32)
            tv -= tier0.moll_window('nres_v', bx, by, ce - cs, re_ - rs, 2020, np.float32)
            np.maximum(tv, 0, out=tv)
            tf = Affine(PIX, 0, bx, 0, -PIX, by)
            lab = features.rasterize(((moll[i], int(i) + 1) for i in hit), out_shape=pop.shape, transform=tf, fill=0, dtype='int32').ravel()
            P += np.bincount(lab, weights=pop.ravel().astype(np.float64), minlength=len(fs) + 1)[1:]
            V += np.bincount(lab, weights=tv.ravel().astype(np.float64), minlength=len(fs) + 1)[1:]
    np.savez(cache, P=P, V=V)
rate = np.where(V > 0, P / np.maximum(V, 1), np.nan)
tree = shapely.STRtree(geoms)
flags = []
for i, g in enumerate(geoms):
    if P[i] < MIN_POP or not np.isfinite(rate[i]): continue
    nb = [j for j in tree.query(g.buffer(0.01), predicate='intersects') if j != i and np.isfinite(rate[j]) and P[j] > 1000]
    if not nb: continue
    o = sorted(nb, key=lambda j: rate[j]); w = np.cumsum([P[j] for j in o])
    med = rate[o[int(np.searchsorted(w, w[-1] / 2))]]
    s = rate[i] / med
    if s > STEP or s < 1 / STEP:
        flags.append((s, names[i], P[i]))
flags.sort(key=lambda x: -x[2])
moved = sum(p for s, n, p in flags)
print(f"{iso}: {len(fs)} units, GHSL {P.sum()/1e6:.1f}M; {len(flags)} units of {MIN_POP:,}+ stepping {STEP:g}x from their neighbours, {moved/1e6:.2f}M people ({moved/P.sum():.0%})")
for s, n, p in flags[:12]:
    print(f"    {n[:28]:28s} {p:10,.0f}  {s:6.2f}x")
