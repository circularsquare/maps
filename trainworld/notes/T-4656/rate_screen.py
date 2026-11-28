"""Pixel-rate screen (T-4656): GHS-POP people per residential m3 summed to 1 km blocks inside each metro's bbox.
GHS-POP spreads each input census unit's total over residential volume, so its rate is one figure per input unit;
a block of the metro at several times the metro's people-weighted median rate is an input unit holding too many
people for its housing (or its neighbour too few)."""
import sys, os, json, math
sys.path.insert(0, sys.argv[1])
import numpy as np
import tier0
SP = sys.argv[2]
ids = sys.argv[3].split(',') if len(sys.argv) > 3 and sys.argv[3] != 'all' else None
min_people = float(sys.argv[4]) if len(sys.argv) > 4 else 1e6
metros = json.load(open(os.path.join(SP, 'metros.json'), encoding='utf-8'))
fwd, inv = tier0._moll()
out_path = os.path.join(SP, 'rate_screen.jsonl')
done = set()
if os.path.exists(out_path):
    for l in open(out_path, encoding='utf-8'):
        done.add(json.loads(l)['id'])
B = 10  # 1 km blocks
def run(r):
    lon0, lat0, lon1, lat1 = r['bbox']
    xs, ys = fwd.transform([lon0, lon1, lon0, lon1], [lat0, lat0, lat1, lat1])
    X0 = tier0.MOLL_X0 + math.floor((min(xs) - tier0.MOLL_X0) / 1000) * 1000
    Y0 = tier0.MOLL_Y0 - math.floor((tier0.MOLL_Y0 - max(ys)) / 1000) * 1000
    Wd = math.ceil((max(xs) - X0) / 1000) * B
    H = math.ceil((Y0 - min(ys)) / 1000) * B
    pop = tier0.moll_window('pop', X0, Y0, Wd, H, 2020, np.float32)
    tv = tier0.moll_window('tot_v', X0, Y0, Wd, H, 2020, np.float32)
    tv -= tier0.moll_window('nres_v', X0, Y0, Wd, H, 2020, np.float32)
    np.maximum(tv, 0, out=tv)
    hb, wb = H // B, Wd // B
    P = pop.reshape(hb, B, wb, B).sum((1, 3), dtype=np.float64)
    V = tv.reshape(hb, B, wb, B).sum((1, 3), dtype=np.float64)
    ok = (V > 20000) & (P > 50)
    rate = np.where(ok, P / np.maximum(V, 1), np.nan)
    tot = P.sum()
    pv = P[ok]; rv = rate[ok]
    o = np.argsort(rv); w = np.cumsum(pv[o])
    med = rv[o[int(np.searchsorted(w, w[-1] / 2))]]
    res = {'id': r['id'], 'name': r['name'], 'c': r['c'], 'people': r['people'], 'ghsl': round(tot), 'med': round(med * 1000, 3)}
    for k in (2, 3, 5):
        hi = ok & (rate > k * med); lo = ok & (rate < med / k)
        res[f'over{k}'] = round(P[hi].sum() / tot, 3)
        res[f'under{k}'] = round(P[lo].sum() / tot, 3)
    # biggest over-3x and under-3x clusters' people and where (people-weighted centre)
    from scipy import ndimage
    for tag, mask in (('hi', ok & (rate > 3 * med)), ('lo', ok & (rate < med / 3))):
        lab, n = ndimage.label(mask)
        if n:
            s = ndimage.sum(P, lab, index=np.arange(1, n + 1))
            j = int(np.argmax(s)) + 1
            rr, cc = np.nonzero(lab == j)
            wts = P[rr, cc]
            cx = X0 + (np.average(cc, weights=wts) + 0.5) * 1000; cy = Y0 - (np.average(rr, weights=wts) + 0.5) * 1000
            lo_, la_ = inv.transform(cx, cy)
            res[tag] = [round(float(s[j - 1])), round(float(lo_), 3), round(float(la_), 3), round(float(np.nanmedian(rate[lab == j]) / med), 2)]
    # rate levels: log2 bins of the block rate over the median, people per bin
    lv = np.round(np.log2(rv / med) * 2) / 2
    res['levels'] = {str(k): round(float(pv[lv == k].sum() / tot), 3) for k in np.unique(lv) if pv[lv == k].sum() / tot >= 0.01}
    return res
with open(out_path, 'a', encoding='utf-8') as f:
    for r in metros:
        if r['id'] in done or not r.get('bbox'):
            continue
        if ids is not None and r['id'] not in ids:
            continue
        if ids is None and (r['people'] or 0) < min_people:
            continue
        try:
            res = run(r)
        except Exception as e:
            res = {'id': r['id'], 'err': repr(e)[:200]}
        f.write(json.dumps(res, ensure_ascii=False) + '\n'); f.flush()
        print(json.dumps(res, ensure_ascii=False), flush=True)
