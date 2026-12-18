"""Travel between a country's units for the zone merge rule: the commuting table where one is on disk, else a gravity
estimate on GHSL people (moved out of plan_zones.py, T-6927; plan_zones re-exports them)."""
import collections

import numpy as np

from country_rules import COMMUTE_FLOWS

# travel without commuting data (T-1140): GHSL people on GRAVITY_KM cells, people x people x the zone
# curve d^-0.8 exp(-d/30 km), pairs within GRAVITY_REACH_KM
GRAVITY_KM = 20.0
GRAVITY_REACH_KM = 200.0


def commute_flows(iso):
    """{home unit: {work unit: workers}} from COMMUTE_FLOWS, or None for a country without. The ACS
    table gives Connecticut by planning region, which matches no 2020 county."""
    path = COMMUTE_FLOWS.get(iso)
    if not path:
        return None
    import pandas as pd
    t = pd.read_excel(path, header=None, skiprows=8, dtype=str).iloc[:, [0, 1, 4, 5, 8]]
    t.columns = ["hs", "hc", "ws", "wc", "n"]
    t = t.dropna(subset=["hs", "hc", "ws", "wc"])
    out = collections.defaultdict(dict)
    for h, w, n in zip(t.hs.str.zfill(2) + t.hc.str.zfill(3), t.ws.str[-2:] + t.wc.str.zfill(3),
                       pd.to_numeric(t.n, errors="coerce").fillna(0)):
        out[h][w] = out[h].get(w, 0.0) + float(n)
    return out


def both_ways(flows, ids):
    """Home-to-work `flows` as travel between distinct units of `ids`, both directions summed."""
    ids = set(ids)
    out = collections.defaultdict(dict)
    for h, row in flows.items():
        if h not in ids:
            continue
        for w, n in row.items():
            if w != h and w in ids and n:
                out[h][w] = out[h].get(w, 0.0) + n
                out[w][h] = out[w].get(h, 0.0) + n
    return out


def gravity_flows(points):
    """Travel both ways between distinct keys of {key: (x, y, people)} (Mollweide m): people summed on
    GRAVITY_KM cells, people x people x d^-0.8 exp(-d/30 km) over cell pairs within GRAVITY_REACH_KM,
    d at least 2 km (T-1140)."""
    from scipy.spatial import cKDTree
    keys = [k for k, (_, _, p) in points.items() if len(p) and float(p.sum()) > 0]
    xs, ys, ps, us = [], [], [], []
    m = GRAVITY_KM * 1000.0
    for n, k in enumerate(keys):
        x, y, p = points[k]
        _, inv = np.unique(np.floor(x / m) * 1e7 + np.floor(y / m), return_inverse=True)
        s = np.bincount(inv, weights=p)
        xs.append(np.bincount(inv, weights=x * p) / s)
        ys.append(np.bincount(inv, weights=y * p) / s)
        ps.append(s)
        us.append(np.full(len(s), n, np.int64))
    out = collections.defaultdict(dict)
    if not keys:
        return out
    x, y, p, u = (np.concatenate(a) for a in (xs, ys, ps, us))
    t = cKDTree(np.c_[x, y])
    d = t.sparse_distance_matrix(t, GRAVITY_REACH_KM * 1000.0, output_type="coo_matrix")
    a, b, dist = d.row, d.col, d.data
    keep = u[a] != u[b]
    a, b, dist = a[keep], b[keep], np.maximum(dist[keep] / 1000.0, 2.0)
    w = p[a] * p[b] * dist ** -0.8 * np.exp(-dist / 30.0)
    pair, inv = np.unique(u[a] * len(keys) + u[b], return_inverse=True)
    for k, v in zip(pair, np.bincount(inv, weights=w)):
        out[keys[k // len(keys)]][keys[k % len(keys)]] = float(v)
    return out
