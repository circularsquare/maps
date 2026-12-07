"""People detour on the ground, for world_plan's mountain gate on zone joins (T-4687, docs/zones.md 2).

A set of people's detour is the people-weighted mean, over CELL_KM cells of their people, of the
ground km from their people centre to the cell over the flat km (1.0 on flat land). Ground km
count each lattice cell (market_drives' 1/60 degree lattice) at market_drives' slope penalty: its
speed on flat ground over its speed on its own slope, so 1 on a highway cell (tunnels and passes
count flat), and 1 on water, as the straight line does.
"""
import math

import numpy as np

import market_drives as md

CELL_KM = 20.0  # people binned at this size before the search
MARGIN_KM = 100.0  # the lattice window's reach beyond the people
MAX_CELLS = 2_000_000  # a bigger window is averaged in blocks of k x k cells
CAP = 8.0  # one cell's ratio counts at most this


def _factor(r0, r1, c0, c1):
    G = md._layers(md.TW / "data" / "built" / "market_drives")
    hw, pri, tot = G["grip"]
    rr = (np.arange(r0, r1) // 5)[:, None]
    cc = (np.arange(c0, c1) // 5 % 4320)[None, :]
    hw, pri, tot = hw[rr, cc], pri[rr, cc], tot[rr, cc]
    sl = np.asarray(G["slope"][r0:r1, c0:c1], np.float32) / 4
    f = md.speeds(hw, pri, tot, np.zeros_like(sl)) / md.speeds(hw, pri, tot, sl)
    return np.where(np.asarray(G["water"][r0:r1, c0:c1], bool), 1.0, f).astype(np.float64)


def people_detour(x, y, p, inv):
    """The detour of people at Mollweide (x, y) with weights p; `inv` Mollweide to lon/lat. None
    with no people, or across the antimeridian."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    s = float(p.sum())
    if s <= 0:
        return None
    m = CELL_KM * 1000.0
    _, k_ = np.unique(np.floor(x / m) * 1e7 + np.floor(y / m), return_inverse=True)
    ps = np.bincount(k_, weights=p)
    xs, ys = np.bincount(k_, weights=x * p) / ps, np.bincount(k_, weights=y * p) / ps
    lon, lat = (np.asarray(v, float) for v in inv.transform(np.r_[float((x * p).sum()) / s, xs], np.r_[float((y * p).sum()) / s, ys]))
    if lon.max() - lon.min() > 180:
        return None
    dlat = MARGIN_KM / md.KY
    dlon = MARGIN_KM / (md.KX * math.cos(math.radians(min(float(np.abs(lat).max()), 80.0))))
    s_, n_ = max(lat.min() - dlat, -90), min(lat.max() + dlat, 90)
    w, e = max(lon.min() - dlon, -180), min(lon.max() + dlon, 180)
    r0, r1 = int(math.floor((s_ + 90) * md.PER)), int(math.ceil((n_ + 90) * md.PER))
    c0, c1 = int(math.floor((w + 180) * md.PER)), int(math.ceil((e + 180) * md.PER))
    k = max(1, math.ceil(math.sqrt((r1 - r0) * (c1 - c0) / MAX_CELLS)))
    r1, c1 = r0 + math.ceil((r1 - r0) / k) * k, c0 + math.ceil((c1 - c0) / k) * k
    r1, c1 = min(r1, md.H), min(c1, md.W)
    ch, cw = (r1 - r0) // k, (c1 - c0) // k
    f = _factor(r0, r0 + ch * k, c0, c0 + cw * k).reshape(ch, k, cw, k).mean(axis=(1, 3))
    step = k / md.PER  # degrees a lattice step
    la = r0 / md.PER - 90 + (np.arange(ch) + 0.5) * step
    kx, ky = md.KX * np.cos(np.radians(la)) * step, md.KY * step
    idx = np.arange(ch * cw, dtype=np.int64).reshape(ch, cw)
    ff = f.ravel()
    I, J, Wt = [], [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = idx[0:ch - dr, max(0, -dc):cw - max(0, dc)].ravel()
        b = idx[dr:ch, max(0, dc):cw - max(0, -dc)].ravel()
        ra = np.arange(ch - dr)
        km = np.repeat(np.hypot(dc * (kx[ra] + kx[ra + dr]) / 2, dr * ky), cw - abs(dc))
        I.append(a); J.append(b); Wt.append(km * (ff[a] + ff[b]) / 2)
    I, J, Wt = np.concatenate(I), np.concatenate(J), np.concatenate(Wt)
    g = coo_matrix((np.r_[Wt, Wt], (np.r_[I, J], np.r_[J, I])), shape=(ch * cw, ch * cw)).tocsr()
    r = np.clip(((lat + 90) * md.PER - r0) // k, 0, ch - 1).astype(np.int64)
    c = np.clip(((lon + 180) * md.PER - c0) // k, 0, cw - 1).astype(np.int64)
    nodes = r * cw + c
    cost = dijkstra(g, directed=True, indices=int(nodes[0]))[nodes[1:]]
    dx = np.abs(c[1:] - c[0]) * md.KX * np.cos(np.radians((lat[1:] + lat[0]) / 2)) * step
    dy = np.abs(r[1:] - r[0]) * ky
    flat = np.maximum(dx, dy) + (math.sqrt(2) - 1) * np.minimum(dx, dy)
    ratio = np.where(nodes[1:] == nodes[0], 1.0, np.minimum(cost / np.maximum(flat, 1e-9), CAP))
    return float((ratio * ps).sum() / ps.sum())
