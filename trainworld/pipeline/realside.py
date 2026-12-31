"""Choose the running side from the network's settings or the spacing of opposing tracks."""
import math
from collections import Counter

from realconfig import entry

# how far apart two directions' own tracks lie: nearer is one shared or centerline track, farther another line
SIDE_M = (2.0, 25.0)
SIDE_STEP_M = 100.0
# the metro's side is the city's; a city without one goes by its trams, then its trains
SIDE_KINDS = (("subway",), ("light_rail", "tram"), ("train",))


def line_side(polys):
    """1 when a line's opposite direction runs to the right of its travel (trains keep left), -1 to the left, 0 no
    answer. `polys` are the line's relation shapes, each in its direction of travel."""
    import numpy as np
    if len(polys) < 2:
        return 0
    k = math.cos(math.radians(polys[0][0][1]))
    P = [np.array(q, float) * (k * 111195.0, 111195.0) for q in polys]
    a = np.concatenate([p[:-1] for p in P])
    d = np.concatenate([np.diff(p, axis=0) for p in P])
    shape = np.concatenate([np.full(len(p) - 1, i) for i, p in enumerate(P)])
    L = np.hypot(*d.T)
    a, d, shape, L = a[L > 0.01], d[L > 0.01], shape[L > 0.01], L[L > 0.01]
    u = d / L[:, None]
    start = np.cumsum(L) - L
    at = np.arange(SIDE_STEP_M / 2, L.sum(), SIDE_STEP_M)
    on = np.searchsorted(start, at, side="right") - 1
    vote = 0
    for i, s in zip(on, a[on] + u[on] * (at - start[on])[:, None]):
        other = np.flatnonzero((shape != shape[i]) & (u @ u[i] < -0.9))
        if not len(other):
            continue
        f = np.clip(((s - a[other]) * d[other]).sum(1) / L[other] ** 2, 0, 1)
        off = a[other] + d[other] * f[:, None] - s
        dist = np.hypot(*off.T)
        j = np.argmin(dist)
        across = u[i][0] * off[j][1] - u[i][1] * off[j][0]  # sideways only: past the other shape's end it lies straight behind
        if dist[j] <= SIDE_M[1] and abs(across) >= SIDE_M[0]:
            vote += -1 if across > 0 else 1
    return (vote > 0) - (vote < 0)


def running_side(osm):
    """(whether the city's trains keep left, or None with no majority; [lines measuring left, right]), from an
    extract's relations and `shapes`."""
    rel = {e["id"]: e for e in osm["elements"] if e["type"] == "relation"}
    kind = {}
    for i, e in rel.items():
        if e["tags"].get("type") == "route_master":
            kind[f"m{i}"] = next((rel[m["ref"]]["tags"].get("route") for m in e["members"] if m["ref"] in rel), None)
        else:
            kind[f"r{i}"] = e["tags"].get("route")
    for kinds in SIDE_KINDS:
        sides = Counter(line_side(q) for key, q in osm["shapes"].items() if kind.get(key) in kinds)
        if sides[1] or sides[-1]:
            return (None if sides[1] == sides[-1] else sides[1] > sides[-1]), [sides[1], sides[-1]]
    return None, [0, 0]


def side(city, osm):
    """The side the city is built on: `left` in its realauto.json entry, else the measured one (None: unknown)."""
    measured, votes = running_side(osm)
    stated = entry(city).get("left")
    return {"left": measured if stated is None else stated, "measured": measured, "votes": votes}
