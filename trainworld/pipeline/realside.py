"""Choose the running side from the network's settings or the spacing of opposing tracks."""
import math
from collections import Counter

from realconfig import entry

# how far apart two directions' own tracks lie: nearer is one shared or centerline track, farther another line
SIDE_M = (2.0, 25.0)
SIDE_STEP_M = 100.0
# the metro's side is the city's; a city without one goes by its trams, then its trains
SIDE_KINDS = (("metro",), ("tram", "light_rail"), ("commuter",))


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
    """Network majority and [left, right] line counts by stored kind, in network priority order."""
    from realnet import OSM_KIND
    rel = {e["id"]: e for e in osm["elements"] if e["type"] == "relation"}
    kind = {}
    for i, e in rel.items():
        if e["tags"].get("type") == "route_master":
            kind[f"m{i}"] = next((rel[m["ref"]]["tags"].get("route") for m in e["members"] if m["ref"] in rel), None)
        else:
            kind[f"r{i}"] = e["tags"].get("route")
    counts = {k: Counter() for group in SIDE_KINDS for k in group}
    for key, shapes in osm["shapes"].items():
        k = OSM_KIND.get(kind.get(key))
        if k in counts:
            counts[k][line_side(shapes)] += 1
    votes = {k: [c[1], c[-1]] for k, c in counts.items()}
    for group in SIDE_KINDS:
        left, right = totals(votes, group)
        if left or right:
            return (None if left == right else left > right), votes
    return None, votes


def totals(votes, group):
    return [sum(votes[k][i] for k in group) for i in (0, 1)]


def side(city, osm):
    """A stated boolean sets every kind. A mapping overrides only its named kinds."""
    measured, votes = running_side(osm)
    stated = entry(city).get("left")
    other = []
    if isinstance(stated, bool):
        left = stated
    else:
        overrides = stated or {}
        for kind in overrides:
            if kind not in votes:
                raise SystemExit(f"{city}: unknown line kind {kind!r} in realauto.json left")
        left = overrides.get("metro", measured)
        for group in SIDE_KINDS:
            n_left, n_right = totals(votes, group)
            count = n_left + n_right
            # A lone line or a narrow majority cannot overrule the network.
            choice = n_left > n_right if count >= 2 and 3 * max(n_left, n_right) >= 2 * count else left
            other.extend(k for k in group if overrides.get(k, choice) != left)
    return {"left": left, "measured": measured, "votes": votes, "other": other}
