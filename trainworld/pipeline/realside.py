"""Choose the running side from the network's settings or the spacing of opposing tracks."""
import math

from realconfig import entry

# how far apart two directions' own tracks lie: nearer is one shared or centerline track, farther another line
SIDE_M = (2.0, 25.0)
SIDE_STEP_M = 100.0
# the metro's side is the city's; a city without one goes by its trams, then its trains
SIDE_KINDS = (("metro",), ("tram", "light_rail"), ("commuter",))
# A metro's own tracks don't decide its side: in a tunnel nobody can trace the two apart.
OWN_KINDS = ("tram", "light_rail", "commuter")
# a line's own measure is clear from about 2 km of double track, counted both ways
OWN_SAMPLES, OWN_SHARE = 40, 0.9


def line_side(polys):
    """How many samples along a line have its trains keeping left and right: the opposite direction to the right of its
    travel, or to the left. `polys` are the line's relation shapes, each in its direction of travel."""
    import numpy as np
    if len(polys) < 2:
        return 0, 0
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
    left = right = 0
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
            if across > 0:
                right += 1
            else:
                left += 1
    return left, right


def running_side(osm):
    """Network majority, [left, right] line counts by stored kind, in network priority order, and each route's kind, name
    and own (left, right) samples."""
    from realnet import OSM_KIND, osm_line_name
    rel = {e["id"]: e for e in osm["elements"] if e["type"] == "relation"}
    kind, name = {}, {}
    for i, e in rel.items():
        said = [e["tags"]]
        if e["tags"].get("type") == "route_master":
            key = f"m{i}"
            said += [rel[m["ref"]]["tags"] for m in e["members"] if m["ref"] in rel]
            kind[key] = said[1].get("route") if said[1:] else None
        else:
            key = f"r{i}"
            kind[key] = e["tags"].get("route")
        ends = next(((t["from"], t["to"]) for t in said if t.get("from") and t.get("to")), ())
        name[key] = osm_line_name(said, ends) or "unnamed"
    votes = {k: [0, 0] for group in SIDE_KINDS for k in group}
    routes = {}
    for key, shapes in osm["shapes"].items():
        k = OSM_KIND.get(kind.get(key))
        if not k:
            continue
        n_left, n_right = line_side(shapes)
        routes[key] = k, name[key], n_left, n_right
        if k in votes and n_left != n_right:
            votes[k][n_left < n_right] += 1
    for group in SIDE_KINDS:
        left, right = totals(votes, group)
        if left or right:
            return (None if left == right else left > right), votes, routes
    return None, votes, routes


def totals(votes, group):
    return [sum(votes[k][i] for k in group) for i in (0, 1)]


def side(city, osm):
    """A stated boolean sets every kind. A mapping overrides only its named kinds. `other` names the kinds that run
    opposite to `left` and the routes that run opposite to their kind; `odd` is every route clearly drawn on the other
    side than its kind's, and whether it follows its tracks."""
    measured, votes, routes = running_side(osm)
    stated = entry(city).get("left")
    other = []
    if isinstance(stated, bool):
        left, overrides = stated, votes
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
    odd = []
    for key, (kind, name, n_left, n_right) in routes.items():
        most, count = max(n_left, n_right), n_left + n_right
        drawn = n_left > n_right
        if count < OWN_SAMPLES or most < OWN_SHARE * count or drawn == (left != (kind in other)):
            continue
        odd.append({"route": key, "name": name, "left": drawn, "samples": [most, count],
                    "follows": kind in OWN_KINDS and kind not in overrides})
    other.extend(o["route"] for o in odd if o["follows"])
    return {"left": left, "measured": measured, "votes": votes, "other": other, "odd": odd}
