"""Identify and order the stops along each OSM route."""
import math
import re
from collections import Counter, defaultdict

from realconfig import KINDS, PLACE_M, metres
from reallabels import fold, label_of, unplatformed

NOT_TRACK = re.compile(r"^platform|inactive|depot|yard|siding", re.I)


def track_ways(ms, ways):
    """A relation's ways that are its track. An unusual role (Xi'an's "route") counts when the way is in the rail
    tables."""
    return [r for ty, r, role in ms
            if ty == "w" and (role in ("", "forward", "backward") or (r in ways and not NOT_TRACK.search(role)))]


RAIL_STOP = ("stop", "station", "halt", "tram_stop")
INACTIVE = ("disused", "proposed", "construction", "abandoned")


def active(tg):
    return not any(tg.get(f"{x}:railway") or tg.get(x) for x in INACTIVE) and tg.get("railway") not in INACTIVE \
        and not UNOPENED.search(tg.get("name", "") + " " + tg.get("name:en", ""))


def modes(tg):
    """The kinds of train a stop node says it is for."""
    m = {x for x in KINDS if tg.get(x) == "yes"}
    if tg.get("station") in KINDS:
        m.add(tg["station"])
    if tg.get("railway") == "tram_stop":
        m.add("tram")
    return m


def same_kind(tg, route):
    """A rail stop node that a route of kind `route` can call at; untagged ones are taken for anything but trams."""
    if tg.get("railway") not in RAIL_STOP:
        return False
    m = modes(tg)
    if not m:
        return route != "tram"
    return route in m or (route in ("tram", "light_rail") and bool(m & {"tram", "light_rail"}))


def read_roles(rels, stops):
    """`rels` with each route's stops under one role, so that every later reader sees the same list: every station
    listed, once, whatever role OSM gave it. A route with under two stops by role comes in only when it has 3 or
    more stations, one that no other route serves, and no name of a stop-skipping service."""
    rail = defaultdict(list)  # folded name -> [(tags, (lon, lat))] of the rail stations
    for tg, lon, lat in stops.values():
        if tg.get("name") and tg.get("railway") in RAIL_STOP and active(tg):
            rail[fold(unplatformed(tg["name"]))].append((tg, (lon, lat)))
    routes = {rid: v for rid, v in rels.items() if v[0].get("type") == "route" and v[0].get("route") in KINDS}
    served = defaultdict(set)  # folded name -> routes listing it
    spots = defaultdict(list)  # (kind, lon, lat to 0.01 degree) -> [((lon, lat), route)]
    for rid, (t, ms) in routes.items():
        for ty, q, role in ms:
            if ty == "n" and role.startswith(("stop", "platform")) and q in stops:
                tg, lon, lat = stops[q]
                served[fold(unplatformed(tg.get("name", "")))].add(rid)
                spots[t["route"], round(lon, 2), round(lat, 2)].append(((lon, lat), rid))

    def calls(kind, ll, rid):  # another route of this kind stops within 200 m
        return any(o != rid and metres(ll, p) < 200
                   for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                   for p, o in spots.get((kind, round(round(ll[0], 2) + dx / 100, 2), round(round(ll[1], 2) + dy / 100, 2)), ()))

    out = dict(rels)
    for rid, (t, ms) in routes.items():
        has = [q for ty, q, role in ms if ty == "n" and role.startswith("stop")]
        plat = [q for ty, q, role in ms if ty == "n" and role.startswith("platform")]
        first = has or plat
        give = "platform" if plat and not has else "stop"
        at = [(fold(unplatformed(stops[q][0].get("name", ""))), stops[q][1:3]) for q in first if q in stops]
        new, admitted = [], False
        for ty, q, role in ms:
            extra = bool(has) and role.startswith("platform")
            if ty == "n" and (role in ("", "station") or extra):
                ok = False
                if q in stops:
                    tg, ll = stops[q][0], stops[q][1:3]
                    nm = fold(unplatformed(tg.get("name", "")))
                    ok = bool(nm) and active(tg)
                    if extra:  # a bus platform beside the track is no stop, unless it carries the station's name
                        ok = ok and (tg.get("railway") in (*RAIL_STOP, "platform") or bool(modes(tg))
                                     or any(same_kind(x, t["route"]) and metres(ll, p) < PLACE_M for x, p in rail.get(nm, ())))
                    else:
                        ok = ok and tg.get("railway") in RAIL_STOP
                    ok = ok and not any((n == nm and metres(ll, p) < PLACE_M) or (extra and metres(ll, p) < 60) for n, p in at)
                if ok:
                    at.append((nm, ll))
                    admitted = True
                    role = give
                elif extra:
                    role = ""
            new.append((ty, q, role))
        if len(first) < 2:
            named = [(n, ll) for n, ll in at if n]
            fresh = any(not served.get(n, set()) - {rid} and not calls(t["route"], ll, rid) for n, ll in named)
            if not admitted or len({n for n, _ in named}) < 3 or SKIPS_STOPS.search(label_of(t)) or not fresh:
                continue
        out[rid] = (t, new)
    return out


def name_unnamed(rels, keep, stops, nodes):
    """Names for the unnamed stops of the kept routes: the nearest name of the route's own kind within 250 m (100 m
    for tram and light rail), then for train and metro any name within 250 m. Returns ({node id: its stop entry
    with the name}, {route id: its stops that go: no name found, or the route calls at that station already}, the
    ids with no name found)."""
    import numpy as np
    ids = np.array(list(stops), dtype=np.int64)
    ll = np.array([stops[r][1:3] for r in ids.tolist()], float).reshape(-1, 2)
    named, found, gone = {}, {}, defaultdict(set)
    for rid in keep:
        t, ms = rels[rid]
        members = [q for ty, q, role in ms if ty == "n" and q in nodes and role.startswith(("stop", "platform"))]
        called = [(q, stops[q][0]["name"], nodes[q]) for q in members if q in stops and stops[q][0].get("name")]
        for q in members:
            if q in stops and stops[q][0].get("name"):
                continue
            if q not in found:
                lon, lat = nodes[q]
                d = np.hypot((ll[:, 0] - lon) * math.cos(math.radians(lat)), ll[:, 1] - lat) * 111195.0
                near = np.flatnonzero(d <= 250.0)
                near = [(d[i], stops[int(ids[i])]) for i in near[np.argsort(d[near])] if stops[int(ids[i])][0].get("name")]
                street = t["route"] in ("tram", "light_rail")
                hit = next((s for m, s in near if same_kind(s[0], t["route"]) and m <= (100 if street else 250)), None)
                if hit is None and not street and near:
                    hit = near[0][1]
                found[q] = hit
            hit = found[q]
            if hit is None:
                gone[rid].add(q)
                continue
            name, place = hit[0]["name"], hit[1:3]
            if any(o != q and n == name and metres(p, place) < PLACE_M for o, n, p in called):
                gone[rid].add(q)
                continue
            called.append((q, name, place))
            own = stops[q][0] if q in stops else {}
            named[q] = ({**own, **{a: b for a, b in hit[0].items() if a.startswith("name")}}, *nodes[q])
    return named, gone, {q for q, hit in found.items() if hit is None}


ORDER_NEAR_M = 300.0
ORDER_BACK_M = 300.0  # how far a stop may lie behind the one before and still count as forward
GAP_STRAIGHT = 1.3
LINK_COST = 3.0
ADD_FRAC = 0.15
ADD_KINDS = ("train", "subway")
SKIPS_STOPS = re.compile(r"express|rapid|limited|semi|\bexp\b|liner|rapide|expres|\bRE\d|\bICE?\b|快|急|特|準|экспресс|ekspres", re.I)
ADD_TRAIN_SPACING_M = 5000.0
EXPRESS_SPACING_M = 10000.0
UNOPENED = re.compile(r"planned|opening soon|under construction|proposed|zaijian|future|closed|out of service|disused|abandoned|\bu/c\b", re.I)


def _point_at(q, k, d):
    """The (lon, lat) `d` metres along chain `q`."""
    run = 0.0
    for a, b in zip(q, q[1:]):
        seg = math.hypot((b[0] - a[0]) * k, b[1] - a[1]) * 111195.0
        if run + seg >= d and seg > 0:
            f = (d - run) / seg
            return (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)
        run += seg
    return q[-1]


def retrace_half(q, k):
    """A relation that lists its ways out and back along the same track (a shuttle's one relation for
    both directions: Nishitetsu Kaizuka Line, JR Kagoshima Main Line's Hakata - Omuta relations) is its
    first half; None for any other chain. The chain's points a tenth to four tenths along it lie within
    200 m of the ones the same distance from its end."""
    if len(q) < 4:
        return None
    total = sum(math.hypot((b[0] - a[0]) * k, b[1] - a[1]) for a, b in zip(q, q[1:])) * 111195.0
    if total < 2000.0:
        return None
    for f in (0.1, 0.2, 0.3, 0.4):
        a, b = _point_at(q, k, f * total), _point_at(q, k, (1 - f) * total)
        if math.hypot((a[0] - b[0]) * k, a[1] - b[1]) * 111195.0 > 200.0:
            return None
    half, run = [q[0]], 0.0
    for a, b in zip(q, q[1:]):
        seg = math.hypot((b[0] - a[0]) * k, b[1] - a[1]) * 111195.0
        if run + seg >= total / 2:
            half.append(_point_at(q, k, total / 2))
            break
        half.append(b)
        run += seg
    return half


def _arcs(stops, q, k):
    """For each (node id, (lon, lat)) its distance to the chain `q` and its arc position along it, metres."""
    P = [(lon * k * 111195.0, lat * 111195.0) for lon, lat in q]
    A = P[:-1]
    sx = [(P[i + 1][0] - P[i][0], P[i + 1][1] - P[i][1]) for i in range(len(P) - 1)]
    L = [math.hypot(*d) for d in sx]
    cum = [0.0]
    for v in L:
        cum.append(cum[-1] + v)
    out = []
    for _, (lon, lat) in stops:
        cx, cy = lon * k * 111195.0, lat * 111195.0
        best = (1e18, 0.0)
        for i, (a, d) in enumerate(zip(A, sx)):
            ll = L[i] * L[i]
            t = 0.0 if ll < 1e-9 else max(0.0, min(1.0, ((cx - a[0]) * d[0] + (cy - a[1]) * d[1]) / ll))
            dist = math.hypot(cx - a[0] - d[0] * t, cy - a[1] - d[1] * t)
            if dist < best[0]:
                best = (dist, cum[i] + t * L[i])
        out.append(best)
    return out, cum[-1]


def oriented(q, stops, k):
    """The chain `q` running the way its relation lists its `stops` (`chain` may start with either end)."""
    ar, _ = _arcs(stops, q, k)
    steps = [b - a for (da, a), (db, b) in zip(ar, ar[1:]) if da <= ORDER_NEAR_M and db <= ORDER_NEAR_M]
    return q[::-1] if sum(s < 0 for s in steps) > sum(s > 0 for s in steps) else q


def _passes(p, P):
    """Every place along chain `P` that passes within ORDER_NEAR_M of `p` (both in metres), as (distance, arc), and
    the nearest distance."""
    import numpy as np
    A, d = P[:-1], P[1:] - P[:-1]
    L = np.hypot(*d.T)
    t = np.clip(((p - A) * d).sum(1) / np.maximum(L * L, 1e-9), 0, 1)
    dist = np.hypot(*(A + d * t[:, None] - p).T)
    if dist.min() > ORDER_NEAR_M:
        return [], float(dist.min())
    arc = np.r_[0, np.cumsum(L)][:-1] + t * L
    groups = []
    for i in np.flatnonzero(dist <= min(ORDER_NEAR_M, dist.min() + 60)):
        if groups and arc[i] - groups[-1][-1][1] < 400:
            groups[-1].append((dist[i], arc[i]))
        else:
            groups.append([(dist[i], arc[i])])
    return [min(g) for g in groups], float(dist.min())


def _forward(passes):
    """The stops, each with its `_passes`, can be called at in this order running one way along the chain."""
    at = -1e9
    for q in passes:
        nxt = [a for _, a in q if a >= at - ORDER_BACK_M]
        if not nxt:
            return False
        at = max(at, min(nxt))
    return True


def _one_way(passes):
    """`_forward` in either direction: a chain may start at either end of its line."""
    return _forward(passes) or _forward(passes[::-1])


def _improve(D, seed):
    """The open path `seed` through the distances `D`, made shorter by reversing runs and moving runs of 1 to 3
    stops till neither helps: (length, order)."""
    import numpy as np
    n = len(D)
    Z = np.zeros((n + 1, n + 1))  # node n is the path's open ends, at no distance from any stop
    Z[:n, :n] = D
    s = np.array(seed)
    while True:
        e = np.r_[n, s, n]
        i, j = np.triu_indices(n, 1)
        i, j = i + 1, j + 1
        gain = Z[e[i - 1], e[j]] + Z[e[i], e[j + 1]] - Z[e[i - 1], e[i]] - Z[e[j], e[j + 1]]
        b = int(gain.argmin())
        if gain[b] < -1:
            s = np.r_[s[:i[b] - 1], s[i[b] - 1:j[b]][::-1], s[j[b]:]]
            continue
        best = (-1.0, None)
        for w in (1, 2, 3):
            for a in range(n - w + 1):
                r, x = np.r_[s[:a], s[a + w:]], s[a:a + w]
                er = np.r_[n, r, n]
                out = Z[e[a], x[0]] + Z[x[-1], e[a + w + 1]] - Z[e[a], e[a + w + 1]]
                for y in (x, x[::-1]):
                    v = Z[er[:-1], y[0]] + Z[y[-1], er[1:]] - Z[er[:-1], er[1:]] - out
                    q = int(v.argmin())
                    if v[q] < best[0]:
                        best = (v[q], np.r_[r[:q], y, r[q:]])
        if best[1] is None:
            return float(D[s[:-1], s[1:]].sum()), [int(x) for x in s]
        s = best[1]


def _shortest(D, seed):
    """The shorter of the paths grown from `seed` and from one end of the two stops farthest apart."""
    import numpy as np
    far = np.unravel_index(np.argmax(D), D.shape)
    return min((_improve(D, o) for o in (list(seed), list(np.argsort(D[far[0]])))), key=lambda x: x[0])


class Walk:
    """A route's ways as a graph, for a route with a gap or a missing way, each stop (`pts`, metres) tied to the ways
    within ORDER_NEAR_M. `off` is each stop's distance from the ways, `along` the distances along the track between
    stops and `d` the ones to order by: GAP_STRAIGHT times the straight line where the track does not connect them or
    is far out of the way (parallel tracks that meet far off). `ok` is False with no way to make a graph of."""

    def __init__(self, wl, pts, xy_of, f):
        import numpy as np
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra
        ids, at, edges = {}, [], []
        for w in wl:
            known = [(int(x), p) for x in w if (p := xy_of(int(x))) is not None]
            for x, p in known:
                if x not in ids:
                    ids[x] = len(at)
                    at.append(p)
            edges += [(ids[a], ids[b]) for (a, _), (b, _) in zip(known, known[1:])]
        self.ok = bool(edges)
        if not edges:
            return
        self.loose = [ids[x] for x in _loose_ends(wl) if x in ids]
        self.nodes, self.pts = np.array(at) * f, np.array(pts)
        E = np.array(edges)
        A = self.nodes[E[:, 0]]
        d = self.nodes[E[:, 1]] - A
        L = np.maximum(np.hypot(*d.T), 0.01)
        self.n = n = len(at)
        I, J, W, self.off = list(E[:, 0]), list(E[:, 1]), list(L), []
        for m, p in enumerate(self.pts):
            t = np.clip(((p - A) * d).sum(1) / (L * L), 0, 1)
            dist = np.hypot(*(A + d * t[:, None] - p).T)
            best = dist.min()
            self.off.append(float(best))
            if best <= ORDER_NEAR_M:
                for q in np.flatnonzero(dist <= best + 25):
                    I += [n + m] * 2
                    J += list(E[q])
                    W += [t[q] * L[q] + 0.1, (1 - t[q]) * L[q] + 0.1]
        self.edges = I, J, W
        G = coo_matrix((W, (I, J)), shape=(n + len(pts),) * 2).tocsr()
        dist, self.pred = dijkstra(G, directed=False, indices=np.arange(n, n + len(pts)), return_predecessors=True)
        self.along = dist[:, n:]
        self.straight = np.linalg.norm(self.pts[:, None] - self.pts[None], axis=2)
        self.d = np.where(self._direct(self.along, self.straight), self.along, GAP_STRAIGHT * self.straight)

    def _direct(self, along, straight):
        import numpy as np
        return along <= np.maximum(2.5 * straight, 2000)

    def line(self, order):
        """The walk through the stops in `order`, metres: along the track, and between two the ways don't join over
        the ways with their loose ends linked. For drawing: `d` orders the stops."""
        out = []
        for a, b in zip(order, order[1:]):
            direct = self._direct(self.along[a, b], self.straight[a, b])
            pred = self.pred[a] if direct else self._linked(a, b)
            path, v = [], self.n + b
            while v != self.n + a:
                path.append(v)
                v = pred[v]
            out += [self.pts[a]] * (not out) + [self.nodes[v] if v < self.n else self.pts[v - self.n] for v in path[::-1]]
        return out

    def _linked(self, a, b):
        """The predecessors from stop `a` over the graph with the loose ends and stops `a` and `b` linked to each
        other, a link costing LINK_COST times its length, and each of the two tied to its nearest two nodes. A tie
        over ORDER_NEAR_M is such a link too: both cross ground with no track."""
        import numpy as np
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra
        at = np.vstack([self.nodes, self.pts])
        stops = (self.n + a, self.n + b)
        ends = np.array([*self.loose, *stops])
        i, j = np.triu_indices(len(ends), 1)
        ties = [(s, int(q)) for s in stops for q in np.argsort(np.hypot(*(self.nodes - at[s]).T))[:2]]
        I, J = np.r_[ends[i], [s for s, _ in ties]], np.r_[ends[j], [q for _, q in ties]]
        length = np.hypot(*(at[I] - at[J]).T)
        cost = np.where(length > ORDER_NEAR_M, LINK_COST, 1.0)
        cost[:len(i)] = LINK_COST
        weights = dict(zip(zip(*self.edges[:2]), self.edges[2]))
        for u, v, w in zip(I.tolist(), J.tolist(), (cost * length + 0.1).tolist()):
            weights[u, v] = min(w, weights.get((u, v), w))  # a sparse matrix would add the two up
        G = coo_matrix((list(weights.values()), tuple(zip(*weights))), shape=(len(at),) * 2).tocsr()
        return dijkstra(G, directed=False, indices=stops[0], return_predecessors=True)[1]


def _loose_ends(wl):
    """The way ends that no other way shares."""
    uses = Counter(int(x) for w in wl for x in set(map(int, w)))
    return [x for w in wl for x in (int(w[0]), int(w[-1])) if uses[x] == 1]


def _track_tips(wl, line, gaps, xy_of):
    """Where the track ends, (lon, lat): the line's two ends, or with gaps every way end that no other way shares."""
    if not gaps:
        return [line[0], line[-1]] if line else []
    return [p for x in _loose_ends(wl) if (p := xy_of(x)) is not None]


def _off_track(idx, off, ends, gapped=False):
    """The stops `idx` less those off the line's track: over ORDER_NEAR_M when at most a tenth are, then over 1 km
    when under a third are; more than that is half-mapped track, and all stay. `ends` are termini just past it.
    `gapped` holds only the 1 km step: a stop nearer than that is beside a missing piece of track."""
    steps = (ORDER_NEAR_M, lambda n, of: n <= 0.1 * of), (1000.0, lambda n, of: n < of / 3)
    for limit, few in steps[gapped:]:
        far = {i for i in idx if off[i] > limit and i not in ends}
        if far and few(len(far), len(idx)):
            idx = [i for i in idx if i not in far]
    return idx


def route_line(stops, wl, full, xy_of, k, stop_tags):
    """A route's line and its stops in the order they lie along its track: `stops` is [(node id, (lon, lat))] in
    member order, `wl` the ways' node lists, `full` whether every way of the track is in the tables (else no stop is
    taken for off it). Returns (line of (lon, lat), stops, whether it is a ring, gaps between the ways)."""
    import numpy as np
    q = chain(wl, xy_of, k)
    gaps = sum(not {int(a[0]), int(a[-1])} & {int(b[0]), int(b[-1])} for a, b in zip(wl, wl[1:]))
    n = len(stops)
    if len(q) < 2 or n < 2:
        return q, stops, False, gaps
    f = np.array([k * 111195.0, 111195.0])
    pts = [np.array(ll) * f for _, ll in stops]
    names = [stop_tags(r).get("name") for r, _ in stops]
    back = None
    if not gaps:
        back = retrace_half(q, k)
        if back and all(_passes(p, np.array(back) * f)[0] for p in pts):
            q = back
        else:
            back = None
            at = [_passes(p, np.array(q) * f)[0] for p in pts]
            if all(at) and _one_way(at):
                return q, stops, metres(q[0], q[-1]) < 300, gaps
    closed = not gaps and not back and metres(q[0], q[-1]) < 300
    closing = not back and n > 4 and names[0] and names[0] == names[-1] and metres(stops[0][1], stops[-1][1]) < PLACE_M
    once = []
    for i in range(n - 1 if closing else n):
        if not (names[i] and any(names[j] == names[i] and math.dist(pts[i], pts[j]) < PLACE_M for j in once)):
            once.append(i)

    def result(order, line=None, ring=False):
        if closing and ring:
            order = order + [n - 1]
        return line or q, [stops[i] for i in order], ring, gaps

    if not gaps:
        P = np.array(q) * f
        ps = {i: _passes(pts[i], P) for i in once}
        off = {i: 0.0 if ps[i][0] else ps[i][1] for i in once}
        if closed:
            kept = _off_track(once, off, ()) if full else once
            on = [ps[i][0] for i in kept if ps[i][0]]
            total = float(np.hypot(*np.diff(P, axis=0).T).sum())

            def turns(at):  # forward from some place round the ring
                return any(_forward([[(d, a + total if a < cut else a) for d, a in g] for g in at])
                           for cut in [g[0][1] - 1 for g in at] or [0])
            if turns(on) or turns(on[::-1]):  # not `_one_way`: each direction turns the ring its own way
                out = set(once) - set(kept)
                return q, [s for i, s in enumerate(stops) if i not in out], True, gaps
            arc = {i: a for i, (_, a) in zip(kept, _arcs([stops[i] for i in kept], q, k)[0])}
            order = sorted(kept, key=lambda i: (arc[i] - arc[kept[0]]) % total)
            if sum((arc[b] - arc[a]) % total > total / 2 for a, b in zip(kept, kept[1:])) > len(kept) / 2:
                order = order[:1] + order[:0:-1]
            return result(order, ring=True)
        tips = (P[0], P[-1])  # a terminus a little past one stays; with gaps any loose end would pass for the end
        end = {i for i in once if 0 < off[i] <= 1500 and min(math.dist(pts[i], p) for p in tips) <= off[i] + 5}
        if full:
            once = _off_track(once, off, end)
        seq = [ps[i][0] for i in once if ps[i][0]]  # a stop off the track says nothing about the order
        if len(once) < 3 or (all(ps[i][0] or i in end for i in once) and _one_way(seq)):
            return result(once)
        if full:
            arc = {i: a for i, (_, a) in zip(once, _arcs([stops[i] for i in once], q, k)[0])}
            along = sorted(once, key=arc.get)
            if sum(arc[b] < arc[a] for a, b in zip(once, once[1:])) > (len(once) - 1) / 2:
                along = along[::-1]

            def span(order):
                return sum(math.dist(pts[a], pts[b]) for a, b in zip(order, order[1:]))
            return result(along if span(once) - span(along) > 600 and not _one_way(seq) else once)

    walk = Walk(wl, [pts[i] for i in once], xy_of, f)
    if not walk.ok:
        return q, stops, False, gaps
    kp = list(range(len(once)))
    if full:
        kp = _off_track(kp, walk.off, (), gapped=True)
    D = walk.d[np.ix_(kp, kp)]
    m = len(kp)
    order = list(range(m))
    listed = sum(D[i, i + 1] for i in range(m - 1))
    ring = False
    if m >= 3:
        arc = [a for _, a in _arcs([stops[once[i]] for i in kp], q, k)[0]]
        best, found = min(_shortest(D, range(m)), _shortest(D, sorted(range(m), key=arc.__getitem__)), key=lambda x: x[0])
        a, b = kp[found[0]], kp[found[-1]]
        ring = m > 3 and (walk.along[a, b] < 0.5 * best or walk.straight[a, b] < 0.28 * best)
        if not ring and listed - best > 600 and listed > 1.08 * best:
            order = found
            pos = {x: i for i, x in enumerate(order)}
            if sum(pos[i + 1] < pos[i] for i in range(m - 1)) > (m - 1) / 2:
                order = order[::-1]
    o = [kp[i] for i in order]
    line = [tuple(float(v) for v in p / f) for p in walk.line(o)]
    return result([once[i] for i in o], line if len(line) > 1 else None, ring)


def _owners(t, master_tags):
    return {x.get(a) for x in (t, *master_tags) for a in ("network", "operator", "name", "name:en")} - {None, ""}


def _not_ours(tg, said, route, mine):
    """A stop node for another kind of train (`said`: the kinds it names) or another network's or operator's."""
    own = {tg.get("network"), tg.get("operator")} - {None, ""}
    return bool((said and route not in said) or (own and mine and not own & mine))


def add_ends(t, master_tags, line, wl, order, gaps, stops, stop_ids, stop_ll, k, inside, xy_of):
    """A train or metro line runs to the end of its track: the farthest open station within 400 m of where the track
    ends, over 1 km from every listed stop and past the last one, is added. An express gets only one its relation
    names. Returns (line, stops), the line walked on to an added end where the ways have gaps."""
    import numpy as np
    route = t.get("route")
    if route not in ADD_KINDS or len(order) < 2:
        return line, order
    first, last = order[0][1], order[-1][1]
    label = " ".join([label_of(t), *(str(m.get("name:en") or m.get("name")) for m in master_tags)])
    spacing = sum(metres(a[1], b[1]) for a, b in zip(order, order[1:])) / (len(order) - 1)
    express = bool(SKIPS_STOPS.search(label)) or (spacing > EXPRESS_SPACING_M and t.get("service") not in ("commuter", "regional"))
    said = fold(" ".join(str(t.get(a, "")) for a in ("name", "name:en", "from", "from:en", "to", "to:en")))
    mine = _owners(t, master_tags)

    def serves(tg):
        m = modes(tg)
        return tg.get("railway") in ("stop", "station", "halt") and bool(tg.get("name")) and active(tg) \
            and not _not_ours(tg, m, route, mine) and not (route == "subway" and tg["railway"] == "station" and not m)
    best = {}  # end of the list -> (distance past it, node id)
    for p in _track_tips(wl, line, gaps, xy_of):
        near = min(range(len(order)), key=lambda i: metres(p, order[i][1]))
        if metres(p, order[near][1]) < 1000 or near not in (0, len(order) - 1):
            continue
        end = 0 if near == 0 else 1
        if metres(p, (last, first)[end]) <= metres(first, last):
            continue
        d = np.hypot((stop_ll[:, 0] - p[0]) * k, stop_ll[:, 1] - p[1]) * 111195.0
        close = np.flatnonzero(d <= 400.0)
        for i in close[np.argsort(d[close])]:
            r = int(stop_ids[i])
            tg, ll = stops[r][0], stops[r][1:3]
            if express and not any(fold(tg.get(a)) and fold(tg.get(a)) in said for a in ("name", "name:en")):
                continue
            if serves(tg) and inside(ll) and min(metres(ll, s[1]) for s in order) > 1000:
                past = metres(p, (first, last)[end])
                if end not in best or past > best[end][0]:
                    best[end] = (past, r)
                break
    for end, (_, r) in best.items():
        x = (r, tuple(stops[r][1:3]))
        order = [x, *order] if end == 0 else [*order, x]
    if best and gaps:
        f = np.array([k * 111195.0, 111195.0])
        walk = Walk(wl, [np.array(ll) * f for _, ll in order], xy_of, f)
        if walk.ok:
            line = [tuple(float(v) for v in p / f) for p in walk.line(list(range(len(order))))]
    return line, order


def add_stops(stops, q, k, cands, stop_tags, inside, train, limit=True):
    """T-3782: `cands`, [(node id, (lon, lat))] passenger stops lying on the relation's ways that it does not list
    (JR Tokaido Main Line skips Nagoya), added to its `stops` in track order, between its first and last, when it
    misses at most 3 or 15% as many as it lists, the stop is not within 400 m of a same-named listed one (150 m of
    any other), and a train route's listed stops lie under ADD_TRAIN_SPACING_M apart on average. `limit` False (a
    stop the route master's other direction was given) skips the count and spacing limits. Stops count only where
    `inside` (the pack): the line is cut to it anyway. Returns (node ids or None when none added, number added)."""
    if len(stops) < 2 or not cands:
        return None, 0
    ids = [r for r, _ in stops]
    pos = dict(stops)
    arc = {r: a for r, (_, a) in zip(ids, _arcs(stops, q, k)[0])}
    fwd = arc[ids[-1]] >= arc[ids[0]]
    if any((arc[b] - arc[a]) * (1 if fwd else -1) < -50.0 for a, b in zip(ids, ids[1:])):
        return None, 0
    names = [(stop_tags(r).get("name"), pos[r]) for r in ids]
    new = []
    for r, ll in cands:
        nm = stop_tags(r).get("name")
        if not nm or r in pos or not inside(ll):
            continue
        if any(metres(ll, p) < (PLACE_M if n == nm else 150.0) for n, p in names + [(stop_tags(x).get("name"), l) for x, l in new]):
            continue
        new.append((r, ll))
    served = len({stop_tags(r).get("name") for r in ids if inside(pos[r])})
    inner = [pos[r] for r in ids if inside(pos[r])]
    gap = sum(metres(a, b) for a, b in zip(inner, inner[1:])) / max(1, len(inner) - 1)
    if not new or (limit and ((train and gap > ADD_TRAIN_SPACING_M) or len(new) > max(3, ADD_FRAC * served))):
        return None, 0
    lo, hi = min(arc.values()), max(arc.values())
    ok = [(a, r) for (r, _), (d, a) in zip(new, _arcs(new, q, k)[0]) if d <= ORDER_NEAR_M and lo < a < hi]
    if not ok:
        return None, 0
    merged = sorted([(arc[r], r) for r in ids] + ok, reverse=not fwd)
    return [r for _, r in merged], len(ok)


def track_stops(t, master_ids, rels, wl, stops, stop_ids):
    """Passenger stops (railway stop or halt) on the ways of a relation `t`, that its own network or
    operator allows: a stop tagged with a network (or operator) must carry the relation's own
    (`network`/`operator`, its name or its route master's); a stop for another kind of train
    (`subway=yes` on a train route) is not this route's, and a stop position with no `railway` tag (a bus's)
    needs a yes for this kind. [(node id, (lon, lat))]."""
    import numpy as np
    if not wl:
        return []
    on = np.intersect1d(stop_ids, np.unique(np.concatenate([np.asarray(w, dtype=np.int64) for w in wl])))
    mine = _owners(t, [rels[m][0] for m in master_ids or []])
    out = []
    for r in on:
        r = int(r)
        tg = stops[r][0]
        if tg.get("railway") not in ("stop", "halt") and tg.get("public_transport") != "stop_position":
            continue
        said = {m for m in KINDS if tg.get(m) == "yes"}
        if not tg.get("railway") and t.get("route") not in said:
            continue
        if _not_ours(tg, said, t.get("route"), mine) or not tg.get("name") or not active(tg):
            continue
        out.append((r, (stops[r][1], stops[r][2])))
    return out


def chain(wlist, xy_of, k):
    """A relation's ways (node id lists, in member order) as one polyline of (lon, lat): each way
    turned to join the one before at a shared node, else at its nearer end across a gap."""
    out = []
    for n, nodes in enumerate(wlist):
        nodes = [int(x) for x in nodes]
        if not out:
            out = nodes
            continue
        if n == 1 and out[-1] not in (nodes[0], nodes[-1]) and out[0] in (nodes[0], nodes[-1]):
            out = out[::-1]  # the first way ran the other way
        if out[-1] == nodes[0]:
            out += nodes[1:]
        elif out[-1] == nodes[-1]:
            out += nodes[::-1][1:]
        else:
            e = xy_of(out[-1])
            a, b = xy_of(nodes[0]), xy_of(nodes[-1])
            if e and a and b:
                da = math.hypot((a[0] - e[0]) * k, a[1] - e[1])
                db = math.hypot((b[0] - e[0]) * k, b[1] - e[1])
                out += nodes if da <= db else nodes[::-1]
            else:
                out += nodes
    pts = [xy_of(x) for x in out]
    return [p for p in pts if p is not None]
