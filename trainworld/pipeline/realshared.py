"""T-1305 stage 2: the track model's network from a city's corridors (`realcorridors.py`), which the
sim's `realsave --shared` builds as it is: nodes, edges and each line's stops and path.

Each piece is one double-track edge per pair, the pairs 8 m apart side by side. At each corridor node the piece
ends a line runs between are one group (an express pair the locals never join is its own group,
so an express station has a platform on each pair). A group with stops is a station node (a
station takes two edge ends, one each way), or several side by side where its trains need more
platform tracks than one (PLAT_LOAD: a terminus fed by one pair, London Bridge, Clapham
Junction); where more than one end or platform meets on a side, a junction node stands past the
platforms' end, as the drawing tool puts one (nearer, where the next node that side is closer).
A line that runs through a junction leaves it by another side than it came in; it reverses only where the real line
does. A line whose first and last stop are one station runs through that too, unless it comes back within PARALLEL of the
track it left by. Where lines run between a junction's ends in a way two sides can't hold (three ends, a line between each two),
or a stop's junction would stand past the other end of a short piece, it is built end by end (`arms`, T-8240): a
junction node on each end's own track, facing along it, and a track of its own between two of them for each pair of ends
with a line, with its own platforms halfway where lines stop. Lines that end there, or turn back at the stop on one end,
get a dead-end track straight on from it. The other groups with a pair beside one of its ends are built the same way, so
the pairs leave it in the order they lie on their piece.
A line end with under TURN_CLEAR between its platform and the next node or platform, where trains
turn, stands farther out by what is missing, its track running on past the stop (T-8135).
A group with no stops is one
plain or junction node. Every node gets a heading from its ends, and every edge leaves it along
that heading through a lead point, as `realsave` does for a station. A line changing pair at a
node is a junction there (the crossover). An edge laid side by side with others (a piece's pairs, a station's
platform tracks) carries `beside`: [its group, its place across], which `realsave` makes the game's bundles from
(T-3958). Every node starts on LEVEL; `reallevels.assign` then puts
nodes and stretches of edge on their real levels (T-1773). Every edge is grade separated (`sep`).

No node gets more than a game node's 8 edge ends (MAX_PORTS), the limit a player's junction has too
(T-3790):
- A group with no stops and more than 8 ends is split (`fabric`): on each side, junctions of at most
  FABRIC_G neighbouring ends (in order across the heading), each joined to the other side's junctions
  its lines run to by as many links as their trains need (PLAT_LOAD a link: one direct edge, then more
  through a plain node between, fewer where the ports run out); a lone end with one link sits on the
  junction it links to. Each move keeps to one link, binned by load.
- A station side with 8 ends or more leaves half its junction's ports for platforms and takes its ends
  on the rest, neighbouring ends sharing a port through a fan farther out (`fan_out`).
A group that needs none of these is built exactly as before."""
import math
from collections import Counter, defaultdict
from types import SimpleNamespace

import numpy as np

PAIR_GAP = 8.0
BRANCH_CLEAR = 20.0
# kept past a platform: the 26 m a crossover needs before the next node (the sim's `turn_room`), and slack
TURN_CLEAR = BRANCH_CLEAR + 10
JUNCTION_MIN = 15.0
LEAD_TURN_COS = math.cos(math.radians(45))
# two tracks within this angle lie side by side
PARALLEL = math.radians(25)
# T-8240: a piece from a junction built arm by arm keeps its points up to its other end, so a lead there that strays off the
# piece this far ends, at LEAD_MIN or more
LEAD_STRAY, LEAD_MIN = 4.0, 15.0
NUDGE = 6.0
LEVEL = -1
LEAD_MAX = 80.0
LEAD_CUT = 80.0
HEAD_M = 40.0
MAX_PORTS = 8
# docs 6.2 and realsave's lines: a platform track's hold per train
DWELL_S, MARGIN_S, PASSING_S, TURN_S, TRAM_TURN_S = 30.0, 60.0, 40.0, 180.0, 120.0
SECTION_S = 144.0
PLAT_LOAD = 0.8
# T-3790: a split junction's junctions stand at most LINK_OFF either side of its centre (T-8240: so do the arms' nodes of
# one built arm by arm where nobody stops); a fan at most FAN_OFF beyond its junction
LINK_OFF = 40.0
FAN_OFF = 40.0
# at most this many neighbouring ends to a junction of a split one (fewer where the links need the ports)
FABRIC_G = 3


def platform_len(cars, tram=False):
    lo, hi = (20, 80) if tram else (60, 400)
    return (min(max(cars * 20, lo), hi) // 20) * 20


def platform_reach(platform, dead):
    """How far a platform reaches along the track from its station node, as the sim's
    `platform_reach`: all of it at a dead end, else half each way."""
    return platform if dead else platform / 2


def along_dir(poly, at_end):
    """Unit vector into the polyline from one end, over HEAD_M or a third of it."""
    p = poly[::-1] if at_end else poly
    seg = np.hypot(*np.diff(p, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    d = min(HEAD_M, cum[-1] / 3) if cum[-1] > 0 else 0
    q = np.array([np.interp(d, cum, p[:, 0]), np.interp(d, cum, p[:, 1])]) if d > 0 else p[-1]
    v = q - p[0]
    n = np.hypot(*v)
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


def track_model(doc, polys, net, farther=frozenset()):
    from shapely.geometry import LineString, Point
    pieces, clines = doc["pieces"], doc["lines"]
    lines, stations = net["lines"], net["stations"]
    st = Counter()
    stations_at = defaultdict(set)
    for L, l in zip(clines, lines):
        for n, s in zip(L["stops"], l["stops"]):
            stations_at[n].add(s)
    st["pieces between two stops of one station"] = sum(
        1 for P in pieces if P["ends"][0] != P["ends"][1] and stations_at[P["ends"][0]] & stations_at[P["ends"][1]])

    # a piece shorter than a cut point's snap can have both ends on one node: lines pass it inside the node
    loop = {P["id"] for P in pieces if P["ends"][0] == P["ends"][1]}
    st["pieces inside one node"] = len(loop)
    clines = [dict(L, path=[e for e in L["path"] if e[0] not in loop],
                   occ=[s for e, s in zip(L["path"], L.get("occ", [SECTION_S] * len(L["path"]))) if e[0] not in loop]) for L in clines]
    pair_poly = {}
    for P, poly in zip(pieces, polys):
        if P["id"] in loop:
            continue
        poly = np.asarray(poly, float)
        if P["pairs"] == 1:
            pair_poly[(P["id"], 0)] = poly
            continue
        d = poly[-1] - poly[0]
        sgn = 1 if (d[0] > 0 or (d[0] == 0 and d[1] > 0)) else -1
        n = P["pairs"]
        for k in range(n):
            c = LineString(poly).offset_curve(PAIR_GAP * sgn * ((n - 1) / 2 - k))
            ok = c.geom_type == "LineString" and len(c.coords) >= 2
            pair_poly[(P["id"], k)] = np.array(c.coords) if ok else poly

    def node_of_end(e):
        return pieces[e[0]]["ends"][e[2]]

    def out_dir(e):
        return along_dir(pair_poly[e[:2]], e[2] == 1)

    # groups: the piece ends lines run between at each node
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for (pid, k) in pair_poly:
        find((pid, k, 0)), find((pid, k, 1))
    # per line: node index j along its path -> (in end, out end); stops matched in order; the (arriving, leaving) ends it
    # runs between at a node. A ring's last piece runs on into its first, so its closing stop is one visit, at index 0
    line_ends, line_stops, line_moves, rings = [], [], [], set()
    for li, L in enumerate(clines):
        path = L["path"]
        ends = []
        for i, (pid, d, k) in enumerate(path):
            ends.append(((pid, k, 0 if d == 1 else 1), (pid, k, 1 if d == 1 else 0)))
        line_ends.append(ends)
        seq = ([node_of_end(ends[0][0])] + [node_of_end(e[1]) for e in ends]) if ends else []
        matched, j = {}, 0
        for k, n in enumerate(L["stops"]):
            jj = next((x for x in range(j, len(seq)) if seq[x] == n), None)
            if jj is None:
                st["stops dropped (not on the path)"] += 1
                continue
            matched[jj] = k
            j = jj + 1
        line_stops.append(matched)
        moves = [(p[1], q[0]) for p, q in zip(ends, ends[1:])]
        stops = lines[li]["stops"]
        # (two stations close together can share a node)
        if ends and seq[0] == seq[-1] and stops[0] == stops[-1] and matched.get(0) == 0 and matched.get(len(ends)) == len(stops) - 1:
            last, first = ends[-1][1], ends[0][0]
            # back along the track it left by, it turns there
            if out_dir(last) @ out_dir(first) <= math.cos(PARALLEL):
                rings.add(li)
                moves.append((last, first))
        line_moves.append(moves)
        for a, b in moves:
            a, b = find(a), find(b)
            if a != b:
                parent[b] = a

    def end_at(li, j):
        """The line's piece end at node index j of its path."""
        e = line_ends[li]
        return e[0][0] if j == 0 else e[j - 1][1]

    groups = defaultdict(list)
    for e in parent:
        groups[find(e)].append(e)
    through = defaultdict(set)
    for moves in line_moves:
        for a, b in moves:
            through[a].add(b)
            through[b].add(a)
    gstops = defaultdict(list)  # group -> [(line, stop k)]
    for li, matched in enumerate(line_stops):
        for j, k in matched.items():
            gstops[find(end_at(li, j))].append((li, k))
    # each line's visit to each group: (line, path node index, arriving end, leaving end, stops)
    visits = defaultdict(list)
    for li, ends in enumerate(line_ends):
        for j in range(len(ends) + (li not in rings) if ends else 0):
            a = ends[j - 1][1] if j > 0 or li in rings else None
            b = ends[j][0] if j < len(ends) else None
            visits[find(a if a is not None else b)].append((li, j, a, b, j in line_stops[li]))

    def sections(li, j):
        """The section holds of the pieces either side of a visit."""
        occ = clines[li]["occ"]
        before = (j - 1) % len(occ) if li in rings else j - 1
        return [occ[x] for x in (before, j) if 0 <= x < len(occ)]

    def platform_s(a, b, stop, side, dead, tram=False):
        """A train's hold on its platform track (docs 6.2): dwell and margin, a turn on a through
        platform, half a turn at a dead end (two tracks pooled), or passing."""
        if not stop:
            return PASSING_S
        if a is None or b is None or side[a] == side[b]:
            turn = TRAM_TURN_S if tram else TURN_S
            return (turn + MARGIN_S) / (2 if dead else 1)
        return DWELL_S + MARGIN_S

    def tram_only(g):
        return bool(visits[g]) and all(lines[li].get("kind") == "tram" for li, *_ in visits[g])

    def station_of(stops, tram):
        """A stopping group's station, and its platforms' length: its longest train's."""
        li, k = stops[0]
        return stations[lines[li]["stops"][k]], platform_len(max(lines[li]["cars"] for li, _ in stops), tram=tram)

    nodes, edges = [], []
    placed, reoriented = [], []
    g_chain, g_side, node_of, plat_of = {}, {}, {}, {}
    fan_up, link_edges, route_of = {}, [], {}
    arm_head, leg_edges = {}, []

    def across(e, base, perp):
        """Where an end lies across the heading, HEAD_M out from the node."""
        poly = pair_poly[e[:2]]
        p0 = poly[-1] if e[2] == 1 else poly[0]
        return float((p0 + HEAD_M * along_dir(poly, e[2] == 1) - base) @ perp)

    def lateral(run, off, base, perp):
        """Across the heading, where a junction `off` out from the node meets its ends: their mean
        `across`, scaled from HEAD_M to `off`."""
        return min(1.0, off / HEAD_M) * float(np.mean([across(e, base, perp) for e in run]))

    def chunks(xs, n):
        """xs in n runs as even as can be, in order."""
        return [xs[i * len(xs) // n:(i + 1) * len(xs) // n] for i in range(n)]

    def fan_out(g, chain, sids, ends, side, hv, perp, base, side_off):
        """T-3790: a station's junction whose side has more ends than it takes beside its platform edges
        takes them on every port it has left, neighbouring ends (in order across the heading) sharing a
        port through a fan farther out, a junction with one edge in to it."""
        for sd, jn in chain:
            es = [e for e in ends if side[e] == sd]
            q = MAX_PORTS - len(sids)
            if len(es) <= q:
                continue
            es.sort(key=lambda e: across(e, base, perp))
            sgn = 1 if sd == 1 else -1
            off_j = float((np.array(nodes[jn]["xy"]) - base) @ (sgn * hv))
            _, room = side_off(sd, math.inf)
            off_f = min(off_j + FAN_OFF, max(off_j + NUDGE, 0.7 * room))
            for i, run in enumerate(chunks(es, q)):
                if len(run) < 2:
                    continue
                p = base + sgn * off_f * hv + perp * lateral(run, off_f, base, perp)
                f = len(nodes)
                nodes.append({"xy": p.round(3).tolist(), "level": LEVEL, "station": None})
                fan_up[f] = jn
                link_edges.append((f, jn) if sd == 0 else (jn, f))
                link_hv[(f, jn) if sd == 0 else (jn, f)] = hv
                for e in run:
                    node_of[e] = f
                st["fans (station junctions over 8 ends)"] += 1

    link_hv = {}

    def fabric(g, ends, side, hv, perp, base, side_off):
        """T-3790: a plain junction with more ends than a game node takes (8): on each side, junctions of
        at most G neighbouring ends (in order across the heading), each joined to the other side's
        junctions its lines run to, by as many links as their trains need (one direct edge, then more
        through a plain node between); a lone end with one link sits on the other side's junction."""
        X = sorted((e for e in ends if side[e] == 0), key=lambda e: across(e, base, perp))
        Y = sorted((e for e in ends if side[e] == 1), key=lambda e: across(e, base, perp))
        mv = defaultdict(list)  # (x, y) -> [(li, j)]
        for li, j, a, b, stop in visits[g]:
            if a is not None and b is not None and side[a] != side[b]:
                mv[(a, b) if side[a] == 0 else (b, a)].append((li, j))

        def load(vs):
            return sum(max(clines[li]["tph"][:2]) * max([PASSING_S] + sections(li, j)) for li, j in vs) / 3600
        for G in range(FABRIC_G, 0, -1):
            A, B = chunks(X, math.ceil(len(X) / G)), chunks(Y, math.ceil(len(Y) / G))
            ai = {x: i for i, r in enumerate(A) for x in r}
            bj = {y: j for j, r in enumerate(B) for y in r}
            W = defaultdict(float)
            for (x, y), vs in mv.items():
                W[(ai[x], bj[y])] += load(vs)
            L = {p: max(1, math.ceil(w / PLAT_LOAD - 1e-9)) for p, w in W.items()}
            for sd, R in ((0, A), (1, B)):
                for k in range(len(R)):
                    mine = [p for p in L if p[sd] == k]
                    while len(R[k]) + sum(L[p] for p in mine) > MAX_PORTS and any(L[p] > 1 for p in mine):
                        L[max(mine, key=lambda p: L[p])] -= 1
            ports = [len(R[k]) + sum(n for p, n in L.items() if p[sd] == k) for sd, R in ((0, A), (1, B)) for k in range(len(R))]
            if max(ports) <= MAX_PORTS:
                break
        else:
            st["split junctions still over 8 ends"] += 1
        # a lone end with one link sits on the junction it links to
        on = {}
        for sd, R in ((0, A), (1, B)):
            for k, r in enumerate(R):
                mine = [p for p in L if p[sd] == k]
                if len(r) == 1 and len(mine) == 1 and L[mine[0]] == 1 and (1 - sd, mine[0][1 - sd]) not in on:
                    on[(sd, k)] = (1 - sd, mine[0][1 - sd])
        jn = {}
        for sd, R in ((0, A), (1, B)):
            sgn = 1 if sd == 1 else -1
            off, _ = side_off(sd, LINK_OFF)
            for k, r in enumerate(R):
                if (sd, k) in on:
                    continue
                jn[(sd, k)] = len(nodes)
                p = base + sgn * off * hv + perp * lateral(r, off, base, perp)
                nodes.append({"xy": p.round(3).tolist(), "level": LEVEL, "station": None})
        for (sd, k), host in on.items():
            jn[(sd, k)] = jn[host]
        for sd, R in ((0, A), (1, B)):
            for k, r in enumerate(R):
                for e in r:
                    node_of[e] = jn[(sd, k)]
        # each pair's moves binned over its links by load
        for (i, j), n in L.items():
            a, b = jn[(0, i)], jn[(1, j)]
            hops = [[a, b]] if a != b else [[a]]
            for x in range(1, n):
                m = len(nodes)
                p = (np.array(nodes[a]["xy"]) + np.array(nodes[b]["xy"])) / 2 + perp * NUDGE * x
                nodes.append({"xy": p.round(3).tolist(), "level": LEVEL, "station": None})
                hops.append([a, m, b])
            for h in hops:
                for u, v in zip(h, h[1:]):
                    link_edges.append((u, v))
                    link_hv[(u, v)] = hv
            bins = [0.0] * len(hops)
            for (x, y), vs in sorted(((k, v) for k, v in mv.items() if (ai[k[0]], bj[k[1]]) == (i, j)), key=lambda kv: -load(kv[1])):
                k = int(np.argmin(bins))
                bins[k] += load(vs)
                for li, jj in vs:
                    a_end = line_ends[li][jj - 1][1]
                    route_of[(li, jj)] = hops[k] if side[a_end] == 0 else hops[k][::-1]
            st["links at split junctions"] += len(hops) - (1 if a == b else 0)
        st["junctions split (over 8 ends)"] += 1
        st["nodes at split junctions"] += len(set(jn.values()))

    def colour(ends):
        """The ends in sets that lines join, each set on two sides (0, 1), and whether every line running through
        changes side. A line turning back on its own arm (the same end, or the other pair of it) can't, and needn't."""
        sets, seen, ok = [], set(), True
        for e0 in sorted(ends, key=lambda e: -len(through[e])):
            if e0 in seen:
                continue
            comp, todo = {e0: 0}, [e0]
            while todo:
                a = todo.pop()
                for b in through[a]:
                    if b not in comp:
                        comp[b] = 1 - comp[a]
                        todo.append(b)
                    elif comp[b] == comp[a] and (a[0], a[2]) != (b[0], b[2]):
                        ok = False
            seen |= comp.keys()
            sets.append(comp)
        return sets, ok

    def share(moves, side, dead, most, tram):
        """How many platform tracks the moves' trains need, at most `most`, and the one each visit takes: a move's
        lines (same ends, stopping or not) keep to one."""
        def hold_s(m, li, j):
            # the platform track, or the edge to it from the junction, which a train holds as
            # long as a section of its piece (docs 6.2), whichever is longer
            return max(platform_s(*m, side, dead, tram=tram), max(sections(li, j), default=SECTION_S))
        mload = {m: sum(max(clines[li]["tph"][:2]) * hold_s(m, li, j) for li, j in v) / 3600 for m, v in moves.items()}
        n = min(max(1, math.ceil(sum(mload.values()) / PLAT_LOAD - 1e-9)), most, len(moves))
        bins, track = [0.0] * n, {}
        for m in sorted(moves, key=lambda m: -mload[m]):
            k = int(np.argmin(bins))
            bins[k] += mload[m]
            for v in moves[m]:
                track[v] = k
        return n, track

    def lay_platforms(mid, perp, n, plat, s):
        """n platform tracks of a station side by side about mid: their nodes."""
        if n > 1:
            st["stations with more than one platform track"] += 1
            st["platform tracks added"] += n - 1
        first = len(nodes)
        for k in range(n):
            q = mid + perp * PAIR_GAP * (k - (n - 1) / 2)
            nodes.append({"xy": q.round(3).tolist(), "level": LEVEL, "station": {"platform": plat, "name": s["name"], "key": s["key"]}})
        return list(range(first, len(nodes)))

    def arms(g, ends):
        """T-8240: a junction whose arms can't lie on two sides, built arm by arm: a node on each arm's own track, and a
        track for each pair of arms with a line (a leg) and for each arm where lines end or turn back. False, with
        nothing laid, where it can't be."""
        legs = defaultdict(lambda: defaultdict(list))  # (arm, arm), or (arm,) for an end track -> its moves' visits
        for li, j, a, b, stop in visits[g]:
            if a is not None and b is not None and a != b:
                if (a[0], a[2]) == (b[0], b[2]):
                    st["junctions not built arm by arm (a line changes pair and turns)"] += 1
                    return False
                legs[tuple(sorted((a, b)))][(a, b, stop)].append((li, j))
            elif stop:
                legs[(a or b,)][(a, b, stop)].append((li, j))
        n_legs = Counter(e for k in legs for e in k)
        if max(n_legs.values(), default=0) >= MAX_PORTS:
            st["junctions not built arm by arm (over 8 ends)"] += 1
            return False
        stops, tram = gstops.get(g, []), tram_only(g)
        if stops:
            s, plat = station_of(stops, tram)
        base = np.array([pair_poly[e[:2]][0] if e[2] == 0 else pair_poly[e[:2]][-1] for e in ends]).mean(0)
        node = {}
        for e in ends:
            line = LineString(pair_poly[e[:2]][::-1] if e[2] == 1 else pair_poly[e[:2]])
            # under half the piece, so the nodes at the two ends of a short block can't cross
            off = min(plat / 2 + TURN_CLEAR if stops else LINK_OFF, 0.4 * line.length)
            if stops and off < plat / 2 + BRANCH_CLEAR:
                st["junctions inside a platform's clearance (no room)"] += 1
            u = np.subtract(line.interpolate(min(off + 10, line.length)).coords[0], line.interpolate(max(off - 10, 0)).coords[0])
            arm_head[e] = u / max(np.hypot(*u), 1e-9)
            node[e] = node_of[e] = len(nodes)
            nodes.append({"xy": np.round(line.interpolate(off).coords[0], 3).tolist(), "level": LEVEL, "station": None})
        free = {e: MAX_PORTS - 1 - n_legs[e] for e in ends}
        trains = {k: sum(max(clines[li]["tph"][:2]) for v in m.values() for li, _ in v) for k, m in legs.items()}
        for k in sorted(legs, key=lambda k: -trains[k]):  # the busiest first to the ports left
            moves, a, b = legs[k], k[0], k[-1]
            A, B = np.array(nodes[node[a]]["xy"]), np.array(nodes[node[b]]["xy"])
            if a != b and not any(stop for _, _, stop in moves):
                leg_edges.append((node[a], node[b], -arm_head[a], arm_head[b], None))
                for (p, q, _), vs in moves.items():
                    route_of.update({v: [node[p], node[q]] for v in vs})
                continue
            if a == b:
                # the platform past the room its trains turn in, as at any line end
                more = TURN_CLEAR if any((li, line_stops[li][j]) in farther for v in moves.values() for li, j in v) else 0
                h = -arm_head[a]
                mid = A + (plat + TURN_CLEAR + more) * h
            else:
                h = (B - A) / max(np.hypot(*(B - A)), 1e-9)
                mid = 0.25 * A + 0.5 * base + 0.25 * B
            n, track = share(moves, {a: 0, b: 1}, a == b, 1 + min(free[a], free[b]), tram)
            for e in k:
                free[e] -= n - 1
            perp = np.array([-h[1], h[0]])
            while any(np.hypot(*(mid - q)) < NUDGE for q in placed):
                mid = mid + 8.0 * perp
            sids = lay_platforms(mid, perp, n, plat, s)
            placed.extend(np.array(nodes[sid]["xy"]) for sid in sids)
            for i, sid in enumerate(sids):
                beside = [f"a{sids[0]}", i] if n > 1 else None
                leg_edges.append((node[a], sid, -arm_head[a], h, beside))
                if a != b:
                    leg_edges.append((sid, node[b], h, arm_head[b], beside))
            plat_of.update({v: sids[i] for v, i in track.items()})
        g_chain[g] = ([], [])
        # each arm a side of its own; `arm_head` has the headings
        g_side[g] = (None, {e: i for i, e in enumerate(ends)})
        by_arms.append(s["name"] if stops else "a junction")
        return True

    def sided(g, ends):
        """A group laid on two sides of one heading: the heading, each end's side, whether the lines set a side over the
        geometry, `side_off`, and where it has stops its platforms and how far out its junction on each side stands."""
        us = [out_dir(e) for e in ends]
        h0 = math.atan2(us[0][1], us[0][0])
        v = sum((1 if math.cos(math.atan2(u[1], u[0]) - h0) >= 0 else -1) * u for u in us)
        h = math.atan2(v[1], v[0])
        hv = np.array([math.cos(h), math.sin(h)])
        geo = {e: (1 if float(u @ hv) > 0 else 0) for e, u in zip(ends, us)}
        # a line runs through: the two ends it passes between are on opposite sides, whatever the
        # end geometry says (a node joining cut points apart can point an end backwards); geometry
        # picks only which way round each connected set lies
        side = {}
        for comp in coloured[g][0]:
            agree = sum(1 for e, c in comp.items() if geo[e] == c)
            flip = agree * 2 < len(comp)
            for e, c in comp.items():
                side[e] = (1 - c) if flip else c
        turned = any(side[e] != geo[e] for e in ends)
        if turned:
            v = sum((1 if side[e] == 1 else -1) * u for e, u in zip(ends, us))
            if np.hypot(*v) > 1e-9:
                h = math.atan2(v[1], v[0])
                hv = np.array([math.cos(h), math.sin(h)])
        base = np.array([pair_poly[e[:2]][0] if e[2] == 0 else pair_poly[e[:2]][-1] for e in ends]).mean(0)

        def side_off(sd, most):
            """How far along the heading a junction on side sd stands: short of the next node that side
            (a junction beyond it would take its edges back in a hairpin), at most `most`."""
            sgn = 1 if sd == 1 else -1
            far = [float((pair_poly[e[:2]][-1 if e[2] == 0 else 0] - base) @ (sgn * hv)) for e in ends if side[e] == sd]
            room = min([f for f in far if f > 1.0], default=math.inf)
            return min(most, max(0.4 * room, JUNCTION_MIN)), room
        per_side = [sum(1 for e in ends if side[e] == s) for s in (0, 1)]
        s = SimpleNamespace(hv=hv, side=side, turned=turned, base=base, side_off=side_off, per_side=per_side, off={})
        stops = gstops.get(g, [])
        if stops:
            tram = tram_only(g)
            s.station, s.plat = station_of(stops, tram)
            # platform tracks: as many as the trains need (a terminus fed by one pair, London
            # Bridge's through lines), each a station node side by side with a junction each side
            dead = min(per_side) == 0
            moves = defaultdict(list)
            for li, j, a, b, stop in visits[g]:
                moves[(a, b, stop)].append((li, j))
            # T-3790: a side with more ends than a junction takes beside one platform edge shares half the
            # junction's ports through fans (`fan_out`), leaving the other half for platforms
            per_port = [p if p < MAX_PORTS else MAX_PORTS // 2 for p in per_side]
            s.n_plat, s.track = share(moves, side, dead, max(1, MAX_PORTS - max(per_port)), tram)
            s.reach = platform_reach(s.plat, dead)
            # past the platform
            s.off = {sd: side_off(sd, s.reach + TURN_CLEAR)[0] for sd in (0, 1) if per_side[sd] > 1 or (s.n_plat > 1 and per_side[sd] > 0)}
        return s

    by_arms = []
    coloured = {g: colour(ends) for g, ends in groups.items()}
    two_sided = {g: sided(g, ends) for g, ends in groups.items()}

    def past_an_end(g, ends):
        """Whether a junction of a stop would stand past the other end of a piece it joins: `side_off` measures ahead only,
        and a short piece can turn aside."""
        s = two_sided[g]
        return any(s.side[e] in s.off and LineString(pair_poly[e[:2]]).length < s.off[s.side[e]] for e in ends)

    # the groups to build arm by arm: those two sides can't hold, and any with a pair beside one of their arms. A
    # station at the junction's middle has a heading between its arms', which would swing its pair across the others
    at_end = defaultdict(set)
    for g, ends in groups.items():
        for pid, _, end in ends:
            at_end[(pid, end)].add(g)
    armed, todo = set(), [g for g, ends in groups.items() if not coloured[g][1] or past_an_end(g, ends)]
    while todo:
        g = todo.pop()
        if g not in armed:
            armed.add(g)
            todo += [h for pid, _, end in groups[g] for h in at_end[(pid, end)]]
    for g, ends in groups.items():
        if g in armed and arms(g, ends):
            continue
        if not coloured[g][1]:
            st["through moves that cannot all be on opposite sides"] += 1
        two = two_sided[g]
        hv, side, base, per_side, side_off = two.hv, two.side, two.base, two.per_side, two.side_off
        if two.turned:
            st["groups with a side set by the lines over the geometry"] += 1
            reoriented.append(g)
        while any(np.hypot(*(base - q)) < NUDGE for q in placed):
            base = base + 8.0 * np.array([-hv[1], hv[0]])
        placed.append(base)
        perp = np.array([-hv[1], hv[0]])
        if g in gstops:
            sids = lay_platforms(base, perp, two.n_plat, two.plat, two.station)
            plat_of.update({v: sids[k] for v, k in two.track.items()})
            sid = sids[0]
            chain = []
            for sd, off in two.off.items():
                if off < two.reach + BRANCH_CLEAR:
                    st["junctions inside a platform's clearance (no room)"] += 1
                q = base + (1 if sd == 1 else -1) * off * hv
                chain.append((sd, len(nodes)))
                nodes.append({"xy": q.round(3).tolist(), "level": LEVEL, "station": None})
            for e in ends:
                j = next((n for sd, n in chain if sd == side[e]), sid)
                node_of[e] = j
            g_chain[g] = (chain, sids)
            fan_out(g, chain, sids, ends, side, hv, perp, base, side_off)
        elif len(ends) <= MAX_PORTS or min(per_side) == 0:
            nid = len(nodes)
            nodes.append({"xy": base.round(3).tolist(), "level": LEVEL, "station": None})
            for e in ends:
                node_of[e] = nid
            g_chain[g] = ([], [])
            if len(ends) > MAX_PORTS:
                st["nodes over 8 ends"] += 1
        else:
            fabric(g, ends, side, hv, perp, base, side_off)
            g_chain[g] = ([], [])
        g_side[g] = (hv, side)

    for li in rings:
        plat_of[(li, len(line_ends[li]))] = plat_of[(li, 0)]

    # docs/architecture.md, "Real networks": the two junctions of a piece with no room between them are one. Before
    # anything measures from a node or lays an edge. A fan's node stays, since `fan_up` says which way round it is passed
    same, short = {}, set()
    links, own, head = defaultdict(list), {}, {}  # junctions short pieces join; each one's heading; the joined one's
    degree = Counter(node_of.values())
    degree.update(j for chain, sids in g_chain.values() for _, j in chain for _ in sids)
    degree.update(n for link in link_edges for n in link)
    degree.update(n for leg in leg_edges for n in leg[:2])

    def joined(n):
        while n in same:
            n = same[n]
        return n

    def leaves(e):
        """The heading at the node a piece's end is on, and which way along it the piece leaves."""
        if e in arm_head:
            return arm_head[e], 1
        hv, side = g_side[find(e)]
        return hv, 1 if side[e] == 1 else -1

    for key, poly in pair_poly.items():
        ends = [node_of[(*key, end)] for end in (0, 1)]
        if ends[0] == ends[1] or any(n in fan_up or nodes[n]["station"] for n in ends):
            continue
        p, q = (np.array(nodes[n]["xy"]) for n in ends)
        line = LineString(poly)
        # farther apart than the piece is long, they are something built beside it and not its two ends, unless there is no
        # room for two however short it is
        if np.hypot(*(q - p)) >= max(line.length, NUDGE) or abs(line.project(Point(q)) - line.project(Point(p))) >= NUDGE:
            continue
        a, b = (joined(n) for n in ends)
        if a != b:
            # this piece's two ends go with it
            if degree[a] + degree[b] - 2 > MAX_PORTS:
                st["junctions on a short piece left apart (over 8 ends)"] += 1
                continue
            same[b] = a
            degree[a] += degree[b]
            st["junctions joined on a short piece"] += 1
        degree[a] -= 2
        short.add(key)
        (own[ends[0]], d0), (own[ends[1]], d1) = (leaves((*key, end)) for end in (0, 1))
        # the piece leaves its two junctions opposite ways, which says how their headings' signs agree however far
        # the track bends
        links[ends[0]].append((ends[1], -d0 * d1))
        links[ends[1]].append((ends[0], -d0 * d1))
    if same:
        # the joined node stands midway, and the others leave the list: `realsave` builds every node it is given
        members = defaultdict(list)
        for n in range(len(nodes)):
            members[joined(n)].append(n)
        new = {}
        for i, (root, ns) in enumerate(members.items()):
            nodes[root]["xy"] = np.mean([nodes[n]["xy"] for n in ns], 0).round(3).tolist()
            new.update({n: i for n in ns})
        nodes = [nodes[root] for root in members]
        # a joined junction has one heading, the mean of those it joins: the game refuses a node with two
        for root, ns in members.items():
            if len(ns) > 1:
                sign, todo = {root: 1}, [root]
                while todo:
                    n = todo.pop()
                    for m, s in links[n]:
                        if m not in sign:
                            sign[m] = sign[n] * s
                            todo.append(m)
                v = sum(sign[n] * own[n] for n in ns)
                head[new[root]] = v / max(np.hypot(*v), 1e-9)
        node_of = {e: new[n] for e, n in node_of.items()}
        plat_of = {v: new[n] for v, n in plat_of.items()}
        g_chain = {g: ([(sd, new[j]) for sd, j in chain], [new[s] for s in sids]) for g, (chain, sids) in g_chain.items()}
        fan_up = {new[f]: new[j] for f, j in fan_up.items()}
        link_hv = {(new[a], new[b]): h for (a, b), h in link_hv.items()}
        link_edges = [(new[a], new[b]) for a, b in link_edges if new[a] != new[b]]
        leg_edges = [(new[a], new[b], *rest) for a, b, *rest in leg_edges if new[a] != new[b]]
        route_of = {v: [new[n] for n in r] for v, r in route_of.items()}

    def one_sided(g):
        return len(set(g_side[g][1].values())) == 1

    # line ends short of room to turn, moved out before any edge is laid: an edge's leads start at its nodes. All are
    # measured before any moves: the two ends of a line of two stops share the room between them, so each moves by half
    moved_ends = []
    for g, (chain, sids) in g_chain.items():
        if not sids or not one_sided(g):
            continue
        hv, side = g_side[g]
        e = groups[g][0]
        inward = hv if side[e] == 1 else -hv
        at = np.array(nodes[sids[0]]["xy"])
        shared = False
        if chain:
            free = float((np.array(nodes[chain[0][1]]["xy"]) - at) @ inward)
        else:
            far = (e[0], e[1], 1 - e[2])
            b = nodes[node_of[far]]
            line = LineString(pair_poly[e[:2]])
            free = abs(line.project(Point(b["xy"])) - line.project(Point(at)))
            if b["station"]:
                shared = one_sided(find(far))
                free -= platform_reach(b["station"]["platform"], shared)
        want = TURN_CLEAR - (free - platform_reach(nodes[sids[0]]["station"]["platform"], True))
        by = (want / 2 if shared else want) if want >= 1.0 else 0.0
        # A bend can leave too little usable track even after sharing out the measured shortfall.
        if farther and not farther.isdisjoint(gstops[g]):
            by += TURN_CLEAR
        if by:
            moved_ends.append((sids, at, by * inward))
    for sids, _, by in moved_ends:
        for n in sids:
            nodes[n]["xy"] = (np.array(nodes[n]["xy"]) - by).round(3).tolist()
    moved_ends = [{"nodes": sids, "m": round(float(np.hypot(*by)), 1), "from": at.tolist()} for sids, at, by in moved_ends]
    st["line ends moved out"] = len(moved_ends)

    def add_edge(a, b, ha, da, hb, db, poly, stray=math.inf):
        """An edge a to b leaving a along da * ha and b along db * hb, the polyline between. A lead stops where it would
        stand `stray` further off the polyline than its node does."""
        def at_node(n, h, d):
            """The node's own heading where it has one, taken the same way along."""
            if n not in head:
                return h, d
            return head[n], d if h @ head[n] >= 0 else -d
        (ha, da), (hb, db) = at_node(a, ha, da), at_node(b, hb, db)
        A, B =np.array(nodes[a]["xy"]), np.array(nodes[b]["xy"])
        lead, line = min(np.hypot(*(B - A)) / 4, LEAD_MAX), LineString(poly)

        def kept(P, u):
            if stray == math.inf or lead <= LEAD_MIN:
                return lead
            off, good = line.distance(Point(P)) + stray, LEAD_MIN
            for x in (*np.arange(LEAD_MIN + 5, lead, 5), lead):
                if line.distance(Point(P + x * u)) > off:
                    break
                good = x
            return good
        lead_a, lead_b = kept(A, da * ha), kept(B, db * hb)
        la, lb = A +lead_a * da * ha, B + lead_b * db * hb
        seg = np.hypot(*np.diff(poly, axis=0).T)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        # how far along the piece each lead ends: a node moved out past the piece's end takes nothing off it
        lo = (A - poly[0]) @ (da * ha) + lead_a + 10
        hi = cum[-1] - ((B - poly[-1]) @ (db * hb) + lead_b + 10)
        inner = [p for p in poly[(cum > lo) & (cum < hi)]]
        # points that would turn the track sharply off a lead (a node away from the piece's end, a short piece) go: the trace
        # would fit them with the tightest curve and trains crawl. The cut stays within LEAD_CUT of them: where nothing that
        # near turns gently, the gentlest is next and the bends past it stay
        def trim(pts, node, lead, far):
            u = (lead - node) / max(np.hypot(*(lead - node)), 1e-9)
            best, most = 0, -2.0
            for k, p in enumerate([*pts, far]):
                w, cut = p - lead, LineString([lead, p])
                if any(cut.distance(Point(q)) > LEAD_CUT for q in pts[:k]):
                    break
                n = np.hypot(*w)
                turn = float(u @ w) / n if n > 1e-6 else -1.0
                if turn > most:
                    best, most = k, turn
                if turn >= LEAD_TURN_COS:
                    break
            return pts[best:]
        inner = trim(inner, A, la, lb)
        while len(inner) > 1 and np.hypot(*(inner[1] - inner[0])) < 1.0:
            inner.pop(0)
        inner = trim(inner[::-1], B, lb, la)[::-1]
        inner = np.array(inner).reshape(-1, 2)
        edges.append({"a": a, "b": b, "lead_a": la.round(3).tolist(), "lead_b": lb.round(3).tolist(), "line": inner.round(2).tolist()})
        return len(edges) - 1

    # a station's own edges: junction to platform to junction; platforms side by side get leads
    # along the heading, so their edges leave the junction straight and swing out to the platform
    conn = {}
    for gi, (g, (chain, sids)) in enumerate(g_chain.items()):
        hv = g_side[g][0]
        for k, sid in enumerate(sids):
            for sd, j in chain:
                a, b = (j, sid) if sd == 0 else (sid, j)
                if len(sids) == 1 and j not in head:  # a joined junction is off the straight, so it needs leads
                    conn[(a, b)] = len(edges)
                    edges.append({"a": a, "b": b, "lead_a": None, "lead_b": None, "line": []})
                else:
                    A, B = np.array(nodes[a]["xy"]), np.array(nodes[b]["xy"])
                    conn[(a, b)] = add_edge(a, b, hv, 1, hv, -1, np.array([A, B]))
                    if len(sids) > 1:
                        edges[conn[(a, b)]]["beside"] = [f"s{gi}", k]
    # T-3790: fans and split junctions' links, each from the node behind along the heading to the one ahead
    for a, b in link_edges:
        conn[(a, b)] = add_edge(a, b, link_hv[(a, b)], 1, link_hv[(a, b)], -1, np.array([nodes[a]["xy"], nodes[b]["xy"]], float))
    for a, b, ha, hb, beside in leg_edges:  # both headings the way the edge runs
        conn[(a, b)] = add_edge(a, b, ha, 1, hb, -1, np.array([nodes[a]["xy"], nodes[b]["xy"]], float))
        if beside:
            edges[conn[(a, b)]]["beside"] = beside

    piece_edge = {}
    for (pid, k), poly in pair_poly.items():
        ea, eb = (pid, k, 0), (pid, k, 1)
        a, b = node_of[ea], node_of[eb]
        (ha, da), (hb, db) = leaves(ea), leaves(eb)
        if (pid, k) in short:
            piece_edge[(pid, k)] = []  # lines pass from the edge before to the edge after
            continue
        if a != b:
            piece_edge[(pid, k)] = [add_edge(a, b, ha, da, hb, db, poly, LEAD_STRAY if ea in arm_head or eb in arm_head else math.inf)]
            continue
        # both ends on one node (a loop, or a line turning back onto it): a plain node halfway
        st["pieces through a node at their middle"] += 1
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(poly, axis=0).T))])
        i = int(np.searchsorted(cum, cum[-1] / 2))
        i = min(max(i, 1), len(poly) - 2) if len(poly) >= 3 else 1
        mid = poly[i] if len(poly) >= 3 else poly.mean(0)
        u = (poly[min(i + 1, len(poly) - 1)] - poly[max(i - 1, 0)])
        hm = u / max(np.hypot(*u), 1e-9)
        m = len(nodes)
        nodes.append({"xy": np.asarray(mid).round(3).tolist(), "level": LEVEL, "station": None})
        e1 = add_edge(a, m, ha, da, hm, -1, poly[:i + 1])
        e2 = add_edge(m, b, hm, 1, hb, db, poly[i:])
        piece_edge[(pid, k)] = [e1, e2]
    for (pid, k), es in piece_edge.items():
        if pieces[pid]["pairs"] > 1:
            for e in es:
                edges[e]["beside"] = [f"p{pid}", k]

    def hop(u, v, out):
        """The station edge from node u to node v, if they differ."""
        if u is None or v is None or u == v:
            return
        out.append(conn[(u, v)] << 1 if (u, v) in conn else conn[(v, u)] << 1 | 1)

    out_lines, reversals = [], []
    for li, L in enumerate(clines):
        ends, matched = line_ends[li], line_stops[li]
        if not ends or len(matched) < 2 or any((pid, k) not in piece_edge for pid, _, k in L["path"]):
            st["lines left out"] += 1
            out_lines.append(None)
            continue
        n_path = len(ends)
        if 0 not in matched or n_path not in matched:
            st["lines whose path runs past an end stop"] += 1
        path, stops = [], []
        for j in range(n_path + 1):
            here = j in matched
            arrive = node_of[ends[j - 1][1]] if j > 0 else None
            leave = node_of[ends[j][0]] if j < n_path else None
            # in from a fan to its junction, and out again after (T-3790)
            fan_in, fan_out_to = arrive, leave
            arrive, leave = fan_up.get(arrive, arrive), fan_up.get(leave, leave)
            hop(fan_in, arrive, path)
            sid = plat_of.get((li, j))
            if here:
                if sid is None:
                    st["stops on a node with no station"] += 1
                else:
                    if not stops or stops[-1] != sid:
                        stops.append(sid)
            if 0 < j < n_path or j == 0 and li in rings:
                a_end, b_end = ends[j - 1][1], ends[j][0]
                sd = g_side[find(a_end)][1]
                if sd[a_end] == sd[b_end]:
                    nm = nodes[sid]["station"]["name"] if sid is not None else "a junction"
                    reversals.append(f"{lines[li]['feed']} {lines[li]['name']} (line {li}) at {nm}{'' if here else ', not a stop'}")
                    if not here:
                        st["turns back at a node it does not stop at"] += 1
            if sid is not None and (here or arrive != leave):
                hop(arrive, sid, path)
                hop(sid, leave, path)
            elif (li, j) in route_of:
                r = route_of[(li, j)]
                for u, v in zip(r, r[1:]):
                    hop(u, v, path)
            hop(leave, fan_out_to, path)
            if j < n_path:
                pid, d, k = L["path"][j]
                es = piece_edge[(pid, k)]
                path += [e << 1 | (0 if d == 1 else 1) for e in (es if d == 1 else es[::-1])]
        out_lines.append({"index": li, "stops": stops, "path": path, "tph": L["tph"]})
    n_ends = Counter(n for e in edges for n in (e["a"], e["b"]))
    over = sum(1 for k in n_ends.values() if k > MAX_PORTS)
    if over:  # their edges past the 8th are refused, and lines over them don't run
        st["nodes still over 8 ends"] = over
    st.update({"nodes": len(nodes), "stations": sum(1 for n in nodes if n["station"]), "edges": len(edges),
               "lines": sum(1 for l in out_lines if l)})
    st["partway reversals"] = len(reversals)
    for g in reoriented:
        chain, sids = g_chain[g]
        n = nodes[sids[0] if sids else node_of[groups[g][0]]]
        names = sorted({lines[li]["name"] for li, _ in gstops.get(g, [])})
        print(f"  sides set by the lines: {n['station']['name'] if n['station'] else 'junction'} at {n['xy']} {names}")
    if by_arms:
        st["junctions built arm by arm"] = len(by_arms)
        print("  arm by arm:", ", ".join(by_arms))
    print("model:", dict(st))
    for r in reversals:
        print("  reverses:", r)
    return {"nodes": nodes, "edges": edges, "lines": out_lines, "stats": dict(st), "reversals": reversals, "moved_ends": moved_ends}
