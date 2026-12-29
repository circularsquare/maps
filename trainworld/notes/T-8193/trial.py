"""The trial of T-8193's order rule: realauto.cut as it is, and the same cut with the plan's rules patched in, on noritetsu's local tables.
Writes c74/<id>.json. Reading and offline only. python trainworld/notes/T-8193/trial.py part parts [city ...]   (cities split over processes)
The pattern for landing 1: `roles`, `names`, `route_line` with `Walk` and `improve`, `add_ends`. Delete this folder when landing 1 has landed."""
import collections, json, math, os, re, sys, time, unicodedata
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, "trainworld/pipeline"); sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import inspect, realauto as R
D = "artifacts/trainworld/scratch/t8193"
NEAR, BACK, STRAIGHT = 300.0, 300.0, 1.3

def passes(p, P):
    """Every place along chain P (metres) that passes within NEAR of p, as (distance, arc)."""
    A, B = P[:-1], P[1:]; d = B - A; L = np.hypot(*d.T); cum = np.r_[0, np.cumsum(L)]
    t = np.clip(((p - A) * d).sum(1) / np.maximum(L * L, 1e-9), 0, 1)
    dist = np.hypot(*(A + d * t[:, None] - p).T); arc = cum[:-1] + t * L
    if dist.min() > NEAR: return [], float(dist.min())
    ok = np.where(dist <= min(NEAR, dist.min() + 60))[0]; out = []
    for i in ok:
        if out and arc[i] - out[-1][-1][1] < 400: out[-1].append((dist[i], arc[i]))
        else: out.append([(dist[i], arc[i])])
    return [min(g) for g in out], float(dist.min())

def forward(ps):
    at = -1e9
    for q in ps:
        nxt = [a for _, a in q if a >= at - BACK]
        if not nxt: return False
        at = max(at, min(nxt))
    return True

def improve(D, s):
    """Open path s made shorter by reversing runs and moving runs of 1-3 stops, till neither helps."""
    n = len(D); Z = np.zeros((n + 1, n + 1)); Z[:n, :n] = D; s = np.array(s); cost = lambda o: float(D[o[:-1], o[1:]].sum()); c = cost(s)
    while True:
        e = np.r_[n, s, n]; i, j = np.triu_indices(n, 1); i, j = i + 1, j + 1
        g = Z[e[i - 1], e[j]] + Z[e[i], e[j + 1]] - Z[e[i - 1], e[i]] - Z[e[j], e[j + 1]]; b = int(g.argmin())
        if g[b] < -1: s = np.r_[s[:i[b] - 1], s[i[b] - 1:j[b]][::-1], s[j[b]:]]; c += g[b]; continue
        best = (-1.0, None)
        for w in (1, 2, 3):
            for a in range(n - w + 1):
                r = np.r_[s[:a], s[a + w:]]; x = s[a:a + w]; er = np.r_[n, r, n]; out = Z[e[a], x[0]] + Z[x[-1], e[a + w + 1]] - Z[e[a], e[a + w + 1]]
                for y in (x, x[::-1]):
                    v = Z[er[:-1], y[0]] + Z[y[-1], er[1:]] - Z[er[:-1], er[1:]] - out; q = int(v.argmin())
                    if v[q] < best[0]: best = (v[q], np.r_[r[:q], y, r[q:]])
        if best[1] is None: return cost(s), [int(x) for x in s]
        s = best[1]
def shortest(D, seed):
    far = np.unravel_index(np.argmax(D), D.shape); return min((improve(D, o) for o in (list(seed), list(np.argsort(D[far[0]])))), key=lambda x: x[0])
M = 111195.0; LOG = []; WAYS = {}; INACTIVE = ("disused", "proposed", "construction", "abandoned"); RAIL = ("stop", "station", "halt", "tram_stop")
fold = lambda s: re.sub(r"[^\w]+", " ", "".join(c for c in unicodedata.normalize("NFKD", s or "").casefold() if not unicodedata.combining(c))).strip()
def active(tg): return not any(tg.get(f"{x}:railway") or tg.get(x) for x in INACTIVE) and tg.get("railway") not in INACTIVE and not R.UNOPENED.search(tg.get("name", "") + " " + tg.get("name:en", ""))
def modes(tg):
    m = {x for x in R._ONTRACK_KINDS if tg.get(x) == "yes"}
    if tg.get("station") in R._ONTRACK_KINDS: m.add(tg["station"])
    if tg.get("railway") == "tram_stop": m.add("tram")
    return m
def same_kind(tg, route):
    m = modes(tg)
    if tg.get("railway") not in RAIL: return False
    if not m: return route != "tram"
    return route in m or (route in ("tram", "light_rail") and bool(m & {"tram", "light_rail"}))

NOT_TRACK = re.compile(r"^platform|inactive|depot|yard|siding", re.I)
def roles(rels, stops):
    """1a: a route's stops are every station it lists, once, whatever the role: the stop-role node where there is one."""
    out = {}; served = set(); spots = collections.defaultdict(list)
    fixed = {}; rail = collections.defaultdict(list)
    for tg, *ll in stops.values():
        if tg.get("name") and tg.get("railway") in RAIL and active(tg): rail[fold(tg["name"])].append((tg, ll[:2]))
    def rail_platform(tg, nm, ll, route):  # the node is a rail one, or its station is
        if tg.get("railway") == "platform" or tg.get("railway") in RAIL or modes(tg): return True
        return any(same_kind(x, route) and R.metres(ll, p) < R.PLACE_M for x, p in rail[nm])
    for rid, (t, ms) in rels.items():
        if t.get("type") == "route" and t.get("route") in R.KINDS and any(ty == "w" and role not in ("", "forward", "backward") for ty, _, role in ms):
            m2 = [(ty, q, "" if ty == "w" and role not in ("", "forward", "backward") and not NOT_TRACK.search(role) and q in WAYS else role) for ty, q, role in ms]
            if m2 != ms: fixed[rid] = (t, m2); LOG.append(("track role", rid, dict(collections.Counter(r for ty, q, r in ms if ty == "w" and r not in ("", "forward", "backward") and q in WAYS))))
    rels = {**rels, **fixed}
    for rid, (t, ms) in rels.items():
        if t.get("type") == "route" and t.get("route") in R.KINDS:
            for ty, q, role in ms:
                if ty == "n" and role.startswith(("stop", "platform")) and q in stops:
                    served.add(fold(stops[q][0].get("name"))); spots[t["route"], round(stops[q][1], 2), round(stops[q][2], 2)].append(stops[q][1:3])
    def calls(kind, ll):  # another route of this kind stops within 200 m
        return any(R.metres(ll, p) < 200 for dx in (-1, 0, 1) for dy in (-1, 0, 1) for p in spots.get((kind, round(round(ll[0], 2) + dx / 100, 2), round(round(ll[1], 2) + dy / 100, 2)), []))
    for rid, (t, ms) in rels.items():
        if t.get("type") != "route" or t.get("route") not in R.KINDS: continue
        has = [q for ty, q, role in ms if ty == "n" and role.startswith("stop")]; plat = [q for ty, q, role in ms if ty == "n" and role.startswith("platform")]
        if not any(ty == "n" and role in ("", "station") for ty, _, role in ms) and not (has and plat): continue
        first = has or plat; give = "stop" if has or not plat else "platform"; at = [(fold(stops[q][0].get("name")), stops[q][1:3]) for q in first if q in stops]; new = []; got = []; gp = []
        for ty, q, role in ms:
            blank = role in ("", "station"); extra = bool(has) and role.startswith("platform")
            if ty == "n" and (blank or extra) and q in stops:
                tg = stops[q][0]; nm = fold(tg.get("name")); ll = stops[q][1:3]
                ok = bool(nm) and active(tg) and (rail_platform(tg, nm, ll, t["route"]) if extra else tg.get("railway") in RAIL)
                if extra and bool(nm) and active(tg) and not ok: LOG.append(("1a not rail", rid, tg.get("name"), {k: v for k, v in tg.items() if not k.startswith("name")}))
                twin = any((R.metres(ll, p) < R.PLACE_M and (n == nm or not n or n in nm or nm in n)) or (extra and R.metres(ll, p) < 60) for n, p in at)
                if ok and not twin: at.append((nm, ll)); (gp if extra else got).append(q); role = give
                elif extra: role = ""
            new.append((ty, q, role))
        if not got and not gp: continue
        if len(first) < 2:
            label = " ".join(str(x) for x in [t.get("name:en") or t.get("name"), t.get("ref"), t.get("service")]); names_ = {n for n, _ in at}; fresh = {n for n, ll in at if n not in served and not calls(t["route"], ll)}
            if len(names_) < 3 or R.SKIPS_STOPS.search(label) or not fresh: LOG.append(("1a kept out", rid, label[:80], len(names_), len(fresh))); continue
        out[rid] = (t, new); LOG.append(("1a", rid, [stops[q][0]["name"] for q in got], len(has), len(plat), give, [stops[q][0]["name"] for q in gp]))
    return {**rels, **out}

def names(rels, keep, stops, nodes, cc):
    """1e: names for unnamed stops; (new stops, ids that go)."""
    ids = np.array(list(stops)); ll = np.array([stops[q][1:3] for q in stops], float); new = {}; gone = set(); kind = {}
    for rid in keep:
        for ty, q, role in rels[rid][1]:
            if ty == "n" and q in nodes and role.startswith(("stop", "platform")) and not (q in stops and stops[q][0].get("name")): kind.setdefault(q, []).append((rels[rid][0]["route"], rid))
    for q, rr in kind.items():
        route = rr[0][0]; lon, lat = nodes[q]; d = np.hypot((ll[:, 0] - lon) * math.cos(math.radians(lat)), ll[:, 1] - lat) * M; w = np.where(d <= 250)[0]; w = w[np.argsort(d[w])]
        street = route in ("tram", "light_rail"); c = [(d[i], stops[int(ids[i])][0]) for i in w if stops[int(ids[i])][0].get("name")]
        hit = next((x for x in c if same_kind(x[1], route) and x[0] <= (100 if street else 250)), None) or (None if street else next(iter(c), None))
        if hit: new[q] = ({**(stops[q][0] if q in stops else {}), **{a: b for a, b in hit[1].items() if a.startswith("name")}}, lon, lat); LOG.append(("1e", rr[0][1], route, q, hit[1]["name"], round(float(hit[0]))))
        elif street: gone.add(q); LOG.append(("1e gone", rr[0][1], route, q, len(rr)))
        else: gone.add(q); LOG.append(("1e BLANK", rr[0][1], route, q, [round(lat, 4), round(lon, 4)]))
    return new, gone

class Walk:
    def __init__(s, wl, pts, XY):
        ids = {}; ed = []
        for w in wl:
            w = [int(x) for x in w if int(x) in XY]
            for a, b in zip(w, w[1:]): ed.append((ids.setdefault(a, len(ids)), ids.setdefault(b, len(ids))))
        s.ok = bool(ed)
        if not ed: return
        s.C = np.array([XY[a] for a in ids]); E = np.array(ed); A, B = s.C[E[:, 0]], s.C[E[:, 1]]; d = B - A; L = np.maximum(np.hypot(*d.T), .01); s.n = n = len(ids); I, J, W, s.off = list(E[:, 0]), list(E[:, 1]), list(L), []
        for m, p in enumerate(pts):
            t = np.clip(((p - A) * d).sum(1) / (L * L), 0, 1); dist = np.hypot(*(A + d * t[:, None] - p).T); i = int(dist.argmin()); s.off.append(float(dist[i]))
            if dist[i] <= NEAR:
                for q in np.where(dist <= dist[i] + 25)[0]: I += [n + m] * 2; J += list(E[q]); W += [t[q] * L[q] + .1, (1 - t[q]) * L[q] + .1]
        G = coo_matrix((W, (I, J)), shape=(n + len(pts),) * 2).tocsr()
        DD, s.pred = dijkstra(G, directed=False, indices=np.arange(n, n + len(pts)), return_predecessors=True); s.P = np.array(pts); S = np.hypot(s.P[:, None, 0] - s.P[None, :, 0], s.P[:, None, 1] - s.P[None, :, 1]); s.G = DD[:, n:]; s.S = S; s.D = np.where(s.G <= np.maximum(2.5 * S, 2000), s.G, STRAIGHT * S)
    def line(s, o):
        out = []
        for a, b in zip(o, o[1:]):
            path = []; v = s.n + b
            while v >= 0 and v != s.n + a: path.append(v); v = s.pred[a][v]
            path = path[::-1] if v == s.n + a and s.G[a, b] <= max(2.5 * s.S[a, b], 2000) else [s.n + b]
            out += [s.P[a]] * (not out) + [s.C[v] if v < s.n else s.P[v - s.n] for v in path]
        return out

def route_line(rid, t, wl, tw, stops, xy_of, k, stop_tags):
    """1b, 1c: (line, stops in order, whether they changed, ring)."""
    f = np.array([k * M, M]); q = R.chain(wl, xy_of, k); nm = lambda i: stop_tags(stops[i][0]).get("name"); full = len(wl) == len(tw)
    gaps = sum(not {int(a[0]), int(a[-1])} & {int(b[0]), int(b[-1])} for a, b in zip(wl, wl[1:])); back = None; pts = [np.array(ll) * f for _, ll in stops]; N0 = len(stops); say = []
    if len(q) < 2 or N0 < 2: return q, stops, False, False, gaps
    whole = gaps == 0
    if whole:
        back = R.retrace_half(q, k)
        if back and all(passes(p, np.array(back) * f)[0] for p in pts): q = back; say.append("retrace")
        else:
            back = None; ps0 = [passes(p, np.array(q) * f)[0] for p in pts]
            if all(ps0) and forward(ps0): return q, stops, False, R.metres(q[0], q[-1]) < 300, gaps
    closed = whole and not back and R.metres(q[0], q[-1]) < 300
    closing = not back and N0 > 4 and nm(0) and nm(0) == nm(N0 - 1) and R.metres(stops[0][1], stops[-1][1]) < R.PLACE_M
    idx = list(range(N0 - 1 if closing else N0)); once = []
    for i in idx:
        if not (nm(i) and any(nm(j) == nm(i) and math.dist(pts[i], pts[j]) < R.PLACE_M for j in once)): once.append(i)
    P = np.array(q) * f; ps = {i: passes(pts[i], P) for i in once} if whole else None; T = float(np.hypot(*np.diff(P, axis=0).T).sum())
    def result(o, line=None, ring=False, why=""):
        o2 = o + ([N0 - 1] if closing and ring else []); ch = o2 != list(range(N0))
        if ch or say: LOG.append(("1b", rid, why, say, [nm(i) or "?" for i in range(N0)], [nm(i) or "?" for i in o2], f"{len(wl)}/{len(tw)}", gaps, ring))
        return (line or q), [stops[i] for i in o2], ch, ring, gaps
    if closed:
        seq = [ps[i][0] for i in once if ps[i][0]]
        turn = lambda s: any(forward([[(x[0], x[1] + (T if x[1] < cut else 0)) for x in g] for g in s]) for cut in [g[0][1] - 1 for g in s] or [0])
        if turn(seq) or turn(seq[::-1]): LOG.append(("ring", rid, "as listed", closing)); return q, stops, False, True, gaps
        if len(once) < 80:
            on = [i for i in once if ps[i][0]]; a = {i: min(ps[i][0])[1] for i in on}; so = sorted(on, key=lambda i: (a[i] - a[on[0]]) % T)
            if sum((a[y] - a[x]) % T > T / 2 for x, y in zip(on, on[1:])) > len(on) / 2: so = so[:1] + so[:0:-1]
            return result(so, ring=True, why="ring reordered")
        return q, stops, False, True, gaps
    off = {i: (0 if ps[i][0] else ps[i][1]) for i in once} if whole else None
    if whole and len(once) > 1:
        end = {i for i in once if off[i] and off[i] <= 1500 and min(math.dist(pts[i], P[0]), math.dist(pts[i], P[-1])) <= off[i] + 5}
        far = [i for i in once if off[i] > NEAR and i not in end]
        if full and far and len(far) <= 0.1 * len(once): say.append(("off", [(nm(i), round(off[i])) for i in far])); once = [i for i in once if i not in far]
        seq = [ps[i][0] for i in once if ps[i][0]]
        if len(once) < 3 or (all(ps[i][0] or i in end for i in once) and (forward(seq) or forward(seq[::-1]))): return result(once, why="forward")
    if whole and full:
        far = [i for i in once if off[i] > 1000 and i not in end]
        if full and far and len(far) < len(once) / 3: say.append(("off", [(nm(i), round(off[i])) for i in far])); once = [i for i in once if i not in far]
        ar = R._arcs([(0, stops[i][1]) for i in once], q, k)[0]; a = {i: x[1] for i, x in zip(once, ar)}; so = sorted(once, key=a.get)
        if sum(a[y] < a[x] for x, y in zip(once, once[1:])) > (len(once) - 1) / 2: so = so[::-1]
        seq = [ps[i][0] for i in once if ps[i][0]]
        span = lambda o: sum(math.dist(pts[x], pts[y]) for x, y in zip(o, o[1:]))
        return result(so if span(once) - span(so) > 600 and not (forward(seq) or forward(seq[::-1])) else once, why="along the line")
    need = {int(x) for w in wl for x in w}; XY = {x: np.array(v) * f for x in need if (v := xy_of(x))}; w = Walk(wl, [pts[i] for i in once], XY)
    if not w.ok or len(once) > 300: LOG.append(("too long", rid, len(once))); return q, stops, False, False, gaps
    kp = list(range(len(once))); far = [i for i in kp if w.off[i] > 1000]
    if full and far and len(far) < len(once) / 3: say.append(("off", [(nm(once[i]), round(w.off[i])) for i in far])); kp = [i for i in kp if i not in far]
    D2 = w.D[np.ix_(kp, kp)]; m = len(kp); s = list(range(m)); L = sum(D2[i, i + 1] for i in range(m - 1)); ring = False
    if m >= 3:
        c0 = R._arcs([(0, stops[once[i]][1]) for i in kp], q, k)[0]; B, s2 = min(shortest(D2, range(m)), shortest(D2, sorted(range(m), key=lambda i: c0[i][1])), key=lambda x: x[0]); SE = math.dist(pts[once[kp[s2[0]]]], pts[once[kp[s2[-1]]]])
        ring = m > 3 and (w.G[kp[s2[0]], kp[s2[-1]]] < .5 * B or SE < .28 * B)
        LOG.append(("ends", rid, round(float(SE / B), 3), round(float(min(w.G[kp[s2[0]], kp[s2[-1]]] / B, 9)), 3), round(float(L / B), 3)))
        if ring: LOG.append(("ring", rid, "gapped", round(float(L)), round(float(B)), round(SE), closing))
        elif L - B > 600 and L > 1.08 * B:
            s = s2; pos = {x: i for i, x in enumerate(s)}
            if sum(pos[i + 1] < pos[i] for i in range(m - 1)) > (m - 1) / 2: s = s[::-1]
            say.append((round(float(L)), round(float(B))))
    o = [kp[i] for i in s]; ln = w.line(o); return result([once[i] for i in o], [tuple(p / f) for p in ln] if len(ln) > 1 else None, ring, "walked" if not whole else "not forward")

def serves(t, mts, tg):
    m = {x for x in R._ONTRACK_KINDS if tg.get(x) == "yes"} | ({"subway"} if tg.get("station") == "subway" else set())
    if m and t.get("route") not in m or tg.get("railway") not in ("stop", "station", "halt") or not tg.get("name") or not active(tg): return False
    mine = {x.get(a) for x in [t, *mts] for a in ("network", "operator", "name", "name:en")} - {None, ""}; own = {tg.get("network"), tg.get("operator")} - {None, ""}
    return not (own and mine and not own & mine) and not (tg.get("railway") == "station" and not m and t.get("route") == "subway")

LINE = [None]
def add_ends(rid, t, mts, wl, q, sts, gaps, stops, arr, k, inside, xy_of):
    """1d."""
    if t.get("route") not in R.ADD_KINDS or len(sts) < 2: return sts, False
    if gaps == 0: tips = [q[0], q[-1]]
    else:
        al = collections.Counter(int(x) for w in wl for x in set(map(int, w))); tips = [p for w in wl for x in (int(w[0]), int(w[-1])) if al[x] == 1 and (p := xy_of(x))]
    A, B = sts[0][1], sts[-1][1]; best = {}; ids, ll = arr
    label = " ".join(str(x) for x in [t.get("name:en") or t.get("name"), t.get("ref"), t.get("service"), *(m.get("name:en") or m.get("name") for m in mts)])
    said = fold(" ".join(str(t.get(a, "")) for a in ("name", "name:en", "from", "from:en", "to", "to:en"))); g = [R.metres(a[1], b[1]) for a, b in zip(sts, sts[1:])]
    express = bool(R.SKIPS_STOPS.search(label)) or (sum(g) / len(g) > 10000 and t.get("service") not in ("commuter", "regional"))
    for p in tips:
        if min(R.metres(p, s[1]) for s in sts) < 1000: continue
        near = min(sts, key=lambda s: R.metres(p, s[1])); e = 0 if near is sts[0] else 1 if near is sts[-1] else None
        if e is None or R.metres(p, (B, A)[e]) <= R.metres(A, B): continue
        d = np.hypot((ll[:, 0] - p[0]) * k, ll[:, 1] - p[1]) * M
        for i in np.where(d <= 400)[0][np.argsort(d[d <= 400])]:
            r = int(ids[i]); tg = stops[r][0]
            if express and not any(fold(tg.get(a)) and fold(tg.get(a)) in said for a in ("name", "name:en")): LOG.append(("1d express", rid, tg.get("name"))) if serves(t, mts, tg) else None; continue
            if serves(t, mts, tg) and inside(stops[r][1:3]) and min(R.metres(stops[r][1:3], s[1]) for s in sts) > 1000:
                g = R.metres(p, (A, B)[e])
                if e not in best or g > best[e][0]: best[e] = (g, r, tg["name"], round(float(d[i])))
                break
    for e, (g, r, n, dd) in best.items():
        x = (r, tuple(stops[r][1:3])); sts = [x, *sts] if e == 0 else [*sts, x]; LOG.append(("1d", rid, n, round(g), dd))
    if not best and tips: LOG.append(("1d none", rid, [round(min(R.metres(p, s[1]) for s in sts)) for p in tips][:4]))
    if best and gaps:  # the walked line goes on to the added end
        f = np.array([k * M, M]); W2 = Walk(wl, [np.array(p) * f for _, p in sts], {x: np.array(v) * f for x in {int(x) for w in wl for x in w} if (v := xy_of(x))})
        if W2.ok: LINE[0] = [tuple(p / f) for p in W2.line(list(range(len(sts))))]
    return sts, bool(best)

def new_tidy(stops, q, k, cands=(), stop_tags=None, inside=lambda ll: True, train=False, limit=True):
    """tidy_stops with only its adding of stops left: order and track are settled."""
    src = NT.get("f")
    return src(stops, q, k, cands, stop_tags, inside, train, limit)
NT = {}
s = inspect.getsource(R.tidy_stops); a = s.index("    if len(stops) < 4:"); b = s.index("    ids = [stops[i][0] for i in idx]"); c = s.index("    # after the adding:"); e = s.index("    return (ids if changed else None), added")
s = s[:a] + "    if len(stops) < 2 or RING[0]:\n        return None, 0\n    ar, total = _arcs(stops, q, k)\n    idx = list(range(len(stops)))\n    changed = False\n" + s[b:c] + s[e:]
RING = [False]; env = R.__dict__; env2 = dict(env); env2["RING"] = RING; exec(s, env2); tidy2 = env2["tidy_stops"]

_rd = inspect.getsource(R.route_drop); assert _rd.count('kind in ("light_rail", "monorail")') == 1; exec(_rd.replace('kind in ("light_rail", "monorail")', 'kind != "tram"'), env)
_ts = inspect.getsource(R.track_stops); _a = '        if modes and t.get("route") not in modes:\n'; assert _ts.count(_a) == 1
exec(_ts.replace(_a, '        if tg.get("railway") not in ("stop", "halt") and t.get("route") not in modes:\n            continue\n' + _a), env)
cs = inspect.getsource(R.cut)
def sub(a, b):
    global cs
    assert cs.count(a) == 1, (cs.count(a), a); cs = cs.replace(a, b)
sub("    boundary = realnet.boundary(pack)\n", "    boundary = realnet.boundary(pack)\n    rels = X.roles(rels, stops)\n")
sub("    stops = {**stops, **renamed}\n", "    stops = {**stops, **renamed}\n    _new, _gone = X.names(rels, keep, stops, nodes, cc)\n    stops = {**stops, **_new}\n    rels = {**rels, **{r: (rels[r][0], [m for m in rels[r][1] if not (m[0] == 'n' and m[1] in _gone)]) for r in keep}}\n")
sub("    stop_ids = np.array(sorted(stops), dtype=np.int64)\n", "    stop_ids = np.array(sorted(stops), dtype=np.int64)\n    _arr = (np.array(list(stops)), np.array([stops[r][1:3] for r in stops], float))\n    rings = {}\n")
sub("        q = chain(wl, xy_of, k)\n", "        listed_stops = [(r, nodes[r]) for ty, r, role in ms if ty == 'n' and r in nodes and role.startswith('stop')]\n        q, listed_stops, _ch, rings[rid], _g = X.route_line(rid, t, wl, track_ways(ms), listed_stops, xy_of, k, stop_tags)\n        if len(q) >= 2 and not rings[rid]:\n            listed_stops, _e = X.add_ends(rid, t, [rels[m][0] for m in masters.get(rid, [])], wl, q, listed_stops, _g, stops, _arr, k, in_pack, xy_of)\n            _ch = _ch or _e\n            q, X.LINE[0] = X.LINE[0] or q, None\n            for _r, _ll in listed_stops:\n                nodes.setdefault(_r, _ll)\n")
i = cs.index("            listed_stops = [(r, nodes[r]) for ty, r, role in ms"); j = cs.index("\n", i); cs = cs[:i] + "            X.RING[0] = rings[rid]" + cs[j:]
sub("            pending[rid] = (q, cands, listed_stops, fixed, n_add)\n", "            if _ch and not fixed:\n                fixed = [r for r, _ in listed_stops]\n            pending[rid] = (q, cands, listed_stops, fixed, n_add)\n")
sub("        if more:\n", "        X.RING[0] = rings[rid]\n        if more:\n")
env3 = dict(env); env3["X"] = sys.modules[__name__]; env3["tidy_stops"] = tidy2; exec(cs, env3); new_cut = env3["cut"]

def lines(d, places=None):
    el = d["elements"]; node = {e["id"]: e["tags"].get("name") or "?" for e in el if e["type"] == "node"}; at = {e["id"]: (e["lon"], e["lat"]) for e in el if e["type"] == "node"}; out = {}
    for e in el:
        if e["type"] == "relation" and e["tags"].get("type") != "route_master":
            o = []; p = []
            for m in [m for m in e["members"] if m["role"].startswith("stop")] or e["members"]:
                n = node[m["ref"]]
                if not (o and o[-1] == n and n != "?"): o.append(n); p.append(at[m["ref"]])
            if places is not None: places[e["id"]] = p
            out[e["id"]] = [e["tags"].get("route"), e["tags"].get("ref"), e["tags"].get("name"), o]
    return out
def old_of(c, *a):
    p = f"{D}/c74/base_{c}.json"
    if not os.path.exists(p):
        o = R.cut(c, *a); json.dump({"lines": lines(o), "drop": o["realauto"]["dropped_routes"], "side": R.running_side(o)}, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    return json.load(open(p, encoding="utf-8"))
def main():
    part, parts = int(sys.argv[1]), int(sys.argv[2]); reg = R.registry()
    ids = sys.argv[3:] or sorted({c["id"] for c in R.listed()} | {f[4:-5] for f in os.listdir("artifacts/trainworld/scratch/cities40/realnet") if re.fullmatch(r"osm_\w{3}\.json", f)})
    by = collections.defaultdict(list)
    for c in ids: by[R.region_of(c, reg)].append(c)
    todo = sorted(by.items(), key=lambda x: -len(x[1]))[part::parts]; t0 = time.time(); n = 0; tot = sum(len(v) for _, v in todo)
    for cc, cs_ in todo:
        try: rels, stops, ways = R.load_region(cc); lk = R.coords(cc)
        except Exception as ex: print("NO TABLES", cc, cs_, ex, flush=True); continue
        memo = {}
        def xy(nid):
            nid = int(nid)
            if nid not in memo:
                j = int(np.searchsorted(lk[0], nid)); memo[nid] = (float(lk[1][j]), float(lk[2][j])) if j < len(lk[0]) and lk[0][j] == nid else None
            return memo[nid]
        for c in cs_:
            if os.path.exists(f"{D}/c74/{c}.json"): continue
            WAYS.clear(); WAYS.update(dict.fromkeys(ways))
            old = old_of(c, rels, stops, ways, xy); LOG.clear(); new = new_cut(c, rels, stops, ways, xy); a, b = {int(x): y for x, y in old['lines'].items()}, lines(new, pl := {})
            json.dump({"city": c, "old": a, "new": b, "xy": pl, "log": LOG, "drop_old": old["drop"], "drop_new": new["realauto"]["dropped_routes"], "side": [old["side"], R.running_side(new)]}, open(f"{D}/c74/{c}.json", "w", encoding="utf-8"), ensure_ascii=False, default=str)
            n += 1; print(f"{c}: {len(a)} -> {len(b)} relations, {sum(a[r][3] != b[r][3] for r in a if r in b)} changed; {n}/{tot}, {time.time() - t0:.0f} s", flush=True)
if __name__ == "__main__": sys.modules["X"] = sys.modules["__main__"]; main()
