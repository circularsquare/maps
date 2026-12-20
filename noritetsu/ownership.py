"""ONE OWNER FOR EVERY PIECE OF TRACK, and what every section of every line runs over.

Anita, 2026-10-01: no double counting. Every piece of track belongs to exactly one line, for
crediting only: what a ride completes, a line's percentage, the country and operator totals.
Rides are still entered on any service over any path; this only decides what they credit.

    foot, report = ownership.run(region, lines, geoms, route_users, stations, log)

WHO OWNS A DRAWN WAY (the ways build_tiles draws), in this order:

  1. A register line, by geometry: register_way_lines' test (at least WAY_MIN_FRAC of the way
     within WAY_BUFFER_M of the line, kind family agreeing). The way's own name naming a
     candidate settles it; then a candidate whose high-speed flag agrees with the way's
     highspeed tag is preferred, though a disagreeing one is no longer excluded when it is the
     only line there; then the nearest at the way's midpoint; candidates within EXACT_TIE_M of
     each other are measured again by mean distance along the whole way, and only a true tie
     (two register lines drawn over the same rails) falls to the fixed rule below. Tram, light
     rail and subway may own each other's ways on the same rails (SAME_RAILS_M), never for a
     guided line: Lausanne's m1 is light_rail on the ground and "subway" in the register.
     In Japan (OPERATOR_TAG_REGIONS), where that would be another operator's line, a register
     line of the operator the way's tag names, within THROAT_M and not disagreeing on high
     speed, takes it instead (here and at a station throat): JR East's tracks at 品川 and 新橋
     had gone to Keikyu and the Shinkansen, whose N02 lines were drawn nearer than JR's own.
  2. Station throats: a way no register line passed for, used only by operating patterns
     (OSM lines whose route ways are mostly register track), lying mostly within THROAT_M of a
     register line of its kind, goes to the nearest such line. Likewise a way only named
     trains run over (a Shinkansen tunnel N02 draws 65-106 m off), when they run mostly over
     register track, and only onto a line whose high-speed flag agrees, measured along the
     whole line, that the way's own name names or that owns a way touching it (2026-12-07).
  3. The register line an OSM twin was merged into, where that twin's relation used the way.
  4. One OSM line, not a named train, whose route relation uses the way, by the fixed rule.
  5. Nobody: only named trains run there, nothing does, or the way lies abroad: the
     neighbour's. Abroad is outside the country's outline in dist/regions.json AND on another
     country's land (abroad_mask, 2026-10-05): that outline is simplified to ~2 km and a coast
     leaves out the water a tunnel crosses, so PATH under Greenwich Village and the Hudson,
     New York's East River tunnels and Athens' coastal trams had been owned by nobody.
  Then A LINE'S TWO DIRECTIONS ARE ONE TRACK (Anita, 2026-10-05): a way no register line owns,
  paired with the other direction's track of a line that runs one way on it and back on the
  other (directional_pairs: the line's own relations are the evidence, never closeness
  alone), takes its pair's owner: the register line owning the pair, else the fixed rule
  over the lines on both tracks.

THE FIXED RULE, for shared track no register decides: the lowest line ref by natural sort
("2" < "10" < "A3"), empty refs last, then the name, then the line id.

SINGLE-TRACK COMPANIONS. A register can list the two tracks or tubes of one route as two
lines: the Ceneri base tunnel is CBT Est and CBT Ovest, and stretches of the Gotthard line
have their left track as a km-line of its own ("Brunnen - Sisikon (Gleis links)"). An OSM
section follows one track, so each of those could only be completed by trains mapped over
that one track, which in practice is never. So where a single-track register line runs beside
another register line between two points on it, with no OSM route over it that does not also
run over the other, its ways go to the other line (between two such lines that are each
other's companion, the fixed rule picks the owner). It then owns nothing, drops out of the
lists, and riding either track credits the line that stays. Logged per country.

THE FOOTPRINT of a section is what riding it credits: a list of [owner section, from, to, a,
b], the stretch from..to along the owner section (fractions of its length, `to < from` when
it runs the other way) that the stretch a..b of this section lies on. An OSM section is cut
from the very ways of its route relation, so each of its segments is found on its way by node
ids, no buffer. The way's owner says which line; the way's pieces (PIECE_M long) are
projected once onto that line's nearest section within OWNER_SEC_M, which says which section
and where. A register section owns itself whole, except where it lies on rails another
register line owns (two lines drawn over one pair of tracks, Belgium's 161 and 161A at
Genval): that stretch is the other line's, strictly, and logged.

WHAT EACH SECTION OWNS is not shipped: it is the union of the footprints of its own line's
sections onto it (the app works it out as each country loads). Lengths and fractions along a
section are measured the way the app's sliceLine measures them, on a flat projection scaled
at the section's first point.
"""
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import LineString, Polygon

ROOT = Path(__file__).resolve().parent
R = 20037508.34 / 180.0

PIECE_M = 50.0            # a way is projected onto its owner in pieces this long
OWNER_SEC_M = 160.0       # a piece maps onto its owner line's nearest section within this
SNAP_M = 3.0              # a section segment found on no way by node ids: nearest drawn way
EXACT_TIE_M = 0.5         # register candidates this close are a tie, measured again
TIE_M = 8.0               # register lines this close to a way are "on its rails" (losers)
SAME_RAILS_M = 8.0
OWN_TRAMLIKE = {"tram", "light_rail", "subway"}
THROAT_M, THROAT_SHARE, PATTERN_REG_SHARE = 150.0, 0.6, 0.6
NAMED_NEAR_M = 65.0       # a way named for a register line of its operator goes to it within this (jp)
ABROAD_M = 150.0
WATER_REACH_DEG = 0.3     # a way over water goes with the nearest land within this (abroad_mask)
# A line's two directions (directional_pairs): the other direction's track lies within PAIR_M
# of at least PAIR_SHARE of a way, travelled the other way (cosine below -PAIR_COS).
PAIR_M, PAIR_SHARE, PAIR_COS = 25.0, 0.5, 0.7
# Countries whose ways' operator tags name the company that owns the line, as the register's
# operator does: there the tag picks between two operators' register lines (see run()).
OPERATOR_TAG_REGIONS = {"jp"}
JUMP_M = 100.0            # a footprint run breaks where the owner position jumps this far
LOST_MIN_KM = 0.05        # a register section loses a stretch to another only from this long
# Single-track companions
COMP_M, COMP_SHARE, COMP_TRACKS, COMP_LEN, COMP_FAR_M = 250.0, 0.4, 1.4, 1.5, 600.0
DECLARED_FAR_M = 3500.0   # a register-declared companion's pieces project this far (us)


# ---------------------------------------------------------------- small helpers

def natkey(s):
    return tuple((0, int(p)) if p.isdigit() else (1, p.lower())
                 for p in re.findall(r"\d+|\D+", s or ""))


def op_key(s):
    """An operator as compared between a way's tag and a register line: case and spacing out."""
    return re.sub(r"\s+", " ", (s or "").strip()).casefold()


def owner_key(line):
    """The fixed rule: lowest ref by natural sort, empty refs last, then name, then id."""
    ref = (line.get("ref") or "").strip()
    return (ref == "", natkey(ref), line.get("name") or "", line["id"])


def merc(lon, lat):
    lat = np.clip(np.asarray(lat, dtype=np.float64), -85.05, 85.05)
    return np.column_stack([np.asarray(lon, dtype=np.float64) * R,
                            np.log(np.tan((90 + lat) * np.pi / 360)) / (np.pi / 180) * R])


def scale_at(lat):
    """Web Mercator metres per true metre at a latitude."""
    return 1.0 / max(math.cos(math.radians(float(lat))), 0.05)


def merge(iv, tol=0.0):
    """Union of [lo, hi] intervals, closing gaps up to tol."""
    iv = sorted([float(a), float(b)] for a, b in iv)
    if not iv:
        return []
    out = [iv[0]]
    for lo, hi in iv[1:]:
        if lo <= out[-1][1] + tol:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return out


def app_tol(km):
    """The app's gap closing: 150 m, capped at 10% of the section."""
    return min(0.15 / km, 0.1) if km > 0 else 0.0


def inside(iv, x):
    for lo, hi in iv:
        if lo <= x <= hi:
            return True
    return False


def seg_hash(lo, hi):
    lo = lo.astype(np.uint64)
    hi = hi.astype(np.uint64)
    with np.errstate(over="ignore"):
        h = lo * np.uint64(0x9E3779B97F4A7C15)
        h = (h ^ (h >> np.uint64(29))) + hi * np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(32)
    return h


# ---------------------------------------------------------------- sections

class Sec:
    """One section's geometry, in Web Mercator for projecting and in the app's own metric for
    the fractions written out."""
    __slots__ = ("gid", "li", "lid", "reg", "service", "closed", "km", "ll", "geom", "cm",
                 "ca", "sc", "ids")

    def __init__(self, gid, li, line, km, pts, closed):
        self.gid, self.li, self.lid = gid, li, line["id"]
        self.reg = line.get("src", "osm") != "osm"
        self.service = bool(line.get("service"))
        self.closed = closed
        self.km = km
        ll = np.asarray([[p[0], p[1]] for p in pts], dtype=np.float64)
        self.ll = ll
        xy = merc(ll[:, 0], ll[:, 1])
        self.geom = LineString(xy)
        d = np.hypot(*(xy[1:] - xy[:-1]).T)
        self.cm = np.concatenate([[0.0], np.cumsum(d)])
        kx = math.cos(math.radians(ll[0, 1]))
        da = np.hypot((ll[1:, 0] - ll[:-1, 0]) * kx, ll[1:, 1] - ll[:-1, 1])
        ca = np.concatenate([[0.0], np.cumsum(da)])
        self.ca = ca / ca[-1] if ca[-1] > 0 else np.linspace(0, 1, len(ca))
        self.sc = scale_at(ll[:, 1].mean())
        # build_model.Pts: the OSM node id of each point, -1 where a border cut made one up.
        ids = getattr(pts, "ids", None)
        self.ids = None if ids is None else np.asarray(ids, dtype=np.int64)

    def frac(self, d):
        """Mercator distance along the section -> the app's fraction of its length."""
        d = np.nan_to_num(np.asarray(d, dtype=np.float64), nan=0.0)
        n = len(self.cm)
        if n < 2 or self.cm[-1] <= 0:
            return np.zeros_like(d)
        i = np.clip(np.searchsorted(self.cm, d, side="right") - 1, 0, n - 2)
        seg = self.cm[i + 1] - self.cm[i]
        t = np.where(seg > 0, (d - self.cm[i]) / np.where(seg > 0, seg, 1), 0.0)
        return np.clip(self.ca[i] + np.clip(t, 0, 1) * (self.ca[i + 1] - self.ca[i]), 0, 1)


# ---------------------------------------------------------------- the step

def run(region, lines, geoms, route_users, stations, log, state=None, built_regions=None,
        variants=None):
    from build_model import kind_family, norm_line_name, way_line_names, WAY_MIN_FRAC
    import time
    t_start = time.time()

    def say(msg):
        log(f"own: [{time.time() - t_start:5.1f}s] {msg}")

    byid = {l["id"]: l for l in lines}
    lidx = {l["id"]: i for i, l in enumerate(lines)}
    okey = {l["id"]: owner_key(l) for l in lines}

    # -------------------------------------------------- sections
    secs = {}
    sec_hs = {}                          # section -> its line's high-speed flag there, or None
    by_line = defaultdict(list)
    for li, l in enumerate(lines):
        shut = set(l.get("closed") or [])
        g = geoms.get(l["id"], {})
        for a, b, km, gid in l["sections"]:
            pts = g.get(f"{a}|{b}")
            if not pts or len(pts) < 2:
                continue
            s = Sec(gid, li, l, km, pts, f"{a}|{b}" in shut)
            sec_hs[gid] = (l.get("highspeed_sections") or {}).get(f"{a}|{b}", l.get("highspeed"))
            secs[gid] = s
            if not s.closed:
                by_line[li].append(gid)
    say(f"{len(secs)} sections with geometry")
    rsec = [g for g, s in secs.items() if s.reg and not s.closed]
    rtree = STRtree([secs[g].geom for g in rsec]) if rsec else None
    n_gid = 1 + max((sec[3] for l in lines for sec in l["sections"]), default=-1)
    sec_km = np.ones(n_gid + 1)          # the extra slot answers for -1
    sec_reg = np.zeros(n_gid + 1, dtype=bool)
    for g, s in secs.items():
        sec_km[g] = s.km
        sec_reg[g] = s.reg
    line_segs = {}

    def segs_of(li):
        """Every segment of line li's running sections, indexed: an STRtree of short pieces
        answers a nearest query in log time where whole sections, thousands of vertices
        long, made each distance a walk along them."""
        if li not in line_segs:
            gs = by_line.get(li, [])
            if not gs:
                line_segs[li] = None
                return None
            p0, p1, sg, c0, c1, prv, nxt = [], [], [], [], [], [], []
            for g in gs:
                s = secs[g]
                xy = np.asarray(s.geom.coords)
                m = len(xy) - 1
                p0.append(xy[:-1])
                p1.append(xy[1:])
                sg.append(np.full(m, g, dtype=np.int64))
                c0.append(s.ca[:-1])
                c1.append(s.ca[1:])
                ok = np.ones(m, dtype=bool)
                ok[0] = False
                prv.append(ok)
                ok = np.ones(m, dtype=bool)
                ok[-1] = False
                nxt.append(ok)
            p0, p1 = np.concatenate(p0), np.concatenate(p1)
            tree = STRtree(shapely.linestrings(np.stack([p0, p1], axis=1)))
            line_segs[li] = (tree, p0, p1, np.concatenate(sg), np.concatenate(c0),
                             np.concatenate(c1), np.concatenate(prv), np.concatenate(nxt))
        return line_segs[li]

    def onto(P, k, p0, p1, c0, c1):
        """Points P projected onto segments k: (distance, fraction along the section)."""
        d = p1[k] - p0[k]
        L2 = (d * d).sum(axis=1)
        t = np.clip(((P - p0[k]) * d).sum(axis=1) / np.where(L2 > 0, L2, 1), 0, 1)
        q = p0[k] + d * t[:, None]
        return np.hypot(*(P - q).T), c0[k] + t * (c1[k] - c0[k])

    def project(li, A, B, sc, radius_m):
        """Pieces A->B (Mercator) onto the nearest running section of line li within
        radius_m (true metres, scalar or per piece): (section gid or -1, from, to)."""
        n = len(A)
        sec = np.full(n, -1, dtype=np.int64)
        f0, f1 = np.zeros(n), np.zeros(n)
        got = segs_of(li) if n else None
        if got is None:
            return sec, f0, f1
        tree, p0, p1, sg, c0, c1, prv, nxt = got
        pad = np.broadcast_to(np.asarray(radius_m, dtype=np.float64) * sc, (n,))
        mids = shapely.points((A + B) / 2)
        (pi, si), d = tree.query_nearest(mids, max_distance=float(pad.max()),
                                         return_distance=True, all_matches=False)
        keep = d <= pad[pi]
        pi, si = pi[keep], si[keep]
        sec[pi] = sg[si]
        # Each end onto the segment the middle found, or the one before or after it on the
        # same section where the piece runs round a bend.
        for P, f in ((A[pi], f0), (B[pi], f1)):
            best_d, best_f = onto(P, si, p0, p1, c0, c1)
            for step, ok in ((-1, prv[si]), (1, nxt[si])):
                k = np.where(ok, si + step, si)
                dd, ff = onto(P, k, p0, p1, c0, c1)
                better = ok & (dd < best_d)
                best_d = np.where(better, dd, best_d)
                best_f = np.where(better, ff, best_f)
            f[pi] = best_f
        return sec, f0, f1

    # -------------------------------------------------- drawn ways
    if state is None:
        state = drawn_ways(region)
    ways, cid, cx, cy = state["ways"], state["cid"], state["cx"], state["cy"]
    wids = state["wids"]
    nW = len(wids)
    # All ways at once: one lookup of every node, then cut back into ways.
    raw = [np.asarray(ways[wid][1], dtype=np.int64) for wid in wids]
    cnt = np.array([len(r) for r in raw], dtype=np.int64)
    alln = np.concatenate(raw) if raw else np.zeros(0, np.int64)
    del raw
    pos = np.searchsorted(cid, alln)
    np.clip(pos, 0, cid.size - 1, out=pos)
    ok = cid[pos] == alln
    way_of = np.repeat(np.arange(nW), cnt)[ok]
    alln, pos = alln[ok], pos[ok]
    lon, lat = cx[pos] / 1e7, cy[pos] / 1e7
    allxy = merc(lon, lat)
    cnt = np.bincount(way_of, minlength=nW)
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int64)
    W_sc = 1.0 / np.maximum(np.cos(np.radians(
        np.bincount(way_of, weights=lat, minlength=nW) / np.maximum(cnt, 1))), 0.05)
    same = way_of[1:] == way_of[:-1] if alln.size else np.zeros(0, bool)
    si = np.flatnonzero(same)                    # segment i joins point i and i + 1
    seg_u, seg_v, seg_w = alln[si], alln[si + 1], way_of[si]
    seg_a, seg_b = allxy[si], allxy[si + 1]
    S = int(si.size)
    seg_true = np.hypot(*(seg_b - seg_a).T) / W_sc[seg_w] if S else np.zeros(0)
    W_len = np.bincount(seg_w, weights=seg_true, minlength=nW) if S else np.zeros(nW)
    off = np.concatenate([[0], np.cumsum(np.bincount(seg_w, minlength=nW))]).astype(np.int64)
    W_nodes = [alln[start[j]:start[j] + cnt[j]] for j in range(nW)]
    W_kind = state["wkind"]
    W_hs, W_names, W_alias, W_tracks, W_op, W_layer = [], [], [], [], [], []
    for wid in wids:
        tags = ways[wid][0]
        W_layer.append(str(tags.get("layer") or "0").strip())
        W_hs.append(tags.get("highspeed") == "yes")
        W_op.append(op_key(tags.get("operator")))
        W_names.append(way_line_names(region, tags))
        W_alias.append(way_line_names(region, tags, only_aliases=True))
        try:
            W_tracks.append(min(4, max(1, int(str(tags.get("tracks", "1")).split(";")[0]))))
        except ValueError:
            W_tracks.append(1)
    W_geo = state.get("wgeo") or [LineString(allxy[start[j]:start[j] + cnt[j]])
                                  for j in range(nW)]
    wtree = STRtree(W_geo)
    widx = {wid: j for j, wid in enumerate(wids)}

    # Every drawn way's segments, by the unordered pair of node ids at their ends.
    s_lo, s_hi = np.minimum(seg_u, seg_v), np.maximum(seg_u, seg_v)
    s_key = seg_hash(s_lo, s_hi)
    order = np.argsort(s_key, kind="stable")
    k_sorted = s_key[order]

    def find_segs(u, v):
        lo, hi = np.minimum(u, v), np.maximum(u, v)
        key = seg_hash(lo, hi)
        p = np.searchsorted(k_sorted, key)
        p = np.clip(p, 0, max(S - 1, 0))
        if S == 0:
            return np.full(len(u), -1, dtype=np.int64)
        s = order[p]
        hit = (k_sorted[p] == key) & (s_lo[s] == lo) & (s_hi[s] == hi)
        return np.where(hit, s, -1)
    say(f"{nW} drawn ways, {S} segments indexed by node ids")

    # -------------------------------------------------- 1. register lines, by geometry
    reg_lines = [l for l in lines if l.get("src", "osm") != "osm"]
    # THE WAY'S OWN OPERATOR FIRST. A way whose owner would be another operator's register
    # line goes to a register line of the operator its tag names, where one lies along it
    # within THROAT_M, of its kind, not disagreeing on high speed. N02 draws one line per
    # route, so at 品川 Keikyu's 本線 lay 11-45 m from JR East's 山手線 ways and JR East's 東海道線
    # 54-65 m off, and a Yamanote ride credited Keikyu; at 新橋 the Tokaido Shinkansen took 18.
    # A preference, never a refusal: OSM tags JR East's 東海道線 south of 品川 as JR Central's
    # (wrongly), and 新京成線's track as 京成's since the 2025 merger, and refusing on the tag
    # took both from their own lines.
    # Japan only (OPERATOR_TAG_REGIONS). Tried everywhere 2026-10-02 with tools/ab.py: China tags
    # each way with the railway bureau whose territory it is in and its lines carry one bureau,
    # so lines lost track to other lines at bureau borders (沪昆线 to 焦柳线 at 怀化); Spain's
    # Adif / Adif AV split is the build's, OSM says "Adif", so high-speed track went to the
    # conventional 520 at Ciudad Real; Switzerland writes MGB where the register says MGI.
    reg_ops = ({op_key(l.get("operator")) for l in reg_lines} - {""}
               if region in OPERATOR_TAG_REGIONS else set())

    def foreign(j, l):
        lop = op_key(l.get("operator"))
        return W_op[j] in reg_ops and lop != "" and lop != W_op[j]

    def own_op_line(j):
        if W_op[j] not in reg_ops or rtree is None:
            return None
        sc = W_sc[j]
        w = W_geo[j]
        mid = w.interpolate(0.5, normalized=True)
        best = None
        for i in rtree.query(w.buffer(THROAT_M * sc, quad_segs=2)):
            s = secs[rsec[i]]
            l = lines[s.li]
            if op_key(l.get("operator")) != W_op[j]:
                continue
            if kind_family(l["kind"]) != kind_family(W_kind[j]):
                continue
            hs = sec_hs.get(s.gid)
            if hs is not None and bool(hs) != W_hs[j]:
                continue
            share = (w.intersection(s.geom.buffer(THROAT_M * sc, quad_segs=2)).length
                     / max(w.length, 1e-9))
            dd = s.geom.distance(mid)
            if share >= THROAT_SHARE and (best is None or dd < best[0]):
                best = (dd, s.li)
        return best[1] if best else None
    n_own_op = 0
    skey_gid = {}
    for l in reg_lines:
        shut = set(l.get("closed") or [])
        for a, b, km, gid in l["sections"]:
            if f"{a}|{b}" not in shut and gid in secs:
                skey_gid[(l["id"], f"{a}|{b}")] = gid
    near = defaultdict(float)          # (j, line id) -> share of the way inside the buffer
    dist = {}                          # (j, line id) -> (metres, nearest section key)
    for (lid, skey), beside in (state.get("sec_ways") or {}).items():
        if (lid, skey) not in skey_gid:
            continue                   # dropped as unridden, or not running
        for j, got, dj in beside:
            near[(j, lid)] += got / max(W_geo[j].length, 1e-9)
            if dj < dist.get((j, lid), (math.inf,))[0]:
                dist[(j, lid)] = (dj, skey)
    cand = defaultdict(dict)
    for (j, lid), f in near.items():
        if f < WAY_MIN_FRAC:
            continue
        l = byid[lid]
        fam, wf = kind_family(l["kind"]), kind_family(W_kind[j])
        dj, skey = dist[(j, lid)]
        cross = False
        if wf != fam:
            if not ({wf, fam} <= OWN_TRAMLIKE and not l.get("guided") and dj <= SAME_RAILS_M):
                continue
            cross = True
        flag = (l.get("highspeed_sections") or {}).get(skey, l.get("highspeed"))
        hsm = None if flag is None else (bool(flag) == W_hs[j])
        key = norm_line_name(l["name"], l.get("operator", ""))
        cand[j][lid] = (dj, key in W_names[j], hsm, cross)

    reg_secs_of = defaultdict(list)
    for gid, s in secs.items():
        if s.reg and not s.closed:
            reg_secs_of[s.lid].append(s.geom)

    def mean_dist(j, lid):
        w = W_geo[j]
        n = max(2, min(60, int(w.length / W_sc[j] / 10)))
        pts = shapely.points(shapely.get_coordinates(shapely.line_interpolate_point(
            w, np.arange(n) / (n - 1), normalized=True)))
        env = w.buffer(60 * W_sc[j]).envelope
        gs = [g for g in reg_secs_of[lid] if g.intersects(env)] or reg_secs_of[lid]
        D = shapely.distance(pts[:, None], np.array(gs, dtype=object)[None, :])
        return float(np.nanmin(D, axis=1).mean()) / W_sc[j]

    owner = np.full(nW, -1, dtype=np.int64)       # line index
    status = np.zeros(nW, dtype=np.int8)          # see STATUS
    STATUS = ["none", "reg", "reg-throat", "reg-twin", "osm", "svc", "abroad", "reg-pair",
              "dir-pair"]
    losers = defaultdict(set)                     # way -> register lines on its rails that lost
    same_rails = []                               # (way, owner, [lines tied exactly])
    n_hs_override = n_tie_geom = n_tie_rule = 0
    for j, cd in cand.items():
        pool = {k: v for k, v in cd.items() if not v[3]} or cd
        named = {k: v for k, v in pool.items() if v[1]}
        if named:
            pool = named
        match = {k: v for k, v in pool.items() if v[2] is not False}
        if match:
            pool = match
        else:
            n_hs_override += 1
        dmin = min(v[0] for v in pool.values())
        exact = [k for k, v in pool.items() if v[0] <= dmin + EXACT_TIE_M]
        if len(exact) > 1:
            md = {k: mean_dist(j, k) for k in exact}
            mmin = min(md.values())
            exact2 = [k for k in exact if md[k] <= mmin + EXACT_TIE_M]
            if len(exact2) < len(exact):
                n_tie_geom += 1
            else:
                n_tie_rule += 1
            exact = exact2
        o = min(exact, key=lambda k: okey[k])
        k_own = own_op_line(j) if foreign(j, byid[o]) else None
        if k_own is not None:
            losers[j].add(o)
            o = lines[k_own]["id"]
            n_own_op += 1
        elif len(exact) > 1:
            same_rails.append((j, o, sorted(set(exact) - {o})))
        owner[j], status[j] = lidx[o], 1
        for k, v in cd.items():
            if k != o and v[0] <= dmin + TIE_M:
                losers[j].add(k)
    say(f"{int((status == 1).sum())} ways owned by a register line by geometry; "
        f"{n_hs_override} took a register line whose high-speed flag disagrees (none agreeing "
        f"near); midpoint ties: {n_tie_geom} settled by mean distance, {n_tie_rule} by the "
        f"fixed rule (register lines drawn on the same rails); {n_own_op} given to their "
        f"tagged operator's line over another operator's nearer one")

    # -------------------------------------------------- 1b. a freight line's name, a little wider
    # Japan only (OPERATOR_TAG_REGIONS: the operator tag is trusted there). A way named for a
    # register line's freight tracks (rules/jp.py way_name_aliases: 山手貨物線 names 山手線), of
    # the operator its tag names, of its kind and not disagreeing on high speed, lying along
    # that line (WAY_MIN_FRAC within NAMED_NEAR_M), goes to it even where step 1 found it
    # beyond 40 m or gave it to a nearer line. South of 新宿 the 山手貨物線 lies 40-60 m from
    # N02's 山手線 and 11-46 m from its 中央線, so a Saikyo ride credited the Chuo Line (user
    # report 2026-12-07). Only for the freight names: tried for every way's own name on the
    # ab.py trial, it moved 228 km in Japan, the Tohoku Shinkansen's station tracks to the
    # Tohoku Line among them, as OSM's name tags are loose at junctions and stations.
    n_named_near, km_named_near = 0, 0.0
    if region in OPERATOR_TAG_REGIONS:
        lines_of_key = defaultdict(list)
        for li, l in enumerate(lines):
            if l.get("src", "osm") != "osm":
                lines_of_key[norm_line_name(l["name"], l.get("operator", ""))].append(li)
        for j in range(nW):
            if status[j] not in (0, 1) or not W_alias[j] or not W_op[j]:
                continue
            cur = int(owner[j])
            if cur >= 0 and norm_line_name(lines[cur]["name"],
                                           lines[cur].get("operator", "")) in W_names[j]:
                continue
            sc = W_sc[j]
            best = None
            for li in {x for n in W_alias[j] for x in lines_of_key.get(n, ()) if x != cur}:
                l = lines[li]
                if op_key(l.get("operator")) != W_op[j]:
                    continue
                if kind_family(l["kind"]) != kind_family(W_kind[j]):
                    continue
                gs = [secs[g].geom for g in by_line.get(li, ())
                      if sec_hs.get(g) is None or bool(sec_hs[g]) == W_hs[j]]
                gs = [g for g in gs if g.distance(W_geo[j]) <= NAMED_NEAR_M * sc]
                if not gs:
                    continue
                area = shapely.union_all([g.buffer(NAMED_NEAR_M * sc, quad_segs=2) for g in gs])
                share = W_geo[j].intersection(area).length / max(W_geo[j].length, 1e-9)
                if share < WAY_MIN_FRAC:
                    continue
                mid = W_geo[j].interpolate(0.5, normalized=True)
                dd = min(g.distance(mid) for g in gs)
                if best is None or dd < best[0]:
                    best = (dd, li)
            if best:
                owner[j], status[j] = best[1], 1
                n_named_near += 1
                km_named_near += W_len[j] / 1000
        say(f"{n_named_near} ways ({km_named_near:.1f} km) given to the register line their own "
            f"name and operator tag name, within {NAMED_NEAR_M:.0f} m")

    # -------------------------------------------------- route users
    users = {}
    line_ways = defaultdict(list)
    for wid, lids in route_users.items():
        j = widx.get(wid)
        if j is None:
            continue
        got = {x for x in lids if x in byid}
        if got:
            users[j] = got
            for x in got:
                line_ways[x].append(j)

    # -------------------------------------------------- 5. abroad (only ways no register owns)
    n_abroad = 0
    outline = None
    reg_json = (built_regions or {}).get(region)
    if reg_json and reg_json.get("parts"):
        polys = []
        for ring in reg_json["parts"]:
            r = ring[0] if ring and isinstance(ring[0][0], list) else ring
            arr = np.asarray(r, dtype=np.float64)
            if len(arr) >= 3:
                polys.append(Polygon(merc(arr[:, 0], arr[:, 1])).buffer(0))
        if polys:
            lat_mid = (reg_json["bbox"][1] + reg_json["bbox"][3]) / 2
            outline = shapely.union_all(polys).buffer(ABROAD_M * scale_at(lat_mid))
            shapely.prepare(outline)
    wmid = shapely.points(shapely.get_coordinates(shapely.line_interpolate_point(
        np.array([W_geo[j] for j in range(nW)], dtype=object), 0.5,
        normalized=True))) if nW else np.array([])
    n_home_water = 0
    if outline is not None:
        free = np.flatnonzero(owner < 0)
        if free.size:
            out_ = ~shapely.contains(outline, wmid[free])
            cand = free[out_]
            # regions.json's outline is simplified to ~2 km and has no islets, and a coast
            # leaves out the water a tunnel or bridge crosses: only a way on another country's
            # land (or over water nearer it) is the neighbour's (abroad_mask).
            far = abroad_mask(region, np.array([wmid[j].coords[0] for j in cand])) \
                if cand.size else np.zeros(0, bool)
            status[cand[far]] = 6
            n_abroad = int(far.sum())
            n_home_water = int((~far).sum())
    say(f"{n_abroad} drawn ways outside the country's outline and owned by no register line: "
        f"left to the neighbour; {n_home_water} more outside the simplified outline but on "
        f"this country's land or over its water kept")

    # -------------------------------------------------- 2. station throats
    reg_share = {}
    for lid, js in line_ways.items():
        l = byid[lid]
        if l.get("src", "osm") != "osm":
            continue
        tot = sum(W_len[j] for j in js)
        regk = sum(W_len[j] for j in js if status[j] == 1)
        reg_share[lid] = regk / tot if tot else 0.0
    def names_of(l):
        """The names a way's name tag may give register line l: its own, and the same after
        its operator (北陸鉄道浅野川線 for 北陸鉄道's 浅野川線, where the way has no operator
        tag for norm_line_name to take off)."""
        k = norm_line_name(l["name"], l.get("operator", ""))
        op = (l.get("operator") or "").strip()
        return {k, op + k} if op else {k}
    reg_keys = set().union(*(names_of(l) for l in reg_lines)) if reg_lines else set()

    def named_throat(j, buf, sc):
        """The register lines a way only named trains run over lies along, as
        [(not named by the way, metres, line index)], or None where the way's own name names
        a register line not among them (OSM's Lyon - Marseille via Grenoble beside the
        Paris - Marseille line: leave it). As the throat rule and stricter, since a named
        train is evidence of nothing but itself: the high-speed flag must not disagree, and
        the share within THROAT_M is of the line (its sections' buffers together, as step 1
        sums them, so a long way through a station counts whole)."""
        by = defaultdict(list)
        for i in rtree.query(buf):
            s = secs[rsec[i]]
            if kind_family(lines[s.li]["kind"]) != kind_family(W_kind[j]):
                continue
            hs = sec_hs.get(s.gid)
            if hs is not None and bool(hs) != W_hs[j]:
                continue
            by[s.li].append(s.geom)
        ok = []
        for li, gs in by.items():
            area = shapely.union_all([g.buffer(THROAT_M * sc, quad_segs=2) for g in gs])
            share = W_geo[j].intersection(area).length / max(W_geo[j].length, 1e-9)
            if share >= THROAT_SHARE:
                dd = min(g.distance(wmid[j]) for g in gs)
                l = lines[li]
                ok.append((not (names_of(l) & W_names[j]), dd, li))
        if not ok or (W_names[j] & reg_keys and all(n for n, _d, _l in ok)):
            return None
        return ok

    n_throat, km_throat = 0, 0.0
    n_named, km_named = 0, 0.0
    pending = {}                       # named-train-only way -> its candidates (named_throat)
    if rtree is not None:
        for j in range(nW):
            if owner[j] >= 0 or status[j] == 6:
                continue
            us = [k for k in users.get(j, ()) if not byid[k].get("service")]
            # TRACK ONLY NAMED TRAINS RUN OVER (user report 2026-12-07): the Nozomi through
            # the tunnel north of Atami, 3.2 km a bore, which N02 draws 65-106 m off, outside
            # step 1's 40 m; owned by nobody, so a Nozomi ride left Odawara - Atami at 83%. Such
            # a way goes to the register line it lies along when every named train on it runs
            # mostly over register track (PATTERN_REG_SHARE, as for patterns), so a railway
            # flagged a train (嵯峨野観光鉄道) is never pulled onto the JR line beside it.
            named_only = not us
            if named_only:
                us = list(users.get(j, ()))
            if not us or any(byid[k].get("src", "osm") != "osm" for k in us):
                continue
            if min(reg_share.get(k, 0.0) for k in us) < PATTERN_REG_SHARE:
                continue
            sc = W_sc[j]
            buf = W_geo[j].buffer(THROAT_M * sc, quad_segs=2)
            if named_only:
                got = named_throat(j, buf, sc)
                if got:
                    pending[j] = got
                continue
            best = None
            for i in rtree.query(buf):
                s = secs[rsec[i]]
                if kind_family(lines[s.li]["kind"]) != kind_family(W_kind[j]):
                    continue
                share = (W_geo[j].intersection(s.geom.buffer(THROAT_M * sc, quad_segs=2)).length
                         / max(W_geo[j].length, 1e-9))
                dd = s.geom.distance(wmid[j])
                if share >= THROAT_SHARE and (best is None or dd < best[0]):
                    best = (dd, s.li)
            if best and foreign(j, lines[best[1]]):
                k_own = own_op_line(j)
                if k_own is not None:
                    best = (0.0, k_own)
                    n_own_op += 1
            if best:
                owner[j], status[j] = best[1], 2
                n_throat += 1
                km_throat += W_len[j] / 1000
    # The named-train-only ways, last, and only onto a line the way joins: one its own name
    # names, or one owning a way that touches it. In rounds, so a tunnel cut into several ways
    # is taken from its portals inwards. Without the touch, track a named train runs on beside
    # a register line it never joins went to that line: Le Shuttle's terminal at Folkestone
    # beside High Speed 1 (gb's register has no high-speed flag to keep them apart), 0.9 km
    # of which the touch kept back (tools/ab.py jp de fr gb tw, 2026-12-07).
    if pending:
        nodes_sorted = np.argsort(alln, kind="stable")
        alln_sorted = alln[nodes_sorted]

        def touching(j):
            """Way indices sharing a node with way j's two ends."""
            out = set()
            for n in (W_nodes[j][0], W_nodes[j][-1]):
                a = np.searchsorted(alln_sorted, n, side="left")
                b = np.searchsorted(alln_sorted, n, side="right")
                out.update(int(x) for x in way_of[nodes_sorted[a:b]])
            out.discard(j)
            return out
        while True:
            took = {}
            for j, ok in pending.items():
                if owner[j] >= 0:
                    continue
                # Better a line owning the track the same trains run on next, then any line
                # owning a way it touches: south of 新宿 the Nikko trains' unnamed ways touch
                # both the 山手貨物線 (山手線) they come from and the 中央線's.
                mine = users.get(j, set())
                tk = [k for k in touching(j) if status[k] in (1, 2, 3)]
                fit = []
                for tch in ({int(owner[k]) for k in tk if users.get(k, set()) & mine},
                            {int(owner[k]) for k in tk}):
                    fit = [c for c in ok if not c[0] or c[2] in tch]
                    if fit:
                        break
                if fit:
                    took[j] = min(fit)[2]
            for j, li in took.items():
                owner[j], status[j] = li, 2
                n_named += 1
                km_named += W_len[j] / 1000
            if not took:
                break
    say(f"station throats: {n_throat} ways ({km_throat:.1f} km) used only by operating "
        f"patterns, within {THROAT_M:.0f} m of a register line, given to it; {n_named} ways "
        f"({km_named:.1f} km) only named trains run over, given to the register line they "
        f"lie along")

    # -------------------------------------------------- 3, 4. twins, then OSM lines
    n_twin = 0
    osm_contest = []
    for j in range(nW):
        if owner[j] >= 0 or status[j] == 6:
            continue
        us = users.get(j, set())
        regu = [k for k in us if byid[k].get("src", "osm") != "osm"]
        if regu:
            owner[j], status[j] = lidx[min(regu, key=lambda k: okey[k])], 3
            n_twin += 1
            continue
        osmu = [k for k in us if not byid[k].get("service")]
        if osmu:
            o = min(osmu, key=lambda k: okey[k])
            owner[j], status[j] = lidx[o], 4
            if len(osmu) > 1:
                osm_contest.append((j, o, sorted(set(osmu) - {o})))
            continue
        status[j] = 5 if us else 0
    say(f"{n_twin} ways given to a register line through its merged OSM twin; "
        f"{int((status == 4).sum())} owned by an OSM line, {len(osm_contest)} of them run over "
        f"by several (the fixed rule decides); {int((status == 5).sum())} run over only by "
        f"named trains, owned by nobody")

    # -------------------------------------------------- a line's two directions, one track
    # Anita, 2026-10-05 (PATH's 33rd Street - Hoboken and Journal Square - 33rd Street): the
    # two directions of a line are one track. An OSM section is cut from one relation, so it
    # lies on one direction's track, and its footprint credits whoever owns that track. Where
    # the two tracks have different owners (a line mapped in one direction only shares one of
    # them; one track lies within a register line's buffer and the other not), a ride on one
    # line did not credit another line mapped over the other track. So each way paired with
    # its other-direction track (directional_pairs) takes the pair's owner: a register line
    # owning the pair, else the fixed rule over the lines on both tracks. One step only, from
    # the owners before this step, so a corridor's owner never spreads along a network.
    n_pair = n_pair_reg = 0
    km_pair = 0.0
    if variants:
        pairs = directional_pairs(variants, widx, W_geo, W_sc, W_kind, W_layer, wtree, status,
                                  kind_family)
        def reaches(li, j):
            """Line li has a running section within OWNER_SEC_M of way j's middle, so the
            way's pieces will find it when projected."""
            got = segs_of(li)
            if got is None:
                return False
            hit = got[0].query_nearest(wmid[j], max_distance=OWNER_SEC_M * W_sc[j],
                                       all_matches=False)
            return len(hit) > 0
        new = {}
        for a, bs in pairs.items():
            if status[a] not in (0, 4, 5):
                continue
            regs = Counter()
            for b in bs:
                if status[b] in (1, 2, 3) and owner[b] >= 0:
                    regs[int(owner[b])] += W_len[b]
            if regs:
                cands = sorted(regs, key=lambda k: (-regs[k], okey[lines[k]["id"]]))
            else:
                us = {k for x in [a, *bs] if status[x] in (0, 4, 5)
                      for k in users.get(x, ()) if not byid[k].get("service")}
                cands = [lidx[k] for k in sorted(us, key=lambda k: okey[k])]
            # The first candidate with a section near enough to take the way's pieces: a line
            # whose own sections lie elsewhere (its other variant's route) would own track
            # that credits nothing.
            o = next((k for k in cands if k == owner[a] or reaches(k, a)), None)
            if o is not None and o != owner[a]:
                new[a] = o
        for a, o in new.items():
            n_pair_reg += lines[o].get("src", "osm") != "osm"
            owner[a], status[a] = o, 8
            km_pair += W_len[a] / 1000
        n_pair = len(new)
        say(f"a line's two directions: {sum(1 for a in pairs if status[a] in (0, 4, 5, 8))} "
            f"ways paired with the other direction's track; {n_pair} ({km_pair:.1f} km of "
            f"way) take their pair's owner, {n_pair_reg} of them a register line's")

    # -------------------------------------------------- single-track companions
    companions = find_companions(lines, byid, lidx, okey, secs, by_line, owner, status, users,
                                 W_geo, W_len, W_sc, W_tracks, W_kind, wtree, kind_family, say)
    # Companions a register declares (`companion_of`): USA's second tracks, the other half of
    # a paired or split double track up to 3 km off its line (us_register). Riding either
    # track credits the main line, as for the companions found above; their pieces may lie
    # further from the main line's sections, so they project within DECLARED_FAR_M.
    declared = set()
    for l in lines:
        y = l.get("companion_of")
        if y in byid and y != l["id"] and l["id"] not in companions:
            companions[l["id"]] = (y, {"declared": True})
            declared.add(l["id"])
    if declared:
        say(f"{len(declared)} declared companions folded into their lines: "
            + ", ".join(byid[x]["name"] for x in sorted(declared))[:400])
    pair_far = np.zeros(nW, dtype=bool)
    far_m = np.zeros(nW)
    for x, (y, _info) in companions.items():
        xi, yi = lidx[x], lidx[y]
        for j in np.flatnonzero(owner == xi):
            owner[j], status[j] = yi, 7
            losers[int(j)].add(x)
            pair_far[j] = True
            if x in declared:
                far_m[j] = DECLARED_FAR_M

    # -------------------------------------------------- pieces of every owned way, projected
    # Each way segment is cut into pieces of at most PIECE_M, the same cut everywhere, so a
    # piece is identified by (segment, index) and projected once whatever runs over it.
    seg_len_m = seg_true
    pcnt = np.maximum(1, np.ceil(seg_len_m / PIECE_M)).astype(np.int64)
    pstart = np.concatenate([[0], np.cumsum(pcnt)[:-1]]).astype(np.int64) if S \
        else np.zeros(0, np.int64)
    P = int(pcnt.sum()) if S else 0
    P_seg = np.repeat(np.arange(S), pcnt)
    q = np.arange(P) - pstart[P_seg]
    P_t0 = q / pcnt[P_seg]
    P_t1 = (q + 1) / pcnt[P_seg]
    del q
    P_sec = np.full(P, -1, dtype=np.int64)
    P_f0 = np.zeros(P)
    P_f1 = np.zeros(P)
    P_way = seg_w[P_seg] if P else np.zeros(0, np.int64)

    def piece_ends(idx):
        s = P_seg[idx]
        dv = seg_b[s] - seg_a[s]
        return (seg_a[s] + dv * P_t0[idx][:, None], seg_a[s] + dv * P_t1[idx][:, None],
                W_sc[seg_w[s]])

    P_own = owner[P_way] if P else np.zeros(0, np.int64)
    radius = np.maximum(np.where(pair_far[P_way], COMP_FAR_M, OWNER_SEC_M), far_m[P_way]) \
        if P else np.zeros(0)
    order_own = np.argsort(P_own, kind="stable")
    bounds = np.searchsorted(P_own[order_own], np.arange(len(lines) + 1))
    for li in np.unique(P_own[P_own >= 0]):
        idx = order_own[bounds[li]:bounds[li + 1]]
        A, B, sc = piece_ends(idx)
        P_sec[idx], P_f0[idx], P_f1[idx] = project(int(li), A, B, sc, radius[idx])
    plen = (P_t1 - P_t0) * seg_len_m[P_seg] if P else np.zeros(0)
    n_far = float(plen[(P_own >= 0) & (P_sec < 0)].sum())
    say(f"{P} pieces of ways projected onto their owner's sections; "
        f"{n_far / 1000:.1f} km of owned way found no section of its owner within reach")

    # -------------------------------------------------- footprints of OSM sections
    foot = {}
    comp = Counter()
    n_fallback = 0
    for gid, s in secs.items():
        if s.reg:
            continue
        ll = s.ll
        n = len(ll)
        if s.ids is not None and len(s.ids) == n:
            u, v = s.ids[:-1], s.ids[1:]
            sid = find_segs(u, v)
        else:
            u = None
            sid = np.full(n - 1, -1, dtype=np.int64)
        ca = s.ca
        rows = []                     # (segment index along s, a0, a1, owner sec, from, to)
        found = sid >= 0
        if found.any():
            fi = np.flatnonzero(found)
            ss = sid[fi]
            fwd = seg_u[ss] == u[fi]
            cnt = pcnt[ss]
            rep = np.repeat(np.arange(fi.size), cnt)
            within = np.arange(rep.size) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            fw = fwd[rep]
            pidx = pstart[ss][rep] + np.where(fw, within, cnt[rep] - 1 - within)
            t0 = np.where(fw, P_t0[pidx], 1 - P_t1[pidx])
            t1 = np.where(fw, P_t1[pidx], 1 - P_t0[pidx])
            seg_i = fi[rep]
            a0 = ca[seg_i] + t0 * (ca[seg_i + 1] - ca[seg_i])
            a1 = ca[seg_i] + t1 * (ca[seg_i + 1] - ca[seg_i])
            pf0 = np.where(fw, P_f0[pidx], P_f1[pidx])
            pf1 = np.where(fw, P_f1[pidx], P_f0[pidx])
            st = status[P_way[pidx]]
            for code in np.unique(st):
                comp[STATUS[code]] += float(((a1 - a0) * (st == code)).sum()) * s.km
            rows.append((seg_i, a0, a1, P_sec[pidx], pf0, pf1))
        miss = np.flatnonzero(~found)
        if miss.size:
            # A point made up where a border cuts a segment, or a straight line over a gap:
            # the nearest drawn way within SNAP_M, projected here and now.
            xy = merc(ll[:, 0], ll[:, 1])
            mids = shapely.points((xy[miss] + xy[miss + 1]) / 2)
            got = wtree.query_nearest(mids, max_distance=SNAP_M * s.sc, all_matches=False)
            near_way = dict(zip(got[0].tolist(), got[1].tolist()))
            for pi, i in enumerate(miss.tolist()):
                j = near_way.get(pi)
                piece = (ca[i + 1] - ca[i]) * s.km
                if j is None or owner[j] < 0:
                    comp["unmatched" if j is None else STATUS[status[j]]] += piece
                    continue
                n_fallback += 1
                comp[STATUS[status[j]]] += piece
                m = max(1, int(math.ceil(piece * 1000 / PIECE_M)))
                tt = np.linspace(0, 1, m + 1)
                pts = xy[i] + (xy[i + 1] - xy[i]) * tt[:, None]
                sec, f0, f1 = project(int(owner[j]), pts[:-1], pts[1:], np.full(m, s.sc),
                                      OWNER_SEC_M)
                a0 = ca[i] + tt[:-1] * (ca[i + 1] - ca[i])
                a1 = ca[i] + tt[1:] * (ca[i + 1] - ca[i])
                rows.append((np.full(m, i), a0, a1, sec, f0, f1))
        if not rows:
            foot[gid] = []
            continue
        seg_i = np.concatenate([r[0] for r in rows])
        o = np.argsort(seg_i, kind="stable")
        a0, a1, ps, f0, f1 = (np.concatenate([r[k] for r in rows])[o] for k in range(1, 6))
        foot[gid] = runs(a0, a1, ps, f0, f1, sec_km)
    say(f"footprints for {sum(1 for s in secs.values() if not s.reg)} OSM sections "
        f"({n_fallback} segments found by nearest way rather than by node ids)")

    # -------------------------------------------------- register sections: same rails
    # A register line X that was on the rails of a way another register line Y won: where X
    # keeps no way of its own along that stretch, the stretch is Y's.
    lost_by = defaultdict(list)         # X line index -> piece indices it lost
    for j, xs in losers.items():
        if owner[j] < 0 or lines[int(owner[j])].get("src", "osm") == "osm":
            continue
        a = pstart[off[j]] if off[j + 1] > off[j] else None
        if a is None:
            continue
        b = pstart[off[j + 1] - 1] + pcnt[off[j + 1] - 1]
        for x in xs:
            if x in lidx and lidx[x] != owner[j]:
                lost_by[lidx[x]].append(np.arange(a, b))
    lost_rows = defaultdict(list)       # X section gid -> arrays (fx0, fx1, tY, fY0, fY1)
    for xi, chunks in lost_by.items():
        idx = np.concatenate(chunks)
        idx = idx[P_sec[idx] >= 0]      # the owner must have it, or X keeps it
        if not idx.size:
            continue
        A, B, sc = piece_ends(idx)
        sx, fx0, fx1 = project(xi, A, B, sc, radius[idx])
        ok = sx >= 0
        for g in np.unique(sx[ok]):
            m = idx[sx == g]
            mm = sx == g
            lost_rows[int(g)].append((fx0[mm], fx1[mm], P_sec[m], P_f0[m], P_f1[m]))
    kp = np.flatnonzero((P_sec >= 0) & sec_reg[P_sec] & (P_own >= 0))
    kp = kp[np.argsort(P_sec[kp], kind="stable")]
    kp_sec = P_sec[kp]
    lost_km = defaultdict(float)        # (X, Y) line ids -> km
    lost_where = defaultdict(list)      # (X, Y) -> [(lon, lat, km)]
    for g, chunks in lost_rows.items():
        s = secs[g]
        lo_, hi_ = np.searchsorted(kp_sec, g), np.searchsorted(kp_sec, g, side="right")
        kk = kp[lo_:hi_]
        K = merge(zip(np.minimum(P_f0[kk], P_f1[kk]), np.maximum(P_f0[kk], P_f1[kk])),
                  app_tol(s.km))
        x0, x1, ty, y0, y1 = (np.concatenate([c[k] for c in chunks]) for k in range(5))
        mid = (x0 + x1) / 2
        only = np.array([not inside(K, x) for x in mid.tolist()], dtype=bool)
        if not only.any():
            continue
        x0, x1, ty, y0, y1 = x0[only], x1[only], ty[only], y0[only], y1[only]
        LO = merge(zip(np.minimum(x0, x1), np.maximum(x0, x1)), 0.03 / max(s.km, 1e-6))
        if sum(hi - lo for lo, hi in LO) * s.km < LOST_MIN_KM:
            continue
        entries = []
        cur = 0.0
        for lo, hi in LO:
            if lo - cur > 1e-4:
                entries.append([g, round(cur, 4), round(lo, 4), round(cur, 4), round(lo, 4)])
            cur = max(cur, hi)
        if 1.0 - cur > 1e-4:
            entries.append([g, round(cur, 4), 1.0, round(cur, 4), 1.0])
        flip = x0 > x1
        pa, pb = np.where(flip, x1, x0), np.where(flip, x0, x1)
        pf0, pf1 = np.where(flip, y1, y0), np.where(flip, y0, y1)
        o = np.lexsort((pa, ty))
        got = runs(pa[o], pb[o], ty[o], pf0[o], pf1[o], sec_km, overlap=True)
        entries += got
        entries.sort(key=lambda e: e[3])
        foot[g] = entries
        midpt = s.ll[len(s.ll) // 2]
        for e in got:
            k = (e[4] - e[3]) * s.km
            lost_km[(s.lid, secs[e[0]].lid)] += k
            lost_where[(s.lid, secs[e[0]].lid)].append((float(midpt[0]), float(midpt[1]), k))
    say(f"register sections on rails another register line owns: {len(lost_km)} pairs of "
        f"lines, {sum(lost_km.values()):.1f} km counted for the line that owns the rails")

    # -------------------------------------------------- tidy: drop footprints that are self
    n_self = 0
    for g in list(foot):
        f = foot[g]
        if (len(f) == 1 and f[0][0] == g and f[0][1] <= 1e-3 and f[0][2] >= 0.999
                and f[0][3] <= 1e-3 and f[0][4] >= 0.999 and not secs[g].service):
            del foot[g]
            n_self += 1
    say(f"{len(foot)} sections whose footprint is not simply themselves, {n_self} OSM sections "
        f"own themselves whole")

    report = dict(
        comp=comp, osm_contest=osm_contest, same_rails=same_rails, lost_km=lost_km,
        lost_where=lost_where, companions=companions, status=status, owner=owner, users=users,
        W_len=W_len, W_geo=W_geo, W_nodes=W_nodes, wids=wids, reg_share=reg_share, secs=secs,
        foot=foot, lines=lines)
    log_report(report, stations, say)
    return foot, report


def runs(a0, a1, ps, f0, f1, sec_km, overlap=False):
    """Pieces along a section, in order -> footprint entries [t, from, to, a, b]: consecutive
    pieces on one owner section, without a jump along it, are one entry. `overlap`: the pieces
    may overlap along the section (both tracks of a pair projected onto one line), sorted by
    owner section and then by a0; a run then spans their extent."""
    out = []
    n = len(a0)
    if not n:
        return out
    if overlap:
        i = 0
        while i < n:
            t = int(ps[i])
            lo, hi, k_lo, k_hi = a0[i], a1[i], i, i
            k = i + 1
            tol = 0.03 / max(sec_km[t], 1e-6)
            while (k < n and ps[k] == t and a0[k] <= hi + tol
                   and abs(f0[k] - f1[k_hi]) * sec_km[t] * 1000 <= JUMP_M):
                if a1[k] > hi:
                    hi, k_hi = a1[k], k
                k += 1
            out.append([t, round(float(f0[k_lo]), 4), round(float(f1[k_hi]), 4),
                        round(float(lo), 4), round(float(hi), 4)])
            i = k
        return [e for e in out if e[4] - e[3] >= 1e-4 or abs(e[2] - e[1]) >= 1e-4]
    valid = ps >= 0
    km = sec_km[ps]
    brk = np.ones(n, dtype=bool)
    if n > 1:
        same = (ps[1:] == ps[:-1]) & valid[1:] & valid[:-1]
        jump = np.abs(f0[1:] - f1[:-1]) * km[1:] * 1000 > JUMP_M
        gap = (a0[1:] - a1[:-1]) > 1e-6
        brk[1:] = ~same | jump | gap
    first = np.flatnonzero(brk)
    last = np.concatenate([first[1:] - 1, [n - 1]])
    keep = valid[first]
    first, last = first[keep], last[keep]
    e_t = ps[first]
    e_f, e_to = np.round(f0[first], 4), np.round(f1[last], 4)
    e_a, e_b = np.round(a0[first], 4), np.round(a1[last], 4)
    ok = ((e_b - e_a) >= 1e-4) | (np.abs(e_to - e_f) >= 1e-4)
    for t, f, to, a, b in zip(e_t[ok].tolist(), e_f[ok].tolist(), e_to[ok].tolist(),
                              e_a[ok].tolist(), e_b[ok].tolist()):
        out.append([t, f, to, a, b])
    return out


def find_companions(lines, byid, lidx, okey, secs, by_line, owner, status, users, W_geo, W_len,
                    W_sc, W_tracks, W_kind, wtree, kind_family, say):
    """Single-track register lines that are one track of another register line's route:
    {line id: (the line whose track it is, info)}. See the module docstring.

    X gives its track to Y when: both are register lines of one kind family and one operator;
    X's own ways add up to at most COMP_TRACKS times its length (one track); at least
    COMP_SHARE of X lies within COMP_M of Y, and both of X's ends do; X is at most COMP_LEN
    times as long as Y between those ends (beside Y, not a loop off it); and every OSM route
    over X's track also runs over Y's track there."""
    out = {}
    reg = [l for l in lines if l.get("src", "osm") != "osm"]
    owned = defaultdict(list)
    for j in np.flatnonzero(owner >= 0):
        owned[int(owner[j])].append(int(j))
    rs = [g for l in reg for g in by_line.get(lidx[l["id"]], [])]
    if not rs:
        return out
    rs_line = np.array([secs[g].lid for g in rs], dtype=object)
    sec_tree = STRtree([secs[g].geom for g in rs])
    cands = {}
    for l in reg:
        x = l["id"]
        li = lidx[x]
        gsx = by_line.get(li, [])
        js = owned.get(li, [])
        lenx = sum(secs[g].km for g in gsx) * 1000
        if not gsx or not js or lenx <= 0:
            continue
        if sum(W_len[j] * W_tracks[j] for j in js) > COMP_TRACKS * lenx:
            continue
        sc = secs[gsx[0]].sc
        pad = COMP_M * sc
        # The line's ends: stations at one section only.
        deg = Counter(s for sec in l["sections"] for s in sec[:2])
        ends = {sec[3]: (sec[0], sec[1]) for sec in l["sections"]}
        endpts = []
        for g in gsx:
            s = secs[g]
            a, b = ends.get(g, (None, None))
            if deg.get(a) == 1:
                endpts.append(np.asarray(s.geom.coords[0]))
            if deg.get(b) == 1:
                endpts.append(np.asarray(s.geom.coords[-1]))
        if len(endpts) != 2:
            continue
        endpts = shapely.points(np.array(endpts))
        # Points every 25 m or so along X, and the register lines near each.
        gx = shapely.multilinestrings([secs[g].geom for g in gsx]) if len(gsx) > 1 \
            else secs[gsx[0]].geom
        n = int(min(400, max(4, lenx / 25)))
        probe = shapely.line_interpolate_point(gx, np.linspace(0, 1, n), normalized=True)
        pi, si = sec_tree.query(probe, predicate="dwithin", distance=pad)
        near_lines = defaultdict(set)
        for p, y in zip(pi.tolist(), rs_line[si].tolist()):
            near_lines[y].add(p)
        ei, es = sec_tree.query(endpts, predicate="dwithin", distance=pad)
        end_lines = defaultdict(set)
        for p, y in zip(ei.tolist(), rs_line[es].tolist()):
            end_lines[y].add(p)
        ux = set()
        for j in js:
            ux |= users.get(j, set())
        near_ways = None
        best = None
        for y, ps in near_lines.items():
            share = len(ps) / n
            if y == x or share < COMP_SHARE or len(end_lines.get(y, ())) < 2:
                continue
            if kind_family(byid[y]["kind"]) != kind_family(l["kind"]):
                continue
            # One railway's two tracks: the register names one operator for both.
            if (byid[y].get("operator") or "") != (l.get("operator") or ""):
                continue
            # Beside the other line, not a loop off it: about as long as the stretch of the
            # other line between its two ends.
            dy = float(shapely.distance(endpts[0], endpts[1])) / sc
            gys = by_line.get(lidx[y], [])
            if len(gys) == 1:
                gy = secs[gys[0]].geom
                dy = max(dy, abs(float(shapely.line_locate_point(gy, endpts[1]))
                                 - float(shapely.line_locate_point(gy, endpts[0]))) / sc)
            if lenx > COMP_LEN * dy + 300:
                continue
            if near_ways is None:
                cand = wtree.query(gx, predicate="dwithin", distance=pad)
                near_ways = [int(j) for j in cand]
            uy = set()
            for j in near_ways:
                if owner[j] == lidx[y]:
                    uy |= users.get(j, set())
            if not ux <= uy:
                continue
            if best is None or share > best[1]:
                best = (y, share)
        if best:
            cands[x] = (best[0], {"share": best[1], "km": lenx / 1000})
    # Each other's companion: the fixed rule keeps one. Then follow chains to a line that stays.
    for x in list(cands):
        y = cands[x][0]
        if y in cands and cands[y][0] == x and okey[x] < okey[y]:
            del cands[x]
    for x, (y, info) in cands.items():
        seen = {x}
        while y in cands and y not in seen:
            seen.add(y)
            y = cands[y][0]
        if y in seen:
            continue
        out[x] = (y, info)
    say(f"single-track companions: {len(out)} register lines give their track to the line "
        f"whose route it is ({sum(i['km'] for _y, i in out.values()):.1f} km)")
    for x, (y, info) in sorted(out.items(), key=lambda kv: -kv[1][1]["km"]):
        say(f"    {byid[x].get('ref') or ''} {byid[x]['name']} ({info['km']:.1f} km) -> "
            f"{byid[y].get('ref') or ''} {byid[y]['name']}")
    return out


def directional_pairs(variants, widx, W_geo, W_sc, W_kind, W_layer, wtree, status,
                      kind_family):
    """A line's two directions' tracks, paired: {way index: {way indices}}.

    Ways a and b are a pair when one route relation of a line runs over a and not b, another
    relation of the SAME line runs over b and not a, in the opposite direction (their travel
    directions, taken where they lie side by side, at least PAIR_COS apart from parallel), b
    lies within PAIR_M of at least PAIR_SHARE of a, they are of one kind family and one `layer`
    tag (stacked tunnels are not side by side: the Eastern Parkway Line's express tracks run
    under its local ones, and the 4 runs express by day and local at night), and no other
    drawn way lies between them at a's middle (the two tracks are neighbours). Only pairs with
    at least one way no register line owns are looked for (status none, osm or svc), and none
    abroad.

    The evidence is the line's own relations, never closeness alone: two lines on separate
    double tracks a few metres apart (the Yamanote and Keihin-Tohoku lines, the Chuo Rapid and
    the Chuo-Sobu local) are never paired, because no one line runs one way on one and back
    on the other. A line whose express runs on the inner tracks and whose night service on
    the outer ones is not paired across the four tracks either: the same direction is not
    opposite, and the other direction's track is not the neighbour."""
    free = (status == 0) | (status == 4) | (status == 5)
    pairs = defaultdict(set)

    def tangent(j, s):
        """Unit direction of way j at distance s along it (Mercator), in node order."""
        g = W_geo[j]
        d = 5.0 * W_sc[j]
        p = np.asarray(g.interpolate(max(0.0, s - d)).coords[0])
        q = np.asarray(g.interpolate(min(g.length, s + d)).coords[0])
        v = q - p
        n = math.hypot(v[0], v[1])
        return v / n if n > 0 else None

    for lid, vs in variants.items():
        vj = []
        for v in vs:
            d = {}
            for wid, sgn in v.items():
                j = widx.get(wid)
                if j is not None and status[j] != 6:
                    d[j] = sgn
            if d:
                vj.append(d)
        if len(vj) < 2:
            continue
        allj = sorted(set().union(*vj))
        if not any(free[j] for j in allj):
            continue
        tree = STRtree([W_geo[j] for j in allj])
        for a in allj:
            if not free[a]:
                continue
            ga = W_geo[a]
            if ga.length <= 0:
                continue
            sa = ga.length / 2
            ma = ga.interpolate(sa)
            ta = None
            for ib in tree.query(ma, predicate="dwithin", distance=PAIR_M * W_sc[a]):
                b = allj[int(ib)]
                if b == a or b in pairs[a]:
                    continue
                if kind_family(W_kind[a]) != kind_family(W_kind[b]) or W_layer[a] != W_layer[b]:
                    continue
                gb = W_geo[b]
                sb = gb.project(ma)
                if ta is None:
                    ta = tangent(a, sa)
                tb = tangent(b, sb)
                if ta is None or tb is None:
                    continue
                opposite = False
                for da in vj:
                    if a not in da or b in da:
                        continue
                    for db in vj:
                        if b in db and a not in db and \
                                float(np.dot(ta * da[a], tb * db[b])) < -PAIR_COS:
                            opposite = True
                            break
                    if opposite:
                        break
                if not opposite:
                    continue
                share = (ga.intersection(gb.buffer(PAIR_M * W_sc[a], quad_segs=2)).length
                         / ga.length)
                if share < PAIR_SHARE:
                    continue
                pb = gb.interpolate(sb)
                conn = LineString([ma.coords[0], pb.coords[0]])
                between = False
                if conn.length > 0:
                    eps = 0.3 * W_sc[a]
                    for k in wtree.query(conn, predicate="intersects"):
                        k = int(k)
                        if k in (a, b):
                            continue
                        x = W_geo[k].intersection(conn)
                        if not x.is_empty and x.distance(ma) > eps and x.distance(pb) > eps:
                            between = True
                            break
                if between:
                    continue
                pairs[a].add(b)
                pairs[b].add(a)
    return pairs


# ---------------------------------------------------------------- report

def nearest_name(stations, lon, lat):
    if not stations:
        return ""
    best, bd = "", math.inf
    k = math.cos(math.radians(lat)) ** 2
    for s in stations:
        d = (s[0] - lon) ** 2 * k + (s[1] - lat) ** 2
        if d < bd:
            best, bd = s[2], d
    return best


def places(js, W_nodes, W_geo=None, near_m=30.0):
    """Ways joined into places: by a shared end node, or (given W_geo) lying within near_m
    of each other, so both tracks of a pair are one place."""
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for j in js:
        ns = W_nodes[j]
        if len(ns) == 0:
            continue
        r = find(("w", j))
        for n in (int(ns[0]), int(ns[-1])):
            parent[find(("n", n))] = r
    if W_geo is not None and len(js) > 1:
        js_ = list(js)
        geo = [W_geo[j] for j in js_]
        tree = STRtree(geo)
        for a, g in enumerate(geo):
            y = g.centroid.y
            sc = scale_at(math.degrees(2 * math.atan(math.exp(y / R * math.pi / 180)) - math.pi / 2))
            for b in tree.query(g, predicate="dwithin", distance=near_m * sc):
                ra, rb = find(("w", js_[a])), find(("w", js_[int(b)]))
                if ra != rb:
                    parent[rb] = ra
    groups = defaultdict(list)
    for j in js:
        groups[find(("w", j))].append(j)
    return list(groups.values())


def log_report(rep, stations, say):
    lines, secs = rep["lines"], rep["secs"]
    W_len, W_geo, W_nodes = rep["W_len"], rep["W_geo"], rep["W_nodes"]
    status, owner, users = rep["status"], rep["owner"], rep["users"]
    st = [(s["lon"], s["lat"], s.get("name") or s.get("n") or "") for s in stations.values()
          if not s.get("junction")] if stations else []

    def lonlat(j):
        x, y = W_geo[j].interpolate(0.5, normalized=True).coords[0]
        return x / R, math.degrees(2 * math.atan(math.exp(y / R * math.pi / 180)) - math.pi / 2)

    def lab(li):
        l = lines[li]
        return f"{(l.get('ref') or '').strip()} {l['name']}".strip()

    def where(js):
        k = sum(W_len[j] for j in js)
        lon = sum(lonlat(j)[0] * W_len[j] for j in js) / max(k, 1e-9)
        lat = sum(lonlat(j)[1] * W_len[j] for j in js) / max(k, 1e-9)
        return nearest_name(st, lon, lat)

    # Track the fixed rule decided: several OSM lines over one way.
    by_set = defaultdict(list)
    for j, o, others in rep["osm_contest"]:
        by_set[(o, tuple(others))].append(j)
    rows = []
    for (o, others), js in by_set.items():
        for comp in places(js, W_nodes, W_geo):
            rows.append((sum(W_len[j] for j in comp) / 1000, o, others, comp))
    rows.sort(key=lambda r: -r[0])
    li_of = {l["id"]: i for i, l in enumerate(lines)}
    say(f"fixed rule (shared track no register covers): {len(rows)} places, "
        f"{sum(r[0] for r in rows):.1f} km of way length (both tracks of a pair counted)")
    for k, o, others, comp in rows[:40]:
        say(f"    {k:6.2f} km  {lab(li_of[o])} over "
            f"{', '.join(lab(li_of[x]) for x in others)[:80]}  near {where(comp)}")

    # Register lines drawn on the same rails, and what each lost (companions apart).
    comp_ = rep["companions"]
    lost = [((x, y), km) for (x, y), km in rep["lost_km"].items() if x not in comp_]
    lost.sort(key=lambda kv: -kv[1])
    say(f"register lines on the same rails: {len(rep['same_rails'])} ways two register lines "
        f"are drawn over, given to one by the fixed rule; {len(lost)} lines lose a stretch to "
        f"another, {sum(k for _p, k in lost):.1f} km in all (single-track companions apart):")
    small = [k for _p, k in lost if k < 0.2]
    for (x, y), km in lost:
        if km < 0.2:
            break
        pts = rep["lost_where"][(x, y)]
        lon = sum(p[0] * p[2] for p in pts) / max(sum(p[2] for p in pts), 1e-9)
        lat = sum(p[1] * p[2] for p in pts) / max(sum(p[2] for p in pts), 1e-9)
        say(f"    {km:6.2f} km of {lab(li_of[x])} counts as {lab(li_of[y])}  near "
            f"{nearest_name(st, lon, lat)}")
    if small:
        say(f"    and {len(small)} stretches under 0.2 km ({sum(small):.1f} km), mostly junctions")

    # Likely register gaps: track an operating pattern owns because no register line covers it.
    reg_share = rep["reg_share"]
    gaps = defaultdict(list)
    for j in np.flatnonzero(status == 4):
        o = lines[int(owner[j])]
        if reg_share.get(o["id"], 0.0) >= PATTERN_REG_SHARE:
            gaps[int(owner[j])].append(int(j))
    rows = []
    for li, js in gaps.items():
        for comp in places(js, W_nodes, W_geo):
            rows.append((sum(W_len[j] for j in comp) / 1000, li, comp))
    rows.sort(key=lambda r: -r[0])
    say(f"likely register gaps (track owned by an operating pattern that otherwise runs on "
        f"register lines): {sum(r[0] for r in rows):.1f} km of way length in {len(rows)} places")
    for k, li, comp in rows[:30]:
        if k < 0.5:
            break
        say(f"    {k:6.2f} km  {lab(li)}  near {where(comp)}")
    svc = [int(j) for j in np.flatnonzero(status == 5)]
    rows = sorted(((sum(W_len[j] for j in c) / 1000, c) for c in places(svc, W_nodes, W_geo)),
                  key=lambda r: -r[0])
    say(f"track only named trains run over (owned by nobody, counted nowhere): "
        f"{sum(r[0] for r in rows):.1f} km of way length")
    for k, comp in rows[:12]:
        if k < 0.5:
            break
        names = Counter(u for j in comp for u in users.get(j, ()))
        say(f"    {k:6.2f} km  near {where(comp)}: "
            f"{', '.join(lab(li_of[u]) for u, _ in names.most_common(2))[:80]}")
    comp = rep["comp"]
    say("OSM section km by the track under it: "
        + ", ".join(f"{k} {v:,.1f}" for k, v in comp.most_common()))


# ---------------------------------------------------------------- abroad

_LAND = {}


def _land():
    """Natural Earth 1:10m's country polygons (borders.NAMES) as an STRtree and each polygon's
    lower-case ISO code ("-99" for the few it gives none), loaded once."""
    if "tree" not in _LAND:
        import borders
        from shapely.geometry import shape
        codes, geos = [], []
        try:
            feats = json.loads(borders.NAMES.read_text(encoding="utf-8"))["features"]
        except OSError:
            feats = []
        for f in feats:
            cc = (f["properties"].get("ISO_A2_EH") or "-99").lower()
            g = shape(f["geometry"])
            for p in getattr(g, "geoms", [g]):
                codes.append(cc)
                geos.append(p)
        _LAND.update(tree=STRtree(geos) if geos else None, codes=np.array(codes, dtype=object),
                     geos=geos)
    return _LAND


def _home_shape(region):
    """The country's own outline at full resolution, lon/lat: borders.outline (religiondots'
    ~200 m shape, or a register's own OUTLINE) plus build_regions' EXTRA_AREAS (Russia's
    annexed railways), the same areas regions.json's coarse outline is made of."""
    if ("home", region) in _LAND:
        return _LAND[("home", region)]
    import importlib.util
    import borders
    from shapely.geometry import shape
    gs = []
    g = borders.outline(region)
    if g is not None:
        gs.append(g)
    try:
        spec = importlib.util.spec_from_file_location(
            "_build_regions", ROOT / "tools" / "build_regions.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for p in mod.EXTRA_AREAS.get(region, []):
            if p.exists():
                fs = json.loads(p.read_text(encoding="utf-8"))
                gs += [shape(f.get("geometry", f)) for f in fs.get("features", [fs])]
    except Exception:
        pass
    home = shapely.union_all(gs) if gs else None
    _LAND[("home", region)] = home
    return home


def abroad_mask(region, xy):
    """Which of these points (Web Mercator), all outside the country's coarse outline (regions.json,
    ~2 km), really lie abroad. Before 2026-10-05 every way there was the neighbour's, and so
    owned by no line here: PATH's tracks under Greenwich Village (188 m past the simplified
    Manhattan shore) and under the Hudson credited nothing, nor did New York's East River
    tunnels. Now a point is abroad only when it is
      - more than ABROAD_M from the country's own full outline (_home_shape), and
      - on another country's land in Natural Earth 1:10m (or on this country's own Natural
        Earth land where a register's OUTLINE cuts it out: Crimea for Ukraine, Abkhazia for
        Georgia), or over water whose nearest land within WATER_REACH_DEG is such land and
        nearer than this country's outline.
    Water nobody's land is near, and this country's own land, stay here."""
    import borders
    n = len(xy)
    if not n:
        return np.zeros(0, dtype=bool)
    lon = xy[:, 0] / R
    lat = np.degrees(2 * np.arctan(np.exp(xy[:, 1] / R * np.pi / 180)) - np.pi / 2)
    pts = shapely.points(lon, lat)
    home = _home_shape(region)
    if home is not None:
        near_home = shapely.distance(home, pts) * 111320.0 <= ABROAD_M
        d_home = shapely.distance(home, pts)
    else:
        near_home = np.zeros(n, dtype=bool)
        d_home = np.full(n, np.inf)
    L = _land()
    if L["tree"] is None:
        return ~near_home                 # no land file: the old rule
    me = borders.ISO.get(region, region.upper()).lower()
    cut = region in borders.OUTLINE
    codes = L["codes"]

    def theirs(c):
        return (c != me) | (cut & (c == me))
    foreign = np.zeros(n, dtype=bool)
    on_land = np.zeros(n, dtype=bool)
    pi, gi = L["tree"].query(pts, predicate="within")
    if pi.size:
        on_land[pi] = True
        hit = theirs(codes[gi])
        foreign[pi[hit]] = True
    water = np.flatnonzero(~on_land)
    if water.size:
        (wi, gi), d = L["tree"].query_nearest(pts[water], max_distance=WATER_REACH_DEG,
                                              return_distance=True, all_matches=False)
        ok = theirs(codes[gi]) & (d < d_home[water[wi]])
        foreign[water[wi[ok]]] = True
    return foreign & ~near_home


# ---------------------------------------------------------------- without a register

def drawn_ways(region):
    """The drawn ways when no register was merged (register_way_lines did not run)."""
    import pickle
    from build_tiles import KIND, rank_of
    d = ROOT / "data" / "proc" / region
    with open(d / "ways.pkl", "rb") as f:
        ways = pickle.load(f)
    with open(d / "rels.pkl", "rb") as f:
        rels = pickle.load(f)
    c = np.load(d / "coords.npz")
    cid, cx, cy = c["id"], c["x"], c["y"]
    on_route = {ref for tags, members in rels.values() if tags.get("type") == "route"
                for ty, ref, role in members
                if ty == "w" and (not role or role == "route" or role.startswith(("forward", "backward")))}
    wids, wkind = [], []
    for wid, (tags, nodes) in ways.items():
        kind = KIND.get(tags.get("railway"))
        if kind is None or (rank_of(kind, tags) >= 2 and wid not in on_route):
            continue
        pos = np.searchsorted(cid, nodes)
        np.clip(pos, 0, cid.size - 1, out=pos)
        if (cid[pos] == nodes).sum() < 2:
            continue
        wids.append(wid)
        wkind.append(kind)
    return {"ways": ways, "cid": cid, "cx": cx, "cy": cy, "wids": wids, "wkind": wkind}


SCALE = 10000             # foot.json writes fractions as integers in these units


def write(out, region, foot):
    """foot.json: {"region", "scale": SCALE, "foot": {section id: [entry, ...]}}, only for
    sections whose footprint is not simply themselves whole (a named train's always is not).
    Each entry is [owner section, from, to, a, b] with the fractions as integers in SCALE
    units, the entries in order of a. Shorter where it can be: an entry whose a is the last
    entry's b (0 for the first) leaves a out, [t, from, to, b]; one that also runs to the end
    of the section leaves b out too, [t, from, to]. Russia: 3.6 MB against 23.5 MB for the
    credits.json this replaces."""
    def enc(entries):
        rows, prev = [], 0
        for t, f, to, a, b in sorted(entries, key=lambda e: (e[3], e[4])):
            F, T, A, B = (int(round(x * SCALE)) for x in (f, to, a, b))
            if A != prev:
                rows.append([t, F, T, A, B])
            elif B == SCALE:
                rows.append([t, F, T])
            else:
                rows.append([t, F, T, B])
            prev = B
        return rows
    with open(out / "foot.json", "w", encoding="utf-8") as fh:
        json.dump({"region": region, "scale": SCALE,
                   "foot": {str(g): enc(f) for g, f in sorted(foot.items())}},
                  fh, separators=(",", ":"))


def read(path):
    """foot.json back into {section id: [[t, from, to, a, b], ...]} as fractions."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    scale = data.get("scale", 1)
    out = {}
    for k, rows in data["foot"].items():
        prev, got = 0, []
        for e in rows:
            a = e[3] if len(e) == 5 else prev
            b = e[4] if len(e) == 5 else e[3] if len(e) == 4 else scale
            prev = b
            got.append([e[0], e[1] / scale, e[2] / scale, a / scale, b / scale])
        out[int(k)] = got
    return out
