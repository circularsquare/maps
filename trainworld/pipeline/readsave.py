"""Read an anitabuilder .save (gzip, TWG1 header, TWT4/5/6/7 network) into plain Python data.

Mirrors sim/src/track/save.rs `decode`. Returns nodes, edges, lines (stops as node ids, path as
(edge, dir) pairs) and links. Edge lengths are straight-line through the PIs (good enough here).
"""
import gzip, json, math, struct, sys

QUANT = 0.001
# sim/src/track/save.rs BODY_LEVEL: TWT7's own layout counter, read up to here. A raise that changes the layout adds a
# branch on `level` in _twt7_body, as read_body has it; a bit or reserved field that carries bytes is read past (below).
FIFTHS_BODY = 10  # T-4754: the body level of levels in fifths, its own number for a renumbering at landing
SET_BODY_LEVEL = 11  # T-4775: a track's set way is bit 10 of its joins (save.rs SET_BIT); it carries no bytes, so it is read past
OFFSET_BODY_LEVEL = 12  # T-4727: single track's base offset in its offset profile (save.rs OFFSET_BODY_LEVEL), read past
WAYS_BODY_LEVEL = 13  # doubles also use SET_BIT in the existing joins
LAID_BODY_LEVEL = 14  # 3+ tracks keep their stored ways without changing the layout
OPEN_BODY_LEVEL = 15  # both opening bits fit in the joins, so no extra fields follow
XO_BODY_LEVEL = 16  # the crossover mark fits in the piece flags
BRANCH_BODY_LEVEL = 17  # single-track branch-end marks fit in the joins, so no extra fields follow
RAMPS_BODY_LEVEL = 18  # T-7959: a piece's PIs have no level, and its ramps follow them
KIND_BODY_LEVEL = 19  # The fourth kind bit sits above the join and crossover flags
MAX_BODY_LEVEL = KIND_BODY_LEVEL
CONNS_BODY_LEVEL = 8
CONNS_ID_BIT = 8
PURPOSE_BODY_LEVEL = 9


class R:
    def __init__(self, b, o):
        self.b, self.o = b, o

    def u(self):
        v, sh = 0, 0
        while True:
            c = self.b[self.o]; self.o += 1
            v |= (c & 0x7F) << sh
            if not c & 0x80:
                return v
            sh += 7

    def i(self):
        u = self.u()
        return (u >> 1) ^ -(u & 1)

    def mm(self):
        return self.i() * QUANT

    def s(self):
        n = self.u(); t = self.b[self.o:self.o + n]; self.o += n
        return t.decode("utf-8")

    def tenth(self):
        return self.u() / 10.0


def _pis(r, nodes, a, b, thru, ramps=False):
    """A piece's points through its PIs (drawn-through points and ramps read past), and its straight-line length."""
    pts = [(nodes[a]["x"], nodes[a]["y"])]
    qx, qy = nodes[a]["x"], nodes[a]["y"]
    for _ in range(r.u()):
        qx += r.mm(); qy += r.mm(); r.u(); pts.append((qx, qy))
        if not ramps:
            r.i()
    if thru:
        for _ in range(r.u()):
            r.mm(); r.mm(); r.i()
    if ramps:
        for _ in range(r.u()):
            r.u(); r.u(); r.i()
    pts.append((nodes[b]["x"], nodes[b]["y"]))
    return pts, sum(math.dist(pts[k], pts[k + 1]) for k in range(len(pts) - 1))


def _old_body(r):
    """TWT4-6: nodes holding their stations, then edges."""
    r.u()  # right hand
    nodes = []
    px = py = 0.0
    for _ in range(r.u()):
        x = px + r.mm(); y = py + r.mm(); px, py = x, y
        level = r.i(); flags = r.u()
        nd = {"x": x, "y": y, "level": level, "flying": bool(flags & 1)}
        if flags & 2:
            nd["platform"] = r.u(); nd["name"] = r.s(); nd["built"] = bool(flags & 4)
        nodes.append(nd)
    edges = []
    prev_a = 0
    for _ in range(r.u()):
        a = prev_a + r.i(); b = a + r.i(); prev_a = a
        tb = r.u()
        pts, length = _pis(r, nodes, a, b, tb & 8)
        edges.append({"a": a, "b": b, "tracks": tb & 3, "built": bool(tb & 4), "crossover": bool(tb & 32), "hsr": bool(tb & 64), "len": length, "pts": pts})
    return nodes, edges


def _twt7_body(r):
    """TWT7 (sim save.rs `body`): body level, frame, running side; nodes, stations naming their node, from body level 3
    their platforms, line sets, one bundle per piece with its tracks. Returns the body level too."""
    level = r.u()
    assert level <= MAX_BODY_LEVEL, f"TWT7 body level {level} is newer than this reader"
    r.u(); r.u()  # frame, right hand
    nodes = []
    px = py = 0.0
    for _ in range(r.u()):
        x = px + r.mm(); y = py + r.mm(); px, py = x, y
        # from body level 10 (T-4754) a level is in fifths
        nodes.append({"x": x, "y": y, "level": r.i() / 5 if level >= FIFTHS_BODY else r.i(), "flying": bool(r.u() & 1)})
    at = 0
    stations = []
    for _ in range(r.u()):
        at += r.u()
        flags = r.u(); r.u()  # upgrades
        if level < 3:
            nodes[at]["platform"] = r.u()
        nodes[at].update({"name": r.s(), "built": bool(flags & 1)})
        stations.append(at)
    if level >= 3:  # platforms: station delta, flags (bit 0 against the node's axis; 1 its track, T-4035; 2-3 fields of
        # later stages), its track (bundle + 1, 0 across its node; slot; middle's chainage in mm), length
        st = 0
        for _ in range(r.u()):
            st += r.u()
            flags = r.u()
            if flags & 2:
                nodes[stations[st]].setdefault("platform_tracks", []).append({"bundle": r.u() - 1, "slot": r.u(), "mid_mm": r.u()})
            for bit in (4, 8):  # reserved: a width, its faces; read past, as read_body does
                if flags & bit:
                    r.u()
            nodes[stations[st]]["platform"] = r.u()
    for _ in range(r.u()):  # line sets (from PURPOSE_BODY_LEVEL, a track "Only for" some lines): the line indexes, read past
        for _ in range(r.u()):
            r.u()
    edges = []
    prev_a = 0
    for _ in range(r.u()):
        a = prev_a + r.i(); b = a + r.i(); prev_a = a
        flags = r.u()
        tracks = r.u()
        for _ in range(tracks):  # per track its varint; from body level 4, with the flags' bit 8, its joins follow
            # (from body level 5 with bit 4 set where the track is still in the blueprint on a constructed bundle; from
            # body level 6 bit 5 where a constructed track runs both ways until then, T-4520; from PURPOSE_BODY_LEVEL a purpose,
            # bits 2-3 of the varint = 1, puts its line set's place before the joins, T-3973)
            v = r.u()
            if level >= PURPOSE_BODY_LEVEL and v >> 2 & 3 == 1:  # T-3973: a purpose, its line set's place, before the joins
                r.u()
            if level >= 4 and flags >> 8 & 1:
                j = r.u()
                if 7 <= level < CONNS_BODY_LEVEL:  # body level 7 (T-4067): bits 6 and 7, end a or b linked by hand, its link varint after
                    for end in (0, 1):
                        if j >> (6 + end) & 1:
                            r.u()
                if level >= CONNS_BODY_LEVEL:  # T-4826: a track end's id, a's first, after the joins
                    for end in (0, 1):
                        if j >> (CONNS_ID_BIT + end) & 1:
                            r.u()
            if v >> 4 & 1:  # an offset profile (body level 12: single track's base offset, cm), then zones of four numbers; read past
                r.i()
                for _ in range(r.u()):
                    r.u(); r.u(); r.i(); r.u()
        pts, length = _pis(r, nodes, a, b, flags & 4 and level < RAMPS_BODY_LEVEL, level >= RAMPS_BODY_LEVEL)
        kind = (flags >> 5) & 7
        if level >= KIND_BODY_LEVEL:
            kind |= ((flags >> 11) & 1) << 3
        edges.append({"a": a, "b": b, "tracks": tracks, "built": bool(flags & 1), "crossover": bool(flags & 8), "hsr": kind == 1, "kind": kind, "len": length, "pts": pts})
    if level >= CONNS_BODY_LEVEL:  # each node's pairs of track end ids: its number, then its pairs
        for _ in range(r.u()):
            r.u()
            for _ in range(r.u()):
                r.u(); r.u()
    return nodes, edges, level


def _path(r, spans):
    """(piece, dir) per entry, and per entry its part of the track (T-4037: 0 unless a station off the track cuts it)."""
    path = []; parts = []; p = 0
    for _ in range(r.u()):
        v = r.i(); p += v >> 1; path.append((p, v & 1))
        # the track's slot + 1, plus 17 times the part
        parts.append(r.u() // 17 if spans else 0)
    return path, parts


def unwrap(path):
    """A game file's header and its network bytes."""
    with open(path, "rb") as f:
        raw = gzip.decompress(f.read())
    assert raw[:4] == b"TWG1"
    n = struct.unpack("<I", raw[4:8])[0]
    return json.loads(raw[8:8 + n]), raw[8 + n:]


def read(path):
    header, t = unwrap(path)
    magic = t[:4].decode()
    v4 = magic in ("TWT4", "TWT5", "TWT6", "TWT7")
    r = R(t, 20)
    body = 0
    if magic == "TWT7":
        nodes, edges, body = _twt7_body(r)
    else:
        nodes, edges = _old_body(r)
    lines = []
    for _ in range(r.u()):
        name = r.s(); colour = r.u()
        tph = [r.tenth(), r.tenth(), r.tenth()]
        trains = None
        if v4 and r.u():
            trains = [r.u(), r.u(), r.u()]
        r.tenth(); r.tenth(); r.u()
        stops = []; p = 0
        for _ in range(r.u()):
            p += r.i(); stops.append(p)
        if body >= 3:  # per stop its stored picks (T-3960): 0 none stored, else 1 + their count, then their stations
            for _ in stops:
                c = r.u()
                assert c <= 3, "stored picks are newer than this reader"
                for _ in range(max(c - 1, 0)):
                    r.u()
        path, parts = _path(r, body >= 2)
        if body >= 2 and r.u():  # the return run the line keeps: its stops, its path
            for _ in range(r.u()):
                r.i()
            _path(r, True)
        lines.append({"name": name, "colour": "#%06x" % colour, "tph": tph, "trains": trains, "stops": stops, "path": path, "path_parts": parts})
    symbols = None
    links = []
    if t[r.o:r.o + 4] == b"LUI1":
        r.o += 4; r.u(); n_l = r.u(); symbols = [r.s() for _ in range(n_l)]
        for l, s in zip(lines, symbols):
            l["symbol"] = s
    if t[r.o:r.o + 4] == b"LNK1":
        r.o += 4
        for _ in range(r.u()):
            links.append((r.u(), r.u()))
    return {"magic": magic, "header": header, "nodes": nodes, "edges": edges, "lines": lines, "links": links}


if __name__ == "__main__":
    d = read(sys.argv[1])
    print(d["magic"], len(d["nodes"]), "nodes", len(d["edges"]), "edges", len(d["lines"]), "lines", len(d["links"]), "links")
    for i, l in enumerate(d["lines"]):
        names = [d["nodes"][s].get("name", "?") for s in l["stops"]]
        print(i, repr(l["name"]), l.get("symbol"), l["colour"], len(l["stops"]), "stops", len(l["path"]), "edges", names[0], "->", names[-1])
