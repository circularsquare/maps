"""T-5597: Zen Maru Gothic Regular with the letters it lacks, for the map's place names.

    ..\venv\Scripts\python.exe pipeline\zenmaru_ext.py [--src TTF] [--out TTF] [--json]

Adds every Vietnamese letter, Latin Extended-A (U+0100-017F) and Romanian s and t with comma below to the cached
upstream TTF (data/raw/glyphs/ttf, fetched by glyphs.py) and writes it as "Zen Maru Gothic TW" to
data/raw/glyphs/ext/, a folder glyphs.py never clears. Plan, licence and checks: research/font-extension.md.

MapLibre draws one glyph per code point with no mark positioning, so every new letter is a precomposed glyph: the
base letter plus mark components, placed with the font's own anchors (its GPOS mark lookup) where it has them and
from the outline elsewhere. Marks the font lacks are drawn as round-ended strokes (skia-pathops), or reuse its own
shapes (the caron is its circumflex upside down, comma below is its comma). Capitals with two marks use a flatter
circumflex or breve and a smaller tone mark, with acute, grave and hook set beside the circumflex, so no glyph rises
above the font's 1160 ascent.
"""
import argparse
import json
import pathlib
import sys
import unicodedata

import pathops
from fontTools.pens.areaPen import AreaPen
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables._g_l_y_f import Glyph, GlyphComponent

HERE = pathlib.Path(__file__).resolve().parent.parent
SRC = HERE / "data" / "raw" / "glyphs" / "ttf" / "ZenMaruGothic-Regular.ttf"
OUT = HERE / "data" / "raw" / "glyphs" / "ext" / "ZenMaruGothic-TW-Regular.ttf"

FAMILY = "Zen Maru Gothic TW"
PS_NAME = "ZenMaruGothicTW-Regular"
NOTE = ("Zen Maru Gothic Regular 1.002 with Vietnamese, Latin Extended-A and Romanian letters added for "
        "trainworld (2026); the added marks are drawn to match.")

# Zen Maru Gothic 1.002, 1000 units per em. Its top marks sit on a 479 anchor (x-height); capitals raise them 221.
ASCENT, DESCENT = 1160, -288
XH, CAP, ASC = 479, 700, 722
VERT_ORIGIN = 880          # vmtx top side bearing = 880 - yMax, as in the upstream glyphs
MARK_W = 52                # stroke of the drawn marks; the font's acute and circumflex measure 55-60 mid-stroke
BAR_W = 58                 # its horizontal strokes (E, H, t bars)
STACK_TONE = 0.82          # tone marks above or beside a circumflex or breve
CAP_STACK_FLAT = 0.78      # circumflex under a tone mark on capitals (the breve has its own flatter drawing)
STACK_GAP = 36             # least ink-to-ink gap between two stacked marks
BELOW_GAP = 40             # least gap between a mark below and its letter
BESIDE = {"acute": 75, "hook": 75, "grave": 55}   # how far a tone beside a circumflex reaches back over it

LETTERS_EXTA = range(0x100, 0x180)
LETTERS_RO = range(0x218, 0x21C)

MARK_OF = {0x300: "grave", 0x301: "acute", 0x302: "circumflex", 0x303: "tilde", 0x304: "macron", 0x306: "breve",
           0x307: "dotabove", 0x308: "dieresis", 0x309: "hook", 0x30A: "ring", 0x30B: "dblacute", 0x30C: "caron",
           0x31B: "horn", 0x323: "dotbelow", 0x326: "commabelow", 0x327: "cedilla", 0x328: "ogonek"}
BOTTOM = {"dotbelow", "commabelow", "cedilla", "ogonek"}
TONES = {"grave", "acute", "hook", "tilde"}
# Marks the font already has (glyph name), and the code point each new mark glyph is mapped to.
OLD_MARKS = {"grave": "gravecomb", "acute": "acutecomb", "circumflex": "uni0302", "tilde": "tildecomb",
             "dieresis": "uni0308", "dotabove": "uni0307", "ring": "uni030A", "cedilla": "uni0327"}
NEW_MARKS = {"macron": 0x304, "breve": 0x306, "hook": 0x309, "dblacute": 0x30B, "caron": 0x30C, "horn": 0x31B,
             "turnedcomma": 0x312, "dotbelow": 0x323, "commabelow": 0x326, "ogonek": 0x328}
MARK_GLYPH = {**OLD_MARKS, **{k: f"uni{cp:04X}" for k, cp in NEW_MARKS.items()}}

# Hand-set positions on bases with no anchor, read off this font's outlines (stems: l h k 74-135, d 432-493,
# t 133-193, u right 383-444, n right 393-453, N right 540-602, j 84-145).
TOP_X = {"h": 104.5, "l": 104.5, "r": 190, "L": 175, "J": 419, "j": 114.5}
BOTTOM_X = {"r": 105.5, "l": 104.5, "t": 200, "L": 300}
OGONEK_X = {"a": 412, "e": 300, "A": 598, "E": 380, "I": 114.5, "i": 121, "U": 330, "u": 413.5}
HORN_AT = {"o": (405, 396), "u": (413.5, 420), "O": (570, 585), "U": (545, 640)}
UPRIGHT_CARON_AT = {"d": (513, 732), "l": (155, 732), "t": (223, 732), "L": (205, 700)}  # its left and top
COMMA_ACCENT = set("GKLNRgklnr")                           # cedilla in Unicode, drawn as a comma


def vietnamese():
    out = {"đ", "Đ"}
    for b in "aăâeêioôơuưy":
        for c in (b, b.upper()):
            for tone in ("", "̀", "́", "̉", "̃", "̣"):
                s = unicodedata.normalize("NFC", c + tone)
                assert len(s) == 1, s
                if s not in "aeiouyAEIOUY":
                    out.add(s)
    return {ord(c) for c in out}


def wanted():
    """Every letter the map font should carry, whether upstream has it or not."""
    return sorted(vietnamese() | set(LETTERS_EXTA) | set(LETTERS_RO))


def decompose(ch):
    """(base letter, [mark kinds]) by canonical decomposition, or None for a letter that does not split."""
    d = unicodedata.decomposition(ch)
    if not d or d.startswith("<"):
        return None
    parts = [chr(int(h, 16)) for h in d.split()]
    inner = decompose(parts[0])
    base, marks = inner if inner else (parts[0], [])
    return base, marks + [MARK_OF[ord(m)] for m in parts[1:]]


# ---- outlines ----

def rect(x0, y0, x1, y1):
    p = pathops.Path()
    p.moveTo(x0, y0)
    p.lineTo(x1, y0)
    p.lineTo(x1, y1)
    p.lineTo(x0, y1)
    p.close()
    return p


def circle(cx, cy, r):
    return stroke([(cx, cy), (cx + 0.01, cy)], 2 * r)


def stroke(points, width):
    """A centre line stroked with round ends: points are (x, y) for a line or (c1x, c1y, c2x, c2y, x, y) for a cubic."""
    p = pathops.Path()
    p.moveTo(*points[0])
    for pt in points[1:]:
        p.lineTo(*pt) if len(pt) == 2 else p.cubicTo(*pt)
    p.stroke(width, pathops.LineCap.ROUND_CAP, pathops.LineJoin.ROUND_JOIN, 4)
    p.convertConicsToQuads()
    return clean(p)


def clean(p):
    p = pathops.simplify(p, clockwise=True)
    p.convertConicsToQuads()
    return p


def union(*ps):
    out = ps[0]
    for p in ps[1:]:
        out = pathops.op(out, p, pathops.PathOp.UNION)
    return clean(out)


def clip(p, box):
    return clean(pathops.op(p, box, pathops.PathOp.INTERSECTION))


def clear(a, b, gap):
    """True when outlines a and b stay at least gap apart."""
    ring = moved(a)
    ring.stroke(2 * gap, pathops.LineCap.ROUND_CAP, pathops.LineJoin.ROUND_JOIN, 4)
    ring.convertConicsToQuads()
    return abs(area(clip(union(a, ring), b))) < 1


def moved(p, dx=0.0, dy=0.0, sx=1.0, sy=1.0, ox=0.0, oy=0.0):
    """p scaled by (sx, sy) about (ox, oy), then moved by (dx, dy)."""
    out = pathops.Path()
    p.draw(TransformPen(out.getPen(), (sx, 0, 0, sy, ox - sx * ox + dx, oy - sy * oy + dy)))
    return clean(out)


def to_glyph(p, glyf):
    pen = TTGlyphPen(None)
    p.draw(Cu2QuPen(pen, 1.0))
    g = pen.glyph()
    g.recalcBounds(glyf)
    return g


# ---- the font ----

class Ext:
    def __init__(self, src):
        self.font = TTFont(src)
        self.glyf = self.font["glyf"]
        self.gs = self.font.getGlyphSet()
        self.cmap = self.font.getBestCmap()
        self.paths = {}          # outlines of the new simple glyphs
        self.anchor = {}         # mark glyph -> (x, y)
        self.added = {}          # code point -> glyph name
        self._read_anchors()
        self.cw = area(self.path("period")) < 0

    def _read_anchors(self):
        self.top, self.bottom = {}, {}
        mb = self.font["GPOS"].table.LookupList.Lookup[1].SubTable[0]   # the mark feature's MarkBasePos
        for g, rec in zip(mb.MarkCoverage.glyphs, mb.MarkArray.MarkRecord):
            self.anchor[g] = (rec.MarkAnchor.XCoordinate, rec.MarkAnchor.YCoordinate)
        for g, rec in zip(mb.BaseCoverage.glyphs, mb.BaseArray.BaseRecord):
            a = rec.BaseAnchor
            if a[0]:
                self.top[g] = (a[0].XCoordinate, a[0].YCoordinate)
            if a[1]:
                self.bottom[g] = (a[1].XCoordinate, a[1].YCoordinate)

    def name(self, ch):
        return self.added.get(ord(ch)) or self.cmap[ord(ch)]

    def path(self, name):
        if name in self.paths:
            return self.paths[name]
        p = pathops.Path()
        self.gs[name].draw(p.getPen())
        return clean(p)

    def bbox(self, name):
        g = self.glyf[name]
        g.recalcBounds(self.glyf)
        return g.xMin, g.yMin, g.xMax, g.yMax

    def adv(self, name):
        return self.font["hmtx"][name][0]

    def _store(self, name, g, adv, cp, mark):
        self.glyf[name] = g
        g.recalcBounds(self.glyf)
        self.font["hmtx"][name] = (int(round(adv)), g.xMin)
        self.font["vmtx"][name] = (1000, VERT_ORIGIN - g.yMax)
        self.font["GDEF"].table.GlyphClassDef.classDefs[name] = 3 if mark else 1
        if cp is not None:
            self.added[cp] = name

    def add_outline(self, name, p, adv, cp=None, mark=False):
        self.paths[name] = p
        self._store(name, to_glyph(p, self.glyf), adv, cp, mark)
        return name

    def add_mark(self, name, p, anchor, cp=None):
        self.anchor[name] = anchor
        return self.add_outline(name, p, 0, cp, mark=True)

    def add_composite(self, name, parts, adv, cp):
        g = Glyph()
        g.numberOfContours = -1
        g.components = []
        for i, (gname, dx, dy) in enumerate(parts):
            c = GlyphComponent()
            c.glyphName, c.x, c.y = gname, int(round(dx)), int(round(dy))
            c.flags = 0x4 | (0x200 if i == 0 and dx == 0 and dy == 0 and adv == self.adv(gname) else 0)
            g.components.append(c)
        self._store(name, g, adv, cp, False)
        return name


def area(p):
    pen = AreaPen()
    p.draw(pen)
    return pen.value


def glyph_name(cp):
    return f"uni{cp:04X}"


# ---- marks ----

def build_marks(x):
    """The marks the font lacks, plus flatter and smaller forms for stacks; the mark anchor is where it meets the
    base (y 479 for marks above, as the font's own, 0 for marks below)."""
    a, g, top = x.anchor, MARK_GLYPH, (200, XH)
    x.add_mark(g["macron"], stroke([(88, 612), (312, 612)], 50), top, NEW_MARKS["macron"])
    x.add_mark(g["breve"], stroke([(92, 675), (97, 528, 303, 528, 308, 675)], MARK_W), top, NEW_MARKS["breve"])
    x.add_mark(g["breve"] + ".cap", stroke([(100, 650), (105, 550, 295, 550, 300, 650)], MARK_W), top)
    hook = stroke([(150, 665), (150, 707, 178, 728, 212, 728), (247, 728, 272, 706, 272, 676),
                   (272, 644, 248, 630, 214, 623), (214, 566)], 48)
    x.add_mark(g["hook"], hook, (205, XH), NEW_MARKS["hook"])
    x.add_mark(g["dblacute"], union(stroke([(118, 560), (178, 712)], 48), stroke([(250, 560), (310, 712)], 48)), top,
               NEW_MARKS["dblacute"])
    circ = x.path(g["circumflex"])
    c0, c1 = x.bbox(g["circumflex"])[1::2]
    x.add_mark(g["caron"], moved(circ, sy=-1, oy=(c0 + c1) / 2), a[g["circumflex"]], NEW_MARKS["caron"])
    x.add_mark(g["circumflex"] + ".cap", moved(circ, sy=CAP_STACK_FLAT, oy=c0), a[g["circumflex"]])
    dot = x.bbox(g["dotabove"])
    x.add_mark(g["dotbelow"], moved(x.path(g["dotabove"]), dy=-55 - dot[3]), (a[g["dotabove"]][0], 0),
               NEW_MARKS["dotbelow"])
    comma = moved(x.path("comma"), sx=0.75, sy=0.75)
    b = comma.bounds
    x.add_mark(g["commabelow"], moved(comma, dy=-45 - b[3]), ((b[0] + b[2]) / 2, 0), NEW_MARKS["commabelow"])
    turned = moved(comma, sx=-1, sy=-1)
    b = turned.bounds
    x.add_mark(g["turnedcomma"], moved(turned, dy=536 - b[1]), ((b[0] + b[2]) / 2, XH), NEW_MARKS["turnedcomma"])
    x.add_mark(g["ogonek"], stroke([(200, 30), (190, -20, 140, -55, 140, -110), (140, -155, 175, -178, 225, -170)],
                                   50), (200, 0), NEW_MARKS["ogonek"])
    horn = stroke([(0, 0), (50, 5, 85, 40, 85, 110)], MARK_W)    # drawn from where it leaves the bowl or stem
    x.add_mark(g["horn"], moved(horn, dx=HORN_AT["o"][0], dy=HORN_AT["o"][1]), HORN_AT["o"], NEW_MARKS["horn"])
    x.add_mark(g["horn"] + ".cap", moved(horn, sx=1.2, sy=1.2, dx=HORN_AT["O"][0], dy=HORN_AT["O"][1]), HORN_AT["O"])
    x.add_mark("caron.alt", moved(x.path("quoteright"), sx=0.8, sy=0.8), (0, 0))
    for kind in TONES:
        b = x.bbox(g[kind])
        x.add_mark(g[kind] + ".st", moved(x.path(g[kind]), sx=STACK_TONE, sy=STACK_TONE, ox=a[g[kind]][0], oy=b[1]),
                   a[g[kind]])


# ---- letters ----

def top_anchor(x, base, bname):
    y = CAP if base.isupper() else (ASC if x.bbox(bname)[3] > 600 else XH)
    if base in TOP_X:
        return TOP_X[base], y
    if bname in x.top:
        return x.top[bname]
    x0, _, x1, _ = x.bbox(bname)
    return (x0 + x1) / 2, y


def bottom_anchor(x, base, bname):
    if base in BOTTOM_X:
        return BOTTOM_X[base], 0
    if bname in x.bottom:
        return x.bottom[bname]
    x0, _, x1, _ = x.bbox(bname)
    return (x0 + x1) / 2, 0


def stack(x, first, tone, beside):
    """Where the tone mark goes relative to the first mark: beside a circumflex, reaching back over its right arm
    by beside units, or centred above; then as low as it sits STACK_GAP clear of it."""
    fp, tp = x.path(first), x.path(tone)
    fb, tb = fp.bounds, tp.bounds
    rx = fb[2] - beside - tb[0] if beside else x.anchor[first][0] - x.anchor[tone][0]
    ry = fb[3] - (70 if beside else 60) - tb[1]
    while not clear(fp, moved(tp, dx=rx, dy=ry), STACK_GAP):
        ry += 4
    return rx, ry


def compose(x, cp):
    """A letter that splits into a base and marks, as a composite of the base and its mark glyphs."""
    ch = chr(cp)
    base, kinds = decompose(ch)
    if ch.lower() == "ģ":
        kinds = ["turnedcomma"] if ch.islower() else ["commabelow"]
    elif base in COMMA_ACCENT:
        kinds = ["commabelow" if k == "cedilla" else k for k in kinds]
    top = [k for k in kinds if k not in BOTTOM and k != "horn"]
    bottom = [k for k in kinds if k in BOTTOM]
    bname = x.name(base)
    if top and base == "i":
        bname = "dotlessi"
    if top and base == "j":
        bname = "uni0237"
    parts = [(bname, 0, 0)]
    upper = base.isupper()
    if top == ["caron"] and base in UPRIGHT_CARON_AT:
        left, top_y = UPRIGHT_CARON_AT[base]
        b = x.bbox("caron.alt")
        parts.append(("caron.alt", left - b[0], top_y - b[3]))
        return fit(x, cp, parts, bname)
    if top:
        tx, ty = top_anchor(x, base, bname)
        first = MARK_GLYPH[top[0]]
        if len(top) == 2 and upper:
            first += ".cap"
        ax, ay = x.anchor[first]
        o1 = (tx - ax, ty - ay)
        parts.append((first, *o1))
        if len(top) == 2:
            tone = MARK_GLYPH[top[1]] + ".st"
            rx, ry = stack(x, first, tone, BESIDE.get(top[1]) if top[0] == "circumflex" else None)
            parts.append((tone, o1[0] + rx, o1[1] + ry))
    for k in bottom:
        if k == "ogonek":
            parts.append(("uni0328", OGONEK_X[base] - 200, 0))
            continue
        mark = MARK_GLYPH[k]
        bx, by = bottom_anchor(x, base, bname)
        ax, ay = x.anchor[mark]
        dx = bx - ax
        while not clear(x.path(bname), moved(x.path(mark), dx=dx, dy=by - ay), BELOW_GAP):
            dx += 5             # a descender in the way (y): the mark moves right of it
        parts.append((mark, dx, by - ay))
    if "horn" in kinds:
        hx, hy = HORN_AT[base]
        horn = "uni031B.cap" if upper else "uni031B"
        ax, ay = x.anchor[horn]
        parts.append((horn, hx - ax, hy - ay))
    if "horn" in kinds:
        return fit(x, cp, parts, bname)
    return x.add_composite(glyph_name(cp), parts, x.adv(bname), cp)


def widen(x, bname, xmin, xmax):
    """For a letter whose ink sticks out sideways past its base (horn, upright caron, bars): how far to shift it
    right and its new advance, keeping the base's side bearings (each at most 40)."""
    x0, _, x1, _ = x.bbox(bname)
    adv = x.adv(bname)
    shift = max(0, min(x0, 40) - xmin)
    return shift, max(adv + shift, xmax + shift + min(adv - x1, 40))


def fit(x, cp, parts, bname):
    shift, adv = widen(x, bname, min(x.bbox(g)[0] + dx for g, dx, _ in parts),
                       max(x.bbox(g)[2] + dx for g, dx, _ in parts))
    return x.add_composite(glyph_name(cp), [(g, dx + shift, dy) for g, dx, dy in parts], adv, cp)


def fit_outline(x, cp, p, bname):
    shift, adv = widen(x, bname, p.bounds[0], p.bounds[2])
    return x.add_outline(glyph_name(cp), moved(p, dx=shift), adv, cp)


def build_specials(x):
    """The letters that do not split into a base and marks."""
    P = x.path
    bar = lambda x0, x1, y: stroke([(x0, y), (x1, y)], BAR_W)
    fit_outline(x, 0x111, union(P("d"), bar(337, 508, 610)), "d")                     # đ
    fit_outline(x, 0x110, union(P("D"), bar(40, 250, 350)), "D")                      # Đ
    fit_outline(x, 0x127, union(P("h"), bar(24, 214, 610)), "h")                      # ħ
    fit_outline(x, 0x126, union(P("H"), bar(50, 633, 545)), "H")                      # Ħ
    fit_outline(x, 0x167, union(P("t"), bar(73, 253, 260)), "t")                      # ŧ
    fit_outline(x, 0x166, union(P("T"), bar(180, 420, 330)), "T")                     # Ŧ
    fit_outline(x, 0x142, union(P("l"), stroke([(24, 320), (185, 470)], BAR_W)), "l")      # ł
    fit_outline(x, 0x141, union(P("L"), stroke([(30, 255), (210, 425)], BAR_W)), "L")     # Ł
    # dotless j (for ĵ), kra, eng, long s, cut from the font's own letters
    x.add_outline("uni0237", clip(P("j"), rect(-500, -500, 1000, 530)), x.adv("j"))
    k = P("k")
    x.add_outline(glyph_name(0x138), union(clip(k, union(rect(-500, -500, 1000, 448.5), rect(140, -500, 1000, 2000))),
                                           circle(104.5, 448.5, 30.5)), x.adv("k"), 0x138)
    tail = clip(P("j"), rect(-500, -500, 1000, 300))
    fit_outline(x, 0x14B, union(P("n"), moved(tail, dx=423 - 114.5)), "n")              # ŋ
    fit_outline(x, 0x14A, union(P("N"), moved(tail, dx=571 - 114.5)), "N")              # Ŋ
    f = P("f")
    s = clip(f, union(rect(-500, 479, 1000, 2000), rect(127, -500, 192, 2000)))
    x.add_outline(glyph_name(0x17F), moved(s, dx=-60), x.adv("f") - 60, 0x17F)          # ſ
    # pairs
    dot = x.bbox("periodcentered")
    dcx, dcy = (dot[0] + dot[2]) / 2, (dot[1] + dot[3]) / 2
    x.add_composite(glyph_name(0x13F), [("L", 0, 0), ("periodcentered", 290 - dcx, 350 - dcy)], x.adv("L"), 0x13F)
    lx = x.adv("l") + 30
    x.add_composite(glyph_name(0x140), [("l", 0, 0), ("periodcentered", lx - dcx, 300 - dcy)],
                    lx + (dot[2] - dot[0]) / 2 + 45, 0x140)
    x.add_composite(glyph_name(0x132), [("I", 0, 0), ("J", x.adv("I") - 10, 0)], x.adv("I") - 10 + x.adv("J"), 0x132)
    x.add_composite(glyph_name(0x133), [("i", 0, 0), ("j", x.adv("i"), 0)], x.adv("i") + x.adv("j"), 0x133)
    x.add_composite(glyph_name(0x149), [("quoteright", 0, 0), ("n", 140, 0)], 140 + x.adv("n"), 0x149)


def rename(font):
    names = font["name"]
    for rec in names.names:
        s = rec.toUnicode()
        if rec.nameID in (1, 4):
            rec.string = s.replace("Zen Maru Gothic", FAMILY)
        elif rec.nameID in (3, 6):
            rec.string = s.replace("ZenMaruGothic-Regular", PS_NAME)
        elif rec.nameID == 5:
            rec.string = s + "; TW"
    names.setName(NOTE, 10, 3, 1, 0x409)


def build(src=SRC):
    x = Ext(src)
    assert x.cw, "expected clockwise TrueType outlines"
    build_marks(x)
    build_specials(x)
    for cp in wanted():
        if cp in x.cmap or cp in x.added:
            continue
        if decompose(chr(cp)) is None:
            raise SystemExit(f"U+{cp:04X} {chr(cp)} has no decomposition and no hand-built glyph")
        compose(x, cp)
    f = x.font
    for t in f["cmap"].tables:
        if t.isUnicode():
            t.cmap.update(x.added)
    f.setGlyphOrder(list(x.glyf.glyphOrder))
    if "DSIG" in f:
        del f["DSIG"]
    os2 = f["OS/2"]
    os2.recalcUnicodeRanges(f)
    os2.ulCodePageRange1 |= (1 << 1) | (1 << 4) | (1 << 7) | (1 << 8)   # Latin 2, Turkish, Baltic, Vietnamese
    rename(f)
    return x


def report(x):
    glyf = x.glyf
    rows = []
    for cp, name in sorted(x.added.items()):
        g = glyf[name]
        g.recalcBounds(glyf)
        rows.append({"cp": f"U+{cp:04X}", "ch": chr(cp), "glyph": name, "adv": x.font["hmtx"][name][0],
                     "y": [g.yMin, g.yMax]})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=pathlib.Path, default=SRC)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--json", action="store_true", help="print every added glyph's advance and height")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    x = build(a.src)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    x.font.save(a.out)
    rows = report(x)
    letters = [r for r in rows if unicodedata.category(r["ch"]).startswith("L")]
    top = max(rows, key=lambda r: r["y"][1])
    print(f"{a.out}: {len(letters)} letters and {len(rows) - len(letters)} marks added; "
          f"tallest {top['ch']} {top['y'][1]}, ceiling {ASCENT}")
    if a.json:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
