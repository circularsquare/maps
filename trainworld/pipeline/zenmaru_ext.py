"""T-5597, T-5623: Zen Maru Gothic with the letters it lacks, for the map's place names and the page's text.

    ..\venv\Scripts\python.exe pipeline\zenmaru_ext.py [--json]

Adds every Vietnamese letter, Latin Extended-A (U+0100-017F) and Romanian s and t with comma below to the cached
upstream Regular and Bold TTFs (data/raw/glyphs/ttf, fetched by glyphs.py), and writes their Latin to
app/public/fonts/ZenMaruGothicTW-{400,700}.woff2 as "Zen Maru Gothic TW" (game/fonts.ts). glyphs.py renders the
map's tiles from the same Regular build. Plan, licence and checks: research/font-extension.md.

MapLibre draws one glyph per code point with no mark positioning, so every new letter is a precomposed glyph: the
base letter plus mark components, placed with the font's own anchors (its GPOS mark lookup) where it has them and
from the outline elsewhere. Marks the font lacks are drawn as round-ended strokes (skia-pathops), or reuse its own
shapes (the caron is its circumflex upside down, comma below is its comma). Capitals with two marks use a flatter
circumflex or breve and a smaller tone mark, with acute, grave and hook set beside the circumflex, so no glyph rises
above the font's 1160 ascent.
"""
import argparse
import copy
import json
import pathlib
import sys
import unicodedata

import pathops
from fontTools import subset
from fontTools import unicodedata as ud
from fontTools.pens.areaPen import AreaPen
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables._g_l_y_f import Glyph, GlyphComponent

HERE = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = HERE / "data" / "raw" / "glyphs" / "ttf"
WEB_OUT = HERE / "app" / "public" / "fonts"

# the drawn marks' stroke: Regular's own acute and circumflex measure 55-60 mid-stroke, Bold's marks about 25 more
MARK_STROKE = {"Regular": 52, "Bold": 80}
WEB_WEIGHT = {"Regular": 400, "Bold": 700}

FAMILY = "Zen Maru Gothic TW"
NOTE = ("Zen Maru Gothic {} 1.002 with Vietnamese, Latin Extended-A and Romanian letters added for "
        "trainworld (2026); the added marks are drawn to match.")

# The web fonts take Latin letters, digits, punctuation and signs only, from these blocks: everything else falls to the
# next face in the page's stack (ui/style.css), so Cyrillic, Greek, kana, hanzi and CJK punctuation stay whole.
WEB_BLOCKS = [(0x20, 0x36F), (0x1D00, 0x1EFF), (0x2000, 0x206F), (0x20A0, 0x214F), (0x2190, 0x2193),
              (0x2212, 0x2215), (0x2C60, 0x2C7F), (0xA720, 0xA7FF), (0xFB00, 0xFB06)]
# Line box of the web fonts, near Nunito's: with upstream's 1160/-288 text sits low in buttons and rows.
WEB_ASCENT, WEB_DESCENT = 1050, -350

# Zen Maru Gothic 1.002, 1000 units per em. Its top marks sit on a 479 anchor (x-height); capitals raise them 221.
ASCENT, DESCENT = 1160, -288
XH, CAP, ASC = 479, 700, 722
VERT_ORIGIN = 880          # vmtx top side bearing = 880 - yMax, as in the upstream glyphs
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
    def __init__(self, src, style):
        self.font = TTFont(src, recalcTimestamp=False)     # a rebuild writes the same bytes
        self.mark_w = MARK_STROKE[style]
        self.kern_as = {}        # new glyph -> (base, kerns as it on the left, on the right)
        self.glyf = self.font["glyf"]
        self.gs = self.font.getGlyphSet()
        self.cmap = self.font.getBestCmap()
        self.paths = {}          # outlines of the new simple glyphs
        self.anchor = {}         # mark glyph -> (x, y)
        self.added = {}          # code point -> glyph name
        self._read_anchors()
        self.cw = area(self.path("period")) < 0
        self.bar_w = self.spans("H", 300, upright=True)[0]
        self.bar_w = self.bar_w[1] - self.bar_w[0]          # its horizontal strokes (E, H, t bars)
        self._place()

    def spans(self, ch, at, upright=False):
        """The ink intervals of a letter along the line y = at (or x = at when upright)."""
        line = rect(at - 0.5, -500, at + 0.5, 1500) if upright else rect(-500, at - 0.5, 1500, at + 0.5)
        cut = pathops.op(self.path(self.name(ch)), line, pathops.PathOp.INTERSECTION)
        i = 1 if upright else 0
        return sorted((c.bounds[i], c.bounds[i + 2]) for c in cut.contours)

    def stem(self, ch, side=0, y=150):
        """(left, right) of a letter's first (side 0) or last (-1) upright stroke at height y."""
        return self.spans(ch, y)[side]

    def mid(self, ch, side=0, y=150):
        return sum(self.stem(ch, side, y)) / 2

    def _place(self):
        """Positions on bases with no anchor, measured from this weight's stems and letter boxes."""
        mid, stem = self.mid, self.stem
        right = lambda c: self.bbox(self.name(c))[2]
        self.top_x = {"h": mid("h"), "l": mid("l"), "r": mid("r") + 85, "L": mid("L") + 60, "J": mid("J", -1, 350),
                      "j": mid("j")}
        self.bottom_x = {"r": mid("r"), "l": mid("l"), "t": mid("t") + 37, "L": right("L") - 232}
        self.ogonek_x = {"a": mid("a", -1), "e": right("e") - 178, "A": right("A") - 34, "E": right("E") - 151,
                         "I": mid("I"), "i": mid("i"), "U": right("U") - 246, "u": mid("u", -1, 350)}
        self.horn_at = {"o": (right("o") - 87, 396), "u": (mid("u", -1, 350), 420), "O": (right("O") - 116, 585),
                        "U": (mid("U", -1, 600), 640)}
        self.caron_at = {"d": (stem("d", -1, 600)[1] + 20, 732), "l": (stem("l")[1] + 20, 732),   # its left and top
                         "t": (stem("t")[1] + 30, 732), "L": (stem("L")[1] + 60, 700)}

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

    def kerns_as(self, name, base, shift, adv):
        self.kern_as[name] = (base, shift == 0, int(round(adv - shift)) == self.adv(base))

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
    a, g, top, w = x.anchor, MARK_GLYPH, (200, XH), x.mark_w
    x.add_mark(g["macron"], stroke([(88, 612), (312, 612)], w - 2), top, NEW_MARKS["macron"])
    x.add_mark(g["breve"], stroke([(92, 675), (97, 528, 303, 528, 308, 675)], w), top, NEW_MARKS["breve"])
    x.add_mark(g["breve"] + ".cap", stroke([(100, 650), (105, 550, 295, 550, 300, 650)], w), top)
    hook = stroke([(150, 665), (150, 707, 178, 728, 212, 728), (247, 728, 272, 706, 272, 676),
                   (272, 644, 248, 630, 214, 623), (214, 566)], w - 4)
    x.add_mark(g["hook"], hook, (205, XH), NEW_MARKS["hook"])
    x.add_mark(g["dblacute"], union(stroke([(118, 560), (178, 712)], w - 4), stroke([(250, 560), (310, 712)], w - 4)),
               top, NEW_MARKS["dblacute"])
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
                                   w - 2), (200, 0), NEW_MARKS["ogonek"])
    horn = stroke([(0, 0), (50, 5, 85, 40, 85, 110)], w)    # drawn from where it leaves the bowl or stem
    o, big = x.horn_at["o"], x.horn_at["O"]
    x.add_mark(g["horn"], moved(horn, dx=o[0], dy=o[1]), o, NEW_MARKS["horn"])
    # scaled up about its start, with the stroke width the smaller horn has
    x.add_mark(g["horn"] + ".cap", moved(horn, sx=1.2, sy=1.2, dx=big[0], dy=big[1]), big)
    x.add_mark("caron.alt", moved(x.path("quoteright"), sx=0.8, sy=0.8), (0, 0))
    for kind in TONES:
        b = x.bbox(g[kind])
        x.add_mark(g[kind] + ".st", moved(x.path(g[kind]), sx=STACK_TONE, sy=STACK_TONE, ox=a[g[kind]][0], oy=b[1]),
                   a[g[kind]])


# ---- letters ----

def top_anchor(x, base, bname):
    y = CAP if base.isupper() else (ASC if x.bbox(bname)[3] > 600 else XH)
    if base in x.top_x:
        return x.top_x[base], y
    if bname in x.top:
        return x.top[bname]
    x0, _, x1, _ = x.bbox(bname)
    return (x0 + x1) / 2, y


def bottom_anchor(x, base, bname):
    if base in x.bottom_x:
        return x.bottom_x[base], 0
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
    if top == ["caron"] and base in x.caron_at:
        left, top_y = x.caron_at[base]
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
            parts.append(("uni0328", x.ogonek_x[base] - 200, 0))
            continue
        mark = MARK_GLYPH[k]
        bx, by = bottom_anchor(x, base, bname)
        ax, ay = x.anchor[mark]
        dx = bx - ax
        while not clear(x.path(bname), moved(x.path(mark), dx=dx, dy=by - ay), BELOW_GAP):
            dx += 5             # a descender in the way (y): the mark moves right of it
        parts.append((mark, dx, by - ay))
    if "horn" in kinds:
        hx, hy = x.horn_at[base]
        horn = "uni031B.cap" if upper else "uni031B"
        ax, ay = x.anchor[horn]
        parts.append((horn, hx - ax, hy - ay))
    if "horn" in kinds:
        return fit(x, cp, parts, bname)
    x.kerns_as(glyph_name(cp), bname, 0, x.adv(bname))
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
    x.kerns_as(glyph_name(cp), bname, shift, adv)
    return x.add_composite(glyph_name(cp), [(g, dx + shift, dy) for g, dx, dy in parts], adv, cp)


def fit_outline(x, cp, p, bname):
    shift, adv = widen(x, bname, p.bounds[0], p.bounds[2])
    x.kerns_as(glyph_name(cp), x.name(bname), shift, adv)
    return x.add_outline(glyph_name(cp), moved(p, dx=shift), adv, cp)


def build_specials(x):
    """The letters that do not split into a base and marks, placed from this weight's stems."""
    P, stem, mid = x.path, x.stem, x.mid
    bar = lambda x0, x1, y: stroke([(x0, y), (x1, y)], x.bar_w)
    barred = lambda cp, c, x0, x1, y: fit_outline(x, cp, union(P(c), bar(x0, x1, y)), c)
    d = stem("d", -1, 600)[1]
    barred(0x111, "d", d - 156, d + 15, 610)                                          # đ
    barred(0x110, "D", stem("D")[0] - 44, stem("D")[1] + 105, 350)                    # Đ
    barred(0x127, "h", stem("h")[0] - 50, stem("h")[1] + 79, 610)                     # ħ
    barred(0x126, "H", stem("H")[0] - 34, stem("H", -1)[1] + 34, 545)                 # Ħ
    barred(0x167, "t", stem("t")[0] - 60, stem("t")[1] + 60, 260)                     # ŧ
    barred(0x166, "T", stem("T")[0] - 88, stem("T")[1] + 89, 330)                     # Ŧ
    for cp, c, left, right, y0, y1 in ((0x142, "l", 80, 80, 320, 470), (0x141, "L", 85, 95, 255, 425)):   # ł Ł
        fit_outline(x, cp, union(P(c), stroke([(mid(c) - left, y0), (mid(c) + right, y1)], x.bar_w)), c)
    # dotless j (for ĵ), kra, eng, long s, cut from the font's own letters
    x.add_outline("uni0237", clip(P("j"), rect(-500, -500, 1000, 530)), x.adv("j"))
    k0, k1 = stem("k")
    x.add_outline(glyph_name(0x138), union(clip(P("k"), union(rect(-500, -500, 1000, 448.5),
                                                              rect(k1 + 5, -500, 1000, 2000))),
                                           circle((k0 + k1) / 2, 448.5, (k1 - k0) / 2)), x.adv("k"), 0x138)
    tail = clip(P("j"), rect(-500, -500, 1000, 300))
    for cp, c in ((0x14B, "n"), (0x14A, "N")):                                        # ŋ Ŋ
        fit_outline(x, cp, union(P(c), moved(tail, dx=mid(c, -1) - mid("j"))), c)
    f0, f1 = stem("f")
    s = clip(P("f"), union(rect(-500, XH, 1000, 2000), rect(f0 - 1, -500, f1 + 4, 2000)))
    x.add_outline(glyph_name(0x17F), moved(s, dx=-60), x.adv("f") - 60, 0x17F)          # ſ
    # pairs
    dot = x.bbox("periodcentered")
    dcx, dcy = (dot[0] + dot[2]) / 2, (dot[1] + dot[3]) / 2
    x.add_composite(glyph_name(0x13F), [("L", 0, 0), ("periodcentered", stem("L")[1] + 145 - dcx, 350 - dcy)],
                    x.adv("L"), 0x13F)
    lx = x.adv("l") + 30
    x.add_composite(glyph_name(0x140), [("l", 0, 0), ("periodcentered", lx - dcx, 300 - dcy)],
                    lx + (dot[2] - dot[0]) / 2 + 45, 0x140)
    x.add_composite(glyph_name(0x132), [("I", 0, 0), ("J", x.adv("I") - 10, 0)], x.adv("I") - 10 + x.adv("J"), 0x132)
    x.add_composite(glyph_name(0x133), [("i", 0, 0), ("j", x.adv("i"), 0)], x.adv("i") + x.adv("j"), 0x133)
    n = x.bbox("quoteright")[2] - 53
    x.add_composite(glyph_name(0x149), [("quoteright", 0, 0), ("n", n, 0)], n + x.adv("n"), 0x149)


# ---- kerning (browsers only: MapLibre ignores GPOS) ----

def kern_subtables(font):
    gpos = font["GPOS"].table
    used = {i for r in gpos.FeatureList.FeatureRecord if r.FeatureTag == "kern" for i in r.Feature.LookupListIndex}
    return [st for i in sorted(used) for st in gpos.LookupList.Lookup[i].SubTable]


def add_kerning(x):
    """Each new letter kerns as its base does on every side where its ink ends as the base's does."""
    order = x.font.getReverseGlyphMap(rebuild=True)
    firsts = {g: base for g, (base, _, right) in x.kern_as.items() if right}
    seconds = {g: base for g, (base, left, _) in x.kern_as.items() if left}
    for st in kern_subtables(x.font):
        cover = st.Coverage.glyphs
        if st.Format == 2:
            for defs, new in ((st.ClassDef1.classDefs, firsts), (st.ClassDef2.classDefs, seconds)):
                defs.update({g: defs[b] for g, b in new.items() if b in defs})
            st.Coverage.glyphs = sorted(set(cover) | {g for g, b in firsts.items() if b in cover}, key=order.get)
            continue
        sets = dict(zip(cover, st.PairSet))
        for ps in sets.values():
            by_second = {r.SecondGlyph: r for r in ps.PairValueRecord}
            for g, b in seconds.items():
                if b in by_second and g not in by_second:
                    r = copy.deepcopy(by_second[b])
                    r.SecondGlyph = g
                    ps.PairValueRecord.append(r)
            ps.PairValueRecord.sort(key=lambda r: order[r.SecondGlyph])
            ps.PairValueCount = len(ps.PairValueRecord)
        sets.update({g: copy.deepcopy(sets[b]) for g, b in firsts.items() if b in sets and g not in sets})
        st.Coverage.glyphs = sorted(sets, key=order.get)
        st.PairSet = [sets[g] for g in st.Coverage.glyphs]
        st.PairSetCount = len(st.PairSet)


def rename(font, style):
    names = font["name"]
    for rec in names.names:
        s = rec.toUnicode()
        if rec.nameID in (1, 4):
            rec.string = s.replace("Zen Maru Gothic", FAMILY)
        elif rec.nameID in (3, 6):
            rec.string = s.replace("ZenMaruGothic-", "ZenMaruGothicTW-")
        elif rec.nameID == 5:
            rec.string = s + "; TW"
    names.setName(NOTE.format(style), 10, 3, 1, 0x409)


def source(style="Regular"):
    return SRC_DIR / f"ZenMaruGothic-{style}.ttf"


def build(src=None, style="Regular"):
    x = Ext(src or source(style), style)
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
    add_kerning(x)
    if "DSIG" in f:
        del f["DSIG"]
    os2 = f["OS/2"]
    os2.recalcUnicodeRanges(f)
    os2.ulCodePageRange1 |= (1 << 1) | (1 << 4) | (1 << 7) | (1 << 8)   # Latin 2, Turkish, Baltic, Vietnamese
    rename(f, style)
    return x


# ---- web fonts ----

def tabular_digits(font):
    """Digits all one width and unkerned, as Nunito's were: the panels line figures up in columns, and upstream has
    no tabular set."""
    cmap, glyf, hmtx = font.getBestCmap(), font["glyf"], font["hmtx"]
    digits = [cmap[ord(c)] for c in "0123456789"]
    width = max(hmtx[g][0] for g in digits)
    for name in digits:
        g = glyf[name]
        assert not g.isComposite(), name
        g.coordinates.translate(((width - hmtx[name][0]) // 2, 0))
        g.recalcBounds(glyf)
        hmtx[name] = (width, g.xMin)
    for st in kern_subtables(font):
        if st.Format == 2:
            for defs in (st.ClassDef1.classDefs, st.ClassDef2.classDefs):
                for name in digits:
                    defs.pop(name, None)
            keep = [i for i, g in enumerate(st.Coverage.glyphs) if g not in digits]
        else:
            for ps in st.PairSet:
                ps.PairValueRecord = [r for r in ps.PairValueRecord if r.SecondGlyph not in digits]
                ps.PairValueCount = len(ps.PairValueRecord)
            keep = [i for i, g in enumerate(st.Coverage.glyphs) if g not in digits]
            st.PairSet = [st.PairSet[i] for i in keep]
            st.PairSetCount = len(st.PairSet)
        st.Coverage.glyphs = [st.Coverage.glyphs[i] for i in keep]


def web(x):
    """x's font cut to the page's web font (it is changed in place)."""
    f = x.font
    tabular_digits(f)
    keep = [cp for cp in f.getBestCmap()
            if any(a <= cp <= b for a, b in WEB_BLOCKS) and ud.script(chr(cp)) in ("Latn", "Zyyy", "Zinh")]
    options = subset.Options()
    options.layout_features = ["ccmp", "kern", "mark", "mkmk"]
    options.name_IDs = ["*"]                   # the copyright and licence lines the OFL asks to keep
    options.drop_tables += ["vhea", "vmtx"]
    options.recalc_timestamp = False
    cut = subset.Subsetter(options)
    cut.populate(unicodes=keep)
    cut.subset(f)
    hhea, os2 = f["hhea"], f["OS/2"]
    hhea.ascent = os2.sTypoAscender = os2.usWinAscent = WEB_ASCENT
    hhea.descent = os2.sTypoDescender = WEB_DESCENT
    os2.usWinDescent = -WEB_DESCENT
    hhea.lineGap = os2.sTypoLineGap = 0
    f.flavor = "woff2"
    return f


def write_web(sources=None, out=WEB_OUT):
    """The page's regular and bold. sources: style -> upstream TTF, by default the cached ones."""
    built = {}
    for style, weight in WEB_WEIGHT.items():
        x = build((sources or {}).get(style), style)
        built[style] = report(x)
        path = out / f"ZenMaruGothicTW-{weight}.woff2"
        web(x).save(path)
        print(f"{path}: {path.stat().st_size / 1000:.0f} KB")
    return built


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
    ap.add_argument("--json", action="store_true", help="print every added glyph's advance and height")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    for style, rows in write_web().items():
        letters = [r for r in rows if unicodedata.category(r["ch"]).startswith("L")]
        top = max(rows, key=lambda r: r["y"][1])
        print(f"{style}: {len(letters)} letters and {len(rows) - len(letters)} marks added; "
              f"tallest {top['ch']} {top['y'][1]}, ceiling {ASCENT}")
        if a.json:
            for r in rows:
                print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
