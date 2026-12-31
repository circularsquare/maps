"""Station and line names from OSM tags and platform numbers."""
import math
import re
import unicodedata
from collections import defaultdict

from realconfig import PLACE_M

# a route numbers its platforms when this many of its places have two different bare numbers; airport terminals and
# numbered sectors reach 1
PLATFORMED = 2
# regions whose names in Han characters read as Mandarin (not Japan: kanji read otherwise)
HANZI_REGIONS = {"cn", "hk", "tw"}


def latin(s):
    """Every letter of `s` is a Latin one (digits, spaces and marks pass)."""
    letters = [ch for ch in s if ch.isalpha()]
    return bool(letters) and all("LATIN" in unicodedata.name(ch, "") for ch in letters)


CYR = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюяіїєґ",
               ["a", "b", "v", "g", "d", "e", "yo", "zh", "z", "i", "y", "k", "l", "m", "n", "o", "p", "r", "s", "t", "u", "f", "kh", "ts",
                "ch", "sh", "shch", "", "y", "", "e", "yu", "ya", "i", "yi", "ye", "g"]))


def translit(s):
    """Cyrillic in Latin letters (BGN/PCGN, simplified), other letters as they are."""
    out = []
    for ch in s:
        lo = ch.lower()
        if lo in CYR:
            v = CYR[lo]
            out.append(v[:1].upper() + v[1:] if ch != lo else v)
        else:
            out.append(ch)
    return "".join(out)


LATIN_TAGS = ("name:en", "int_name", "name:latin")
_NUMBER = r"(?:[0-9]{1,2}\s?[a-z]?|[a-z])"
# the words are those the shipped and trial cities' stop names use
PLATFORM = re.compile(
    r"[\s,(\[\-–]+(?:platforms?|platfrom|voie|v[ií]a|gleis|peron)(?:\.?\s+|\.?(?=[0-9]))" + _NUMBER +
    r"(?:\s*[&/,\-–・･]\s*" + _NUMBER + r")*\s*[)\]]?$"
    r"|(?<=駅).+方面のりば$|[\s(（]*[0-9０-９]{1,2}(?:[・･][0-9０-９]{1,2})*\s*(?:番線|番のりば)[)）]?$", re.I)
# whitespace only, no comma or bracket: "проспект, 11" is a house number, "(Line 1)" a line
BARE = re.compile(r"^([^()（）]*[^\d\s,()（）])\s+([0-9]{1,2}[a-d]?)$", re.I)


def unplatformed(name, *, keep_eki=False):
    """`name` without an ending that says it is a platform ("Epping Station, Platform 1" is "Epping")."""
    m = PLATFORM.search(name)
    if not m or not m.start():
        return name
    base = re.sub(r"(\s+railway)?\s+station$", "", name[:m.start()], flags=re.I)
    return (base if keep_eki else base.removesuffix("駅")) or base or name


def place_names(stops, routes, k):
    """The stops whose names end in a platform, as {id: (tags with the ending off each name, lon, lat)}. A worded
    ending always is one. A bare number is one only on evidence: a route (`routes`, {route key: its stop ids inside the
    pack}) has PLATFORMED places with two different numbers within PLACE_M; then every bare number on its stops is,
    and on any stop of the same name within PLACE_M of one. `k` is cos(latitude)."""
    def bare(r):
        name = stops[r][0].get("name", "").strip()
        return BARE.match(name) if unplatformed(name) == name else None  # "Atocha - Vía 1" says so itself

    def near(a, b):
        return math.hypot((a[1] - b[1]) * k, a[2] - b[2]) * 111195.0 < PLACE_M
    numbered = defaultdict(list)  # name without its number -> stops whose number is a platform's
    for ids in routes.values():
        ends = defaultdict(list)
        for r in ids:
            m = r in stops and bare(r)
            if m:
                ends[m[1]].append((m[2].lower(), stops[r]))
        if sum(any(a != b and near(x, y) for a, x in v for b, y in v) for v in ends.values()) >= PLATFORMED:
            for name, v in ends.items():
                numbered[name] += [s for _, s in v]
    out = {}
    for r, s in stops.items():
        tags = s[0]
        new = {t: unplatformed(tags[t]) for t in ("name", *LATIN_TAGS) if tags.get(t)}
        m = bare(r)
        if m and any(near(s, q) for q in numbered.get(m[1], ())):
            for t, v in new.items():
                n = BARE.match(v.strip())
                if n and n[2].lower() == m[2].lower():
                    new[t] = n[1]
        if any(v != tags[t] for t, v in new.items()):
            out[r] = ({**tags, **new}, *s[1:])
    return out


def pick_name(t, cc=""):
    n = t.get("name", "")
    if not n or latin(n):
        return n
    for k in LATIN_TAGS:
        v = t.get(k, "")
        if v and latin(v):
            return v
    v = translit(n)
    if latin(v):
        return v
    if cc in HANZI_REGIONS:
        # pinyin without tones, run together as OSM's own name:en mostly has it ("Xianxinlu")
        from unidecode import unidecode
        v = "".join(unidecode(n).split()).capitalize()
        if latin(v):
            return v
    return n


ARROW = re.compile(r"\s*(?:<?[=\-–—]>|<[=\-–—]|[←→↔⇄⇆⇒⇐⇔⟷])\s*")


def line_name(t, cc):
    """A route's or route master's name for a line with no usable ref: as `pick_name`, but Chinese in
    spaced pinyin (a line's long name run together is unreadable), and OSM's "Label: A => B"
    form shortened to the label when it holds a number ("Tramvay t2"), else to "A - B"."""
    n = pick_name(t, cc)
    own = t.get("name", "")
    if cc in HANZI_REGIONS and own and not latin(own) and not any(latin(t.get(k, "")) for k in LATIN_TAGS):
        from unidecode import unidecode
        n = " ".join(unidecode(own).split()).title()
    if ": " in n:
        label, rest = n.split(": ", 1)
        n = label if any(ch.isdigit() for ch in label) else rest
    return ARROW.sub(" - ", n)


def pick_ref(t):
    r = t.get("ref", "")
    if ";" in r:
        r = "" if t.get("name") or t.get("name:en") else r.partition(";")[0].strip()
    return r if r and not ARROW.search(r) and (latin(r) or r.replace(" ", "").isdigit()) else ""


def fold(s):
    """A name for matching: no case, accents or punctuation."""
    s = "".join(c for c in unicodedata.normalize("NFKD", s or "").casefold() if not unicodedata.combining(c))
    return re.sub(r"[^\w]+", " ", s).strip()


def label_of(t):
    # name:en first: Japanese company names match SKIPS_STOPS by accident
    return " ".join(str(x) for x in (t.get("name:en") or t.get("name"), t.get("ref"), t.get("service")) if x)
