"""Revised Romanization of Hangul names, for a place whose OSM record has no Latin name (T-4723).

Syllable by syllable, with a final consonant carried over to a following vowel (Ryongcheon, not Ryongcheon read
letter by letter) and no other sound changes. North Korea has no initial-r rule, so a word-initial rieul is "r"
as in the OSM names that do have one ("Raeil", "Rakwon"). An administrative ending becomes a hyphenated suffix
("Deoksan-dong") and a trailing number goes before it ("Ryujeong 1-dong"), the way OSM's own ko-Latn names read.
"""
import re

INITIAL = ["g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s", "ss", "", "j", "jj", "ch", "k", "t", "p", "h"]
VOWEL = ["a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa", "wae", "oe", "yo", "u", "wo", "we", "wi", "yu",
         "eu", "ui", "i"]
FINAL = ["", "k", "k", "k", "n", "n", "n", "t", "l", "k", "m", "l", "l", "l", "p", "l", "m", "p", "p", "t", "t", "ng",
         "t", "t", "k", "t", "p", "t"]
# the initial a lone final becomes before a vowel-initial syllable (final index -> index into INITIAL)
CARRY = {1: 0, 4: 2, 8: 5, 16: 6, 17: 7, 19: 9, 22: 12, 23: 14, 24: 15, 25: 16, 26: 17}
ENDINGS = {"동": "dong", "리": "ri", "읍": "eup", "군": "gun", "구": "gu", "면": "myeon", "시": "si", "도": "do",
           "구역": "guyok", "로동자구": "Workers' District"}
HANGUL = re.compile("[가-힣]")


def _syllables(text):
    out = []
    for ch in text:
        i = ord(ch) - 0xAC00
        out.append((i // 588, i % 588 // 28, i % 28) if 0 <= i < 11172 else ch)
    return out


def _word(text):
    syl = _syllables(text)
    out = []
    for k, s in enumerate(syl):
        if isinstance(s, str):
            out.append(s)
            continue
        ini, vow, fin = s
        nxt = syl[k + 1] if k + 1 < len(syl) else None
        carried = fin in CARRY and isinstance(nxt, tuple) and nxt[0] == 11
        if k and isinstance(syl[k - 1], tuple) and syl[k - 1][2] in CARRY and ini == 11:
            ini_s = INITIAL[CARRY[syl[k - 1][2]]]
        else:
            ini_s = INITIAL[ini]
        out.append(ini_s + VOWEL[vow] + ("" if carried else FINAL[fin]))
    return "".join(out)


def romanize(name):
    """The name in Latin letters, or "" when it holds no Hangul."""
    if not HANGUL.search(name):
        return ""
    m = re.match(r"^(.*?)(\d*)(로동자구|구역|[동리읍군구면시도])$", name)
    if not m or not m.group(1):
        return _word(name).capitalize()
    stem, num, end = m.groups()
    sep = " " if end == "로동자구" else "-"
    stem = _word(stem).capitalize() if stem else ""
    if end == "로동자구":
        return f"{stem}{(' ' + num) if num else ''} {ENDINGS[end]}"
    return f"{stem}{(' ' + num) if num else ''}{sep}{ENDINGS[end]}"
